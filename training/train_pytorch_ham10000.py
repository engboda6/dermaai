"""High-accuracy PyTorch training & TTA evaluation pipeline for EfficientNet-B0 on HAM10000.

Features:
    - Shades of Gray (Minkowski norm p=6) color constancy preprocessing
    - Strict 3-way anti-leakage split (80% Train / 10% Val / 10% Test) via StratifiedGroupKFold
    - Balanced CrossEntropyLoss with label_smoothing=0.05 (Train-only class weights)
    - Dermoscopy-safe augmentations + Two-stage fine-tuning (5 + 25 epochs, CosineAnnealingLR)
    - Mixed precision (torch.amp.autocast('cuda') + GradScaler)
    - 4x Test-Time Augmentation (TTA) evaluation, overfitting gap check, and deployment export
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm


# =============================================================================
# 1. Configuration & Reproducibility
# =============================================================================

CLASSES: tuple[str, ...] = ("nv", "mel", "bkl", "bcc", "akiec", "vasc", "df")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class Config:
    data_dir: Path = Path(r"D:\Dataset 1\archive")
    output_dir: Path = Path(r"d:\dermaai\training\pytorch_output")
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 4
    seed: int = 42

    # Color constancy & loss
    shades_of_gray_power: int = 6
    label_smoothing: float = 0.05

    # Two-stage fine-tuning schedule
    stage1_epochs: int = 5
    stage1_lr: float = 1e-3
    stage2_epochs: int = 25
    stage2_lr: float = 2e-4
    stage2_eta_min: float = 1e-6
    weight_decay: float = 1e-2
    dropout_p: float = 0.3

    use_amp: bool = True


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# 2. Medical Color Normalization & Data Loading
# =============================================================================

def shades_of_gray(img: Image.Image, power: int = 6) -> Image.Image:
    """Apply Shades of Gray (Minkowski norm p=6) color constancy to a PIL RGB image."""
    arr = np.asarray(img, dtype=np.float32)
    # Compute channel-wise Minkowski norm: (mean(I_c^p))^(1/p)
    powered = np.power(arr, power)
    channel_norms = np.power(np.mean(powered, axis=(0, 1)), 1.0 / power)
    white_illumination = np.sqrt(np.sum(channel_norms ** 2)) / np.sqrt(3.0)

    scale = white_illumination / (channel_norms + 1e-6)
    balanced = np.clip(arr * scale[None, None, :], 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(balanced)


def load_metadata_and_mappings(
    data_dir: Path, output_dir: Path
) -> tuple[pd.DataFrame, dict[str, int], dict[int, str]]:
    """Map all HAM10000 image_ids across part_1/part_2 and save label mappings."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    csv_path = data_dir / "HAM10000_metadata.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")

    part1_dir = data_dir / "HAM10000_images_part_1"
    part2_dir = data_dir / "HAM10000_images_part_2"
    if not part1_dir.is_dir() and not part2_dir.is_dir():
        raise FileNotFoundError(
            f"Expected HAM10000_images_part_1/ or HAM10000_images_part_2/ in {data_dir}"
        )

    image_path_map: dict[str, str] = {}
    for folder in (part1_dir, part2_dir):
        if folder.is_dir():
            for img_file in folder.glob("*.jpg"):
                image_path_map[img_file.stem] = str(img_file.resolve())

    df = pd.read_csv(csv_path)
    required_cols = {"image_id", "lesion_id", "dx"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Metadata CSV missing required columns: {missing_cols}")

    df["image_path"] = df["image_id"].map(image_path_map)
    missing_mask = df["image_path"].isna()
    if missing_mask.any():
        examples = df.loc[missing_mask, "image_id"].head(5).tolist()
        raise FileNotFoundError(
            f"{int(missing_mask.sum())} images missing on disk. Examples: {examples}"
        )

    unknown_dx = set(df["dx"].unique()) - set(CLASSES)
    if unknown_dx:
        raise ValueError(f"Unexpected dx labels in metadata: {unknown_dx}")

    label_to_idx: dict[str, int] = {cls_name: idx for idx, cls_name in enumerate(CLASSES)}
    idx_to_label: dict[int, str] = {idx: cls_name for cls_name, idx in label_to_idx.items()}
    df["label"] = df["dx"].map(label_to_idx).astype(int)

    output_dir.mkdir(parents=True, exist_ok=True)
    mappings_path = output_dir / "label_mappings.json"
    mappings_path.write_text(
        json.dumps(
            {
                "label_to_idx": label_to_idx,
                "idx_to_label": {str(k): v for k, v in idx_to_label.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Loaded {len(df)} images. Saved mappings to {mappings_path}")
    return df, label_to_idx, idx_to_label


def create_three_way_split(
    df: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform strict 80% Train / 10% Val / 10% Test split grouped by lesion_id."""
    sgkf_outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, temp_idx = next(sgkf_outer.split(df, df["label"], groups=df["lesion_id"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)

    sgkf_inner = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    val_rel_idx, test_rel_idx = next(
        sgkf_inner.split(temp_df, temp_df["label"], groups=temp_df["lesion_id"])
    )
    val_df = temp_df.iloc[val_rel_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_rel_idx].reset_index(drop=True)

    train_lesions = set(train_df["lesion_id"])
    val_lesions = set(val_df["lesion_id"])
    test_lesions = set(test_df["lesion_id"])

    overlap_tv = len(train_lesions & val_lesions)
    overlap_tt = len(train_lesions & test_lesions)
    overlap_vt = len(val_lesions & test_lesions)
    assert overlap_tv == 0 and overlap_tt == 0 and overlap_vt == 0, (
        f"Data leakage detected! Overlaps: TV={overlap_tv}, TT={overlap_tt}, VT={overlap_vt}"
    )

    print(
        f"\nAnti-Leakage Split Verified -> 0 overlapping lesion_id values "
        f"(TV={overlap_tv}, TT={overlap_tt}, VT={overlap_vt})"
    )
    split_summary = pd.DataFrame(
        {
            "Train": train_df["dx"].value_counts(),
            "Val": val_df["dx"].value_counts(),
            "Test": test_df["dx"].value_counts(),
        }
    ).reindex(CLASSES).fillna(0).astype(int)
    split_summary.loc["TOTAL"] = split_summary.sum()
    print(split_summary.to_string())
    return train_df, val_df, test_df


def get_transforms(image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    """Return strong dermoscopy-safe Train transforms and clean Eval transforms."""
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=180),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, eval_tf


class HAM10000Dataset(Dataset):
    """HAM10000 Dataset with Shades of Gray color constancy preprocessing."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: transforms.Compose | None = None,
        color_constancy_power: int = 6,
    ) -> None:
        self.paths = df["image_path"].tolist()
        self.labels = df["label"].tolist()
        self.transform = transform
        self.color_constancy_power = color_constancy_power

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path = self.paths[idx]
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Image file missing at runtime: {path}")

        with Image.open(path) as img:
            img = img.convert("RGB")
            img = shades_of_gray(img, power=self.color_constancy_power)
            if self.transform is not None:
                img = self.transform(img)
        return img, self.labels[idx]


# =============================================================================
# 3. Model Architecture
# =============================================================================

def build_efficientnet_b0(num_classes: int = 7, dropout_p: float = 0.3) -> nn.Module:
    """Load EfficientNet-B0 pretrained on ImageNet and replace classifier head."""
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    in_features = model.classifier[1].in_features  # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_p, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze EfficientNet feature extractor layers."""
    for param in model.features.parameters():
        param.requires_grad = trainable


# =============================================================================
# 4. Training & Evaluation Loops
# =============================================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    desc: str,
) -> tuple[float, float]:
    """Run one training epoch with mixed precision; return (loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total_samples = 0

    pbar = tqdm(loader, desc=desc, leave=False)
    for images, targets in pbar:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = targets.size(0)
        running_loss += loss.item() * bs
        correct += int((logits.argmax(dim=1) == targets).sum().item())
        total_samples += bs
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    n = max(total_samples, 1)
    return running_loss / n, correct / n


@torch.no_grad()
def evaluate_standard(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    desc: str = "Evaluating",
) -> tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate model without TTA; return loss, acc, macro F1, recalls, y_true, y_pred."""
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    for images, targets in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        bs = targets.size(0)
        running_loss += loss.item() * bs
        total_samples += bs

        preds = torch.argmax(logits, dim=1)
        all_targets.append(targets.cpu().numpy())
        all_preds.append(preds.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    avg_loss = running_loss / max(total_samples, 1)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    per_class_recall = recall_score(
        y_true, y_pred, labels=np.arange(len(CLASSES)), average=None, zero_division=0
    )
    return avg_loss, acc, macro_f1, per_class_recall, y_true, y_pred


@torch.no_grad()
def evaluate_tta_4x(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate using 4x Test-Time Augmentation (orig, hflip, vflip, rot90)."""
    model.eval()
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    for images, targets in tqdm(loader, desc="4x TTA Test Eval", leave=False):
        images = images.to(device, non_blocking=True)

        tta_views = (
            images,
            torch.flip(images, dims=[3]),
            torch.flip(images, dims=[2]),
            torch.rot90(images, k=1, dims=[2, 3]),
        )

        probs_sum = None
        for view in tta_views:
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(view)
                probs = F.softmax(logits, dim=1)
            probs_sum = probs if probs_sum is None else (probs_sum + probs)

        avg_probs = probs_sum / 4.0
        preds = torch.argmax(avg_probs, dim=1)
        all_targets.append(targets.numpy())
        all_preds.append(preds.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    per_class_recall = recall_score(
        y_true, y_pred, labels=np.arange(len(CLASSES)), average=None, zero_division=0
    )
    return acc, macro_f1, per_class_recall, y_true, y_pred


# =============================================================================
# 5. Final TTA Evaluation, Overfitting Check & Deployment Export
# =============================================================================

def save_confusion_matrix_figure(
    y_true: np.ndarray, y_pred: np.ndarray, output_dir: Path
) -> None:
    """Save side-by-side raw counts and row-normalized confusion matrices (dpi=300)."""
    labels_idx = np.arange(len(CLASSES))
    cm_raw = confusion_matrix(y_true, y_pred, labels=labels_idx)
    cm_norm = confusion_matrix(y_true, y_pred, labels=labels_idx, normalize="true")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    sns.heatmap(
        cm_raw,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        cbar=True,
        ax=axes[0],
    )
    axes[0].set_title("Confusion Matrix (Raw Counts)")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")

    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".1%",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        vmin=0.0,
        vmax=1.0,
        cbar=True,
        ax=axes[1],
    )
    axes[1].set_title("Confusion Matrix (Row-Normalized Recall %)")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")

    fig.suptitle("HAM10000 Isolated Test Set (4x TTA)", fontsize=14, fontweight="bold")
    cm_path = output_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved confusion matrix figure to {cm_path}")


def save_training_curves_figure(
    history: dict[str, list[float]],
    stage1_epochs: int,
    final_test_acc: float,
    output_dir: Path,
) -> None:
    """Save side-by-side Accuracy and Loss curves across all epochs (dpi=300)."""
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    stage2_start = stage1_epochs + 0.5

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Left: Accuracy
    axes[0].plot(
        epochs, [a * 100 for a in history["train_acc"]],
        marker="o", markersize=3, label="Train Accuracy",
    )
    axes[0].plot(
        epochs, [a * 100 for a in history["val_acc"]],
        marker="s", markersize=3, label="Validation Accuracy",
    )
    axes[0].axhline(
        final_test_acc * 100, color="green", linestyle="--", linewidth=1.5,
        label=f"Final 4x TTA Test Acc ({final_test_acc * 100:.2f}%)",
    )
    axes[0].axvline(
        stage2_start, color="gray", linestyle="--", linewidth=1.2,
        label="Stage 2 Start (Unfreeze)",
    )
    axes[0].set_title("Training & Validation Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(loc="lower right")

    # Right: Loss
    axes[1].plot(
        epochs, history["train_loss"],
        marker="o", markersize=3, label="Train Loss",
    )
    axes[1].plot(
        epochs, history["val_loss"],
        marker="s", markersize=3, label="Validation Loss",
    )
    axes[1].axvline(
        stage2_start, color="gray", linestyle="--", linewidth=1.2,
        label="Stage 2 Start (Unfreeze)",
    )
    axes[1].set_title("Training & Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(loc="upper right")

    fig.suptitle("HAM10000 EfficientNet-B0 Training History", fontsize=14, fontweight="bold")
    curves_path = output_dir / "training_curves.png"
    fig.savefig(curves_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved training curves figure to {curves_path}")


def run_final_evaluation_and_export(
    model: nn.Module,
    train_eval_loader: DataLoader,
    test_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    label_to_idx: dict[str, int],
    idx_to_label: dict[int, str],
    history: dict[str, list[float]],
    cfg: Config,
) -> None:
    """Compare Train vs Standard Test vs 4x TTA Test, check overfitting, and export."""
    _, train_acc, train_f1, _, _, _ = evaluate_standard(
        model, train_eval_loader, criterion, device, use_amp, desc="Train Eval"
    )
    _, std_test_acc, std_test_f1, _, _, _ = evaluate_standard(
        model, test_loader, criterion, device, use_amp, desc="Standard Test Eval"
    )
    tta_test_acc, tta_test_f1, tta_recalls, y_true, y_pred = evaluate_tta_4x(
        model, test_loader, device, use_amp
    )

    mel_recall = float(tta_recalls[label_to_idx["mel"]])
    overfit_gap_std = train_acc - std_test_acc
    overfit_gap_tta = train_acc - tta_test_acc

    print("\n================ FINAL EVALUATION SUMMARY ================")
    print(f"1. Train Accuracy        : {train_acc * 100:.2f}% (Macro F1: {train_f1:.4f})")
    print(f"   Standard Test Accuracy: {std_test_acc * 100:.2f}% (Macro F1: {std_test_f1:.4f})")
    print(f"   4x TTA Test Accuracy  : {tta_test_acc * 100:.2f}% (Macro F1: {tta_test_f1:.4f})")
    print(f"   Melanoma (mel) Recall : {mel_recall * 100:.2f}%")
    print(
        f"3. Overfitting Gap Check : Train - Std Test = {overfit_gap_std * 100:+.2f}% | "
        f"Train - TTA Test = {overfit_gap_tta * 100:+.2f}%"
    )

    print("\n2. Per-Class Precision, Recall (Sensitivity), and F1-Score (4x TTA Test):")
    report = classification_report(
        y_true, y_pred, target_names=list(CLASSES), digits=4, zero_division=0
    )
    print(report)
    (cfg.output_dir / "test_classification_report.txt").write_text(report, encoding="utf-8")

    save_confusion_matrix_figure(y_true, y_pred, cfg.output_dir)
    save_training_curves_figure(history, cfg.stage1_epochs, tta_test_acc, cfg.output_dir)

    # Single deployment checkpoint with model weights + idx_to_label mapping
    deploy_path = cfg.output_dir / "efficientnet_b0_ham10000_deploy.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "idx_to_label": idx_to_label,
            "label_to_idx": label_to_idx,
            "image_size": cfg.image_size,
            "shades_of_gray_power": cfg.shades_of_gray_power,
            "imagenet_mean": IMAGENET_MEAN,
            "imagenet_std": IMAGENET_STD,
            "tta_test_accuracy": tta_test_acc,
            "tta_test_macro_f1": tta_test_f1,
            "melanoma_recall": mel_recall,
        },
        deploy_path,
    )
    print(f"Exported deployment checkpoint (model + idx_to_label) to {deploy_path}")


# =============================================================================
# 6. Entrypoint
# =============================================================================

def run_pipeline(cfg: Config) -> None:
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.use_amp and (device.type == "cuda")
    print(f"Device: {device} | AMP Enabled: {use_amp}")

    df, label_to_idx, idx_to_label = load_metadata_and_mappings(cfg.data_dir, cfg.output_dir)
    train_df, val_df, test_df = create_three_way_split(df, cfg.seed)

    train_tf, eval_tf = get_transforms(cfg.image_size)
    train_ds = HAM10000Dataset(train_df, transform=train_tf, color_constancy_power=cfg.shades_of_gray_power)
    train_eval_ds = HAM10000Dataset(train_df, transform=eval_tf, color_constancy_power=cfg.shades_of_gray_power)
    val_ds = HAM10000Dataset(val_df, transform=eval_tf, color_constancy_power=cfg.shades_of_gray_power)
    test_ds = HAM10000Dataset(test_df, transform=eval_tf, color_constancy_power=cfg.shades_of_gray_power)

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=pin_memory,
    )
    train_eval_loader = DataLoader(
        train_eval_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=pin_memory,
    )

    # Train-only balanced class weights + label smoothing
    y_train = train_df["label"].to_numpy()
    class_weights_np = compute_class_weight(
        class_weight="balanced", classes=np.arange(len(CLASSES)), y=y_train
    )
    class_weights = torch.tensor(class_weights_np, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.label_smoothing)

    model = build_efficientnet_b0(num_classes=len(CLASSES), dropout_p=cfg.dropout_p).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_macro_f1 = -1.0
    ckpt_path = cfg.output_dir / "best_efficientnet_b0_ham10000.pth"
    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_macro_f1": [],
    }

    def maybe_save(stage_name: str, epoch: int, val_macro_f1: float) -> None:
        nonlocal best_val_macro_f1
        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            torch.save(
                {
                    "stage": stage_name,
                    "epoch": epoch,
                    "best_val_macro_f1": best_val_macro_f1,
                    "idx_to_label": idx_to_label,
                    "label_to_idx": label_to_idx,
                    "model_state_dict": model.state_dict(),
                    "config": {
                        k: str(v) if isinstance(v, Path) else v
                        for k, v in asdict(cfg).items()
                    },
                },
                ckpt_path,
            )
            print(f"  -> New best Val Macro F1 ({best_val_macro_f1:.4f})! Saved {ckpt_path}")

    # Stage 1: Freeze features, train classifier head (5 epochs)
    print(f"\n=== Stage 1: Classifier Head ({cfg.stage1_epochs} epochs) ===")
    set_backbone_trainable(model, trainable=False)
    optimizer_s1 = torch.optim.AdamW(model.classifier.parameters(), lr=cfg.stage1_lr)

    for epoch in range(1, cfg.stage1_epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer_s1, scaler, device, use_amp,
            desc=f"Stage 1 Ep {epoch}/{cfg.stage1_epochs}",
        )
        val_loss, val_acc, val_f1, val_recalls, _, _ = evaluate_standard(
            model, val_loader, criterion, device, use_amp, desc="Validating"
        )
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_f1)

        mel_rec = val_recalls[label_to_idx["mel"]]
        print(
            f"[Stage 1] Ep {epoch:02d}/{cfg.stage1_epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Train Acc: {train_acc * 100:.2f}% | Val Acc: {val_acc * 100:.2f}% | "
            f"Val Macro F1: {val_f1:.4f} | MEL Recall: {mel_rec:.4f}"
        )
        maybe_save("Stage 1", epoch, val_f1)

    # Stage 2: Unfreeze entire model, end-to-end fine-tuning (25 epochs)
    print(f"\n=== Stage 2: Full Network Fine-Tuning ({cfg.stage2_epochs} epochs) ===")
    set_backbone_trainable(model, trainable=True)
    optimizer_s2 = torch.optim.AdamW(
        model.parameters(), lr=cfg.stage2_lr, weight_decay=cfg.weight_decay
    )
    scheduler_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_s2, T_max=cfg.stage2_epochs, eta_min=cfg.stage2_eta_min
    )

    for epoch in range(1, cfg.stage2_epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer_s2, scaler, device, use_amp,
            desc=f"Stage 2 Ep {epoch}/{cfg.stage2_epochs}",
        )
        scheduler_s2.step()
        val_loss, val_acc, val_f1, val_recalls, _, _ = evaluate_standard(
            model, val_loader, criterion, device, use_amp, desc="Validating"
        )
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_f1)

        mel_rec = val_recalls[label_to_idx["mel"]]
        print(
            f"[Stage 2] Ep {epoch:02d}/{cfg.stage2_epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Train Acc: {train_acc * 100:.2f}% | Val Acc: {val_acc * 100:.2f}% | "
            f"Val Macro F1: {val_f1:.4f} | MEL Recall: {mel_rec:.4f}"
        )
        maybe_save("Stage 2", epoch, val_f1)

    # Load best checkpoint and run final TTA evaluation + export
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(
        f"\nLoaded best checkpoint from {checkpoint['stage']} Epoch {checkpoint['epoch']} "
        f"(Val Macro F1: {checkpoint['best_val_macro_f1']:.4f})"
    )
    run_final_evaluation_and_export(
        model, train_eval_loader, test_loader, criterion, device, use_amp,
        label_to_idx, idx_to_label, history, cfg,
    )


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description="High-accuracy HAM10000 EfficientNet-B0 PyTorch Pipeline with Shades of Gray & 4x TTA"
    )
    parser.add_argument("--data-dir", type=Path, default=Config.data_dir)
    parser.add_argument("--output-dir", type=Path, default=Config.output_dir)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--stage1-epochs", type=int, default=Config.stage1_epochs)
    parser.add_argument("--stage2-epochs", type=int, default=Config.stage2_epochs)
    parser.add_argument("--num-workers", type=int, default=Config.num_workers)
    args = parser.parse_args()

    return Config(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    run_pipeline(parse_args())
