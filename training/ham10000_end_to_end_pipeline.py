"""End-to-end production PyTorch pipeline for HAM10000 (EfficientNet-B0).

Sections:
    1. Config
    2. DataPreparation (cleaning, PIL.Image.verify, 80/10/10 anti-leakage split, CSV export)
    3. Dataset (Shades of Gray p=6 color constancy & dermoscopy-safe transforms)
    4. Model (EfficientNet-B0 with Dropout 0.3 + Linear 1280->7)
    5. Trainer (Two-stage fine-tuning, AMP, Macro F1 checkpointing)
    6. Evaluator (Train vs. Standard Test vs. 4x TTA Test, overfitting gap, classification report)
    7. Visualizer (300 DPI confusion_matrix.png & training_curves.png)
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
from PIL import Image, UnidentifiedImageError
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm


# =============================================================================
# 1. Config
# =============================================================================

CLASSES: tuple[str, ...] = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class Config:
    data_dir: Path = Path(r"D:\Dataset 1\archive")
    output_dir: Path = Path(r"d:\dermaai\training\end_to_end_output")
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 4
    seed: int = 42

    # Preprocessing & Loss
    shades_of_gray_power: int = 6
    label_smoothing: float = 0.05

    # Two-stage fine-tuning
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
# 2. DataPreparation
# =============================================================================

class DataPreparation:
    """Handles metadata cleaning, image verification, anti-leakage splitting, and export."""

    EXPORT_COLUMNS = [
        "image_id", "lesion_id", "image_path", "dx", "label", "age", "sex", "localization"
    ]

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.splits_dir = cfg.output_dir / "cleaned_splits"

    @staticmethod
    def _discover_image_paths(data_dir: Path) -> dict[str, str]:
        part1 = data_dir / "HAM10000_images_part_1"
        part2 = data_dir / "HAM10000_images_part_2"
        if not part1.is_dir() and not part2.is_dir():
            raise FileNotFoundError(
                f"Expected HAM10000_images_part_1/ or HAM10000_images_part_2/ in {data_dir}"
            )
        path_map: dict[str, str] = {}
        for folder in (part1, part2):
            if folder.is_dir():
                for img_path in folder.glob("*.jpg"):
                    path_map[img_path.stem] = str(img_path.resolve())
        return path_map

    @staticmethod
    def _verify_image(path: str) -> bool:
        try:
            with Image.open(path) as img:
                img.verify()
            return True
        except (OSError, UnidentifiedImageError, ValueError):
            return False

    def prepare(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int], dict[int, str]]:
        """Clean, verify, split (80/10/10), and export CSVs + label_mapping.json."""
        csv_path = self.cfg.data_dir / "HAM10000_metadata.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")

        df = pd.read_csv(csv_path)
        initial_count = len(df)
        df = df.drop_duplicates(subset=["image_id"], keep="first").reset_index(drop=True)
        dup_dropped = initial_count - len(df)

        path_map = self._discover_image_paths(self.cfg.data_dir)
        df["image_path"] = df["image_id"].map(path_map)
        missing_dropped = int(df["image_path"].isna().sum())
        df = df.dropna(subset=["image_path"]).reset_index(drop=True)

        valid_mask = [self._verify_image(p) for p in tqdm(df["image_path"], desc="Verifying images")]
        corrupted_dropped = len(valid_mask) - sum(valid_mask)
        df = df.loc[valid_mask].reset_index(drop=True)

        df["age"] = pd.to_numeric(df["age"], errors="coerce")
        df["age"] = df["age"].fillna(df["age"].median())
        df["sex"] = df["sex"].fillna("unknown").astype(str).str.strip().replace("", "unknown")
        df["localization"] = (
            df["localization"].fillna("unknown").astype(str).str.strip().replace("", "unknown")
        )

        unknown_dx = set(df["dx"].unique()) - set(CLASSES)
        if unknown_dx:
            raise ValueError(f"Unexpected dx labels in metadata: {unknown_dx}")

        label_to_idx = {cls_name: idx for idx, cls_name in enumerate(CLASSES)}
        idx_to_label = {idx: cls_name for cls_name, idx in label_to_idx.items()}
        df["label"] = df["dx"].map(label_to_idx).astype(int)

        print(
            f"Data Integrity: initial={initial_count} | duplicates_dropped={dup_dropped} | "
            f"missing_dropped={missing_dropped} | corrupted_dropped={corrupted_dropped} | "
            f"valid={len(df)}"
        )

        # Two-step StratifiedGroupKFold: 80% Train / 10% Val / 10% Test
        sgkf_outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=self.cfg.seed)
        train_idx, temp_idx = next(sgkf_outer.split(df, df["label"], groups=df["lesion_id"]))
        train_df = df.iloc[train_idx].reset_index(drop=True)
        temp_df = df.iloc[temp_idx].reset_index(drop=True)

        sgkf_inner = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=self.cfg.seed)
        val_rel, test_rel = next(
            sgkf_inner.split(temp_df, temp_df["label"], groups=temp_df["lesion_id"])
        )
        val_df = temp_df.iloc[val_rel].reset_index(drop=True)
        test_df = temp_df.iloc[test_rel].reset_index(drop=True)

        train_lesions = set(train_df["lesion_id"])
        val_lesions = set(val_df["lesion_id"])
        test_lesions = set(test_df["lesion_id"])
        assert len(train_lesions & val_lesions) == 0, "Leakage: Train & Val share lesion_id!"
        assert len(train_lesions & test_lesions) == 0, "Leakage: Train & Test share lesion_id!"
        assert len(val_lesions & test_lesions) == 0, "Leakage: Val & Test share lesion_id!"

        self.splits_dir.mkdir(parents=True, exist_ok=True)
        (self.splits_dir / "label_mapping.json").write_text(
            json.dumps(
                {
                    "label_to_idx": label_to_idx,
                    "idx_to_label": {str(k): v for k, v in idx_to_label.items()},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        train_df[self.EXPORT_COLUMNS].to_csv(self.splits_dir / "train.csv", index=False)
        val_df[self.EXPORT_COLUMNS].to_csv(self.splits_dir / "val.csv", index=False)
        test_df[self.EXPORT_COLUMNS].to_csv(self.splits_dir / "test.csv", index=False)

        summary = pd.DataFrame(
            {
                "Train (80%)": train_df["dx"].value_counts(),
                "Val (10%)": val_df["dx"].value_counts(),
                "Test (10%)": test_df["dx"].value_counts(),
            }
        ).reindex(CLASSES).fillna(0).astype(int)
        summary["Total"] = summary.sum(axis=1)
        summary.loc["TOTAL"] = summary.sum(axis=0)
        print("\n=== Anti-Leakage Split Summary (0 lesion_id overlap verified) ===")
        print(summary.to_string())

        return train_df, val_df, test_df, label_to_idx, idx_to_label


# =============================================================================
# 3. Dataset & Medical Color Normalization
# =============================================================================

def shades_of_gray(img: Image.Image, power: int = 6) -> Image.Image:
    """Apply Shades of Gray (Minkowski norm p=6) color constancy preprocessing."""
    arr = np.asarray(img, dtype=np.float32)
    powered = np.power(arr, power)
    channel_norms = np.power(np.mean(powered, axis=(0, 1)), 1.0 / power)
    white_illumination = np.sqrt(np.sum(channel_norms ** 2)) / np.sqrt(3.0)
    scale = white_illumination / (channel_norms + 1e-6)
    balanced = np.clip(arr * scale[None, None, :], 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(balanced)


def get_transforms(image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    """Build dermoscopy-safe Train transforms and clean Val/Test transforms."""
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
    """PyTorch Dataset with Shades of Gray color constancy preprocessing."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: transforms.Compose,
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
            tensor = self.transform(img)
        return tensor, self.labels[idx]


# =============================================================================
# 4. Model
# =============================================================================

def build_efficientnet_b0(num_classes: int = 7, dropout_p: float = 0.3) -> nn.Module:
    """Load EfficientNet-B0 pretrained on ImageNet with Dropout(0.3) + Linear(1280, 7)."""
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    in_features = model.classifier[1].in_features  # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_p, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    return model


# =============================================================================
# 5. Trainer
# =============================================================================

class Trainer:
    """Two-stage mixed-precision trainer with Validation Macro F1 checkpointing."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        device: torch.device,
        label_to_idx: dict[str, int],
        idx_to_label: dict[int, str],
        cfg: Config,
    ) -> None:
        self.model = model
        self.criterion = criterion
        self.device = device
        self.use_amp = cfg.use_amp and (device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.label_to_idx = label_to_idx
        self.idx_to_label = idx_to_label
        self.cfg = cfg

        self.ckpt_path = cfg.output_dir / "best_efficientnet_b0_ham10000.pth"
        self.best_val_macro_f1 = -1.0
        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "val_macro_f1": [],
        }

    def _train_epoch(
        self, loader: DataLoader, optimizer: torch.optim.Optimizer, desc: str
    ) -> tuple[float, float]:
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(loader, desc=desc, leave=False)
        for images, targets in pbar:
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(images)
                loss = self.criterion(logits, targets)

            self.scaler.scale(loss).backward()
            self.scaler.step(optimizer)
            self.scaler.update()

            bs = targets.size(0)
            running_loss += loss.item() * bs
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            total += bs
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        n = max(total, 1)
        return running_loss / n, correct / n

    @torch.no_grad()
    def _validate_epoch(self, loader: DataLoader) -> tuple[float, float, float, float]:
        self.model.eval()
        running_loss = 0.0
        total = 0
        all_targets: list[np.ndarray] = []
        all_preds: list[np.ndarray] = []

        for images, targets in tqdm(loader, desc="Validating", leave=False):
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(images)
                loss = self.criterion(logits, targets)

            bs = targets.size(0)
            running_loss += loss.item() * bs
            total += bs
            all_targets.append(targets.cpu().numpy())
            all_preds.append(logits.argmax(dim=1).cpu().numpy())

        y_true = np.concatenate(all_targets)
        y_pred = np.concatenate(all_preds)
        val_loss = running_loss / max(total, 1)
        val_acc = float(accuracy_score(y_true, y_pred))
        val_macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        mel_recall = float(
            recall_score(
                y_true, y_pred, labels=[self.label_to_idx["mel"]], average=None, zero_division=0
            )[0]
        )
        return val_loss, val_acc, val_macro_f1, mel_recall

    def _maybe_save(self, stage: str, epoch: int, val_macro_f1: float) -> None:
        if val_macro_f1 > self.best_val_macro_f1:
            self.best_val_macro_f1 = val_macro_f1
            self.cfg.output_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "stage": stage,
                    "epoch": epoch,
                    "best_val_macro_f1": self.best_val_macro_f1,
                    "label_to_idx": self.label_to_idx,
                    "idx_to_label": self.idx_to_label,
                    "model_state_dict": self.model.state_dict(),
                    "config": {
                        k: str(v) if isinstance(v, Path) else v
                        for k, v in asdict(self.cfg).items()
                    },
                },
                self.ckpt_path,
            )
            print(f"  -> New best Val Macro F1 ({self.best_val_macro_f1:.4f})! Saved {self.ckpt_path}")

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> dict[str, list[float]]:
        # Stage 1: Freeze features, train classifier head (5 epochs)
        print(f"\n=== Stage 1: Classifier Head ({self.cfg.stage1_epochs} epochs) ===")
        for p in self.model.features.parameters():
            p.requires_grad = False
        opt_s1 = torch.optim.AdamW(self.model.classifier.parameters(), lr=self.cfg.stage1_lr)

        for epoch in range(1, self.cfg.stage1_epochs + 1):
            tr_loss, tr_acc = self._train_epoch(
                train_loader, opt_s1, f"Stage 1 Ep {epoch}/{self.cfg.stage1_epochs}"
            )
            val_loss, val_acc, val_f1, mel_rec = self._validate_epoch(val_loader)
            self.history["train_loss"].append(tr_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_acc"].append(tr_acc)
            self.history["val_acc"].append(val_acc)
            self.history["val_macro_f1"].append(val_f1)
            print(
                f"[Stage 1] Ep {epoch:02d}/{self.cfg.stage1_epochs:02d} | "
                f"Train Loss: {tr_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Train Acc: {tr_acc * 100:.2f}% | Val Acc: {val_acc * 100:.2f}% | "
                f"Val Macro F1: {val_f1:.4f} | MEL Recall: {mel_rec:.4f}"
            )
            self._maybe_save("Stage 1", epoch, val_f1)

        # Stage 2: Unfreeze entire network, end-to-end fine-tuning (25 epochs)
        print(f"\n=== Stage 2: Full Network Fine-Tuning ({self.cfg.stage2_epochs} epochs) ===")
        for p in self.model.features.parameters():
            p.requires_grad = True
        opt_s2 = torch.optim.AdamW(
            self.model.parameters(), lr=self.cfg.stage2_lr, weight_decay=self.cfg.weight_decay
        )
        sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_s2, T_max=self.cfg.stage2_epochs, eta_min=self.cfg.stage2_eta_min
        )

        for epoch in range(1, self.cfg.stage2_epochs + 1):
            tr_loss, tr_acc = self._train_epoch(
                train_loader, opt_s2, f"Stage 2 Ep {epoch}/{self.cfg.stage2_epochs}"
            )
            sched_s2.step()
            val_loss, val_acc, val_f1, mel_rec = self._validate_epoch(val_loader)
            self.history["train_loss"].append(tr_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_acc"].append(tr_acc)
            self.history["val_acc"].append(val_acc)
            self.history["val_macro_f1"].append(val_f1)
            print(
                f"[Stage 2] Ep {epoch:02d}/{self.cfg.stage2_epochs:02d} | "
                f"Train Loss: {tr_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Train Acc: {tr_acc * 100:.2f}% | Val Acc: {val_acc * 100:.2f}% | "
                f"Val Macro F1: {val_f1:.4f} | MEL Recall: {mel_rec:.4f}"
            )
            self._maybe_save("Stage 2", epoch, val_f1)

        return self.history


# =============================================================================
# 6. Evaluator (with 4x TTA & Overfitting Check)
# =============================================================================

class Evaluator:
    """Evaluates best checkpoint on Train, Standard Test, and 4x TTA Test."""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        label_to_idx: dict[str, int],
        cfg: Config,
    ) -> None:
        self.model = model
        self.device = device
        self.use_amp = cfg.use_amp and (device.type == "cuda")
        self.label_to_idx = label_to_idx
        self.cfg = cfg

    @torch.no_grad()
    def _eval_standard(self, loader: DataLoader, desc: str) -> tuple[float, float]:
        self.model.eval()
        all_targets: list[np.ndarray] = []
        all_preds: list[np.ndarray] = []

        for images, targets in tqdm(loader, desc=desc, leave=False):
            images = images.to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(images)
            all_targets.append(targets.numpy())
            all_preds.append(logits.argmax(dim=1).cpu().numpy())

        y_true = np.concatenate(all_targets)
        y_pred = np.concatenate(all_preds)
        return (
            float(accuracy_score(y_true, y_pred)),
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        )

    @torch.no_grad()
    def _eval_tta_4x(
        self, loader: DataLoader
    ) -> tuple[float, float, np.ndarray, np.ndarray]:
        self.model.eval()
        all_targets: list[np.ndarray] = []
        all_preds: list[np.ndarray] = []

        for images, targets in tqdm(loader, desc="4x TTA Test Eval", leave=False):
            images = images.to(self.device, non_blocking=True)
            views = (
                images,
                torch.flip(images, dims=[3]),
                torch.flip(images, dims=[2]),
                torch.rot90(images, k=1, dims=[2, 3]),
            )
            probs_sum = None
            for view in views:
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    probs = F.softmax(self.model(view), dim=1)
                probs_sum = probs if probs_sum is None else (probs_sum + probs)

            preds = (probs_sum / 4.0).argmax(dim=1)
            all_targets.append(targets.numpy())
            all_preds.append(preds.cpu().numpy())

        y_true = np.concatenate(all_targets)
        y_pred = np.concatenate(all_preds)
        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        return acc, macro_f1, y_true, y_pred

    def evaluate_all(
        self, train_eval_loader: DataLoader, test_loader: DataLoader
    ) -> tuple[float, np.ndarray, np.ndarray]:
        train_acc, train_f1 = self._eval_standard(train_eval_loader, "Train Eval")
        std_acc, std_f1 = self._eval_standard(test_loader, "Standard Test Eval")
        tta_acc, tta_f1, y_true, y_pred = self._eval_tta_4x(test_loader)

        mel_recall = float(
            recall_score(
                y_true, y_pred, labels=[self.label_to_idx["mel"]], average=None, zero_division=0
            )[0]
        )
        overfit_gap = train_acc - tta_acc

        print("\n================ FINAL EVALUATION SUMMARY ================")
        print(f"Final Train Accuracy   : {train_acc * 100:.2f}% (Macro F1: {train_f1:.4f})")
        print(f"Standard Test Accuracy : {std_acc * 100:.2f}% (Macro F1: {std_f1:.4f})")
        print(f"4x TTA Test Accuracy   : {tta_acc * 100:.2f}% (Macro F1: {tta_f1:.4f})")
        print(f"Overfitting Gap        : Train - TTA Test = {overfit_gap * 100:+.2f}%")
        print(f"Melanoma (mel) Recall  : {mel_recall * 100:.2f}%\n")

        report = classification_report(
            y_true, y_pred, target_names=list(CLASSES), digits=4, zero_division=0
        )
        print(report)
        (self.cfg.output_dir / "test_classification_report.txt").write_text(
            report, encoding="utf-8"
        )
        return tta_acc, y_true, y_pred


# =============================================================================
# 7. Visualizer (300 DPI PNG Exports)
# =============================================================================

class Visualizer:
    """Generates and saves 300 DPI confusion_matrix.png and training_curves.png."""

    @staticmethod
    def save_confusion_matrix(
        y_true: np.ndarray, y_pred: np.ndarray, output_dir: Path
    ) -> None:
        labels_idx = np.arange(len(CLASSES))
        cm_raw = confusion_matrix(y_true, y_pred, labels=labels_idx)
        cm_norm = confusion_matrix(y_true, y_pred, labels=labels_idx, normalize="true")

        fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

        sns.heatmap(
            cm_raw, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASSES, yticklabels=CLASSES, cbar=True, ax=axes[0],
        )
        axes[0].set_title("Confusion Matrix (Raw Counts)")
        axes[0].set_xlabel("Predicted Label")
        axes[0].set_ylabel("True Label")

        sns.heatmap(
            cm_norm, annot=True, fmt=".1%", cmap="Blues",
            xticklabels=CLASSES, yticklabels=CLASSES, vmin=0.0, vmax=1.0, cbar=True, ax=axes[1],
        )
        axes[1].set_title("Confusion Matrix (Row-Normalized Recall %)")
        axes[1].set_xlabel("Predicted Label")
        axes[1].set_ylabel("True Label")

        fig.suptitle("HAM10000 Isolated Test Set (4x TTA)", fontsize=14, fontweight="bold")
        out_path = output_dir / "confusion_matrix.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved 300 DPI confusion matrix to {out_path}")

    @staticmethod
    def save_training_curves(
        history: dict[str, list[float]],
        stage1_epochs: int,
        final_tta_acc: float,
        output_dir: Path,
    ) -> None:
        epochs = np.arange(1, len(history["train_loss"]) + 1)
        stage2_marker = stage1_epochs + 0.5

        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

        axes[0].plot(
            epochs, [a * 100 for a in history["train_acc"]],
            marker="o", markersize=3, label="Train Accuracy",
        )
        axes[0].plot(
            epochs, [a * 100 for a in history["val_acc"]],
            marker="s", markersize=3, label="Validation Accuracy",
        )
        axes[0].axhline(
            final_tta_acc * 100, color="green", linestyle="--", linewidth=1.5,
            label=f"Final 4x TTA Test Acc ({final_tta_acc * 100:.2f}%)",
        )
        axes[0].axvline(
            stage2_marker, color="gray", linestyle="--", linewidth=1.2,
            label="Stage 2 Start (Unfreeze)",
        )
        axes[0].set_title("Train vs. Validation Accuracy")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Accuracy (%)")
        axes[0].grid(True, linestyle=":", alpha=0.6)
        axes[0].legend(loc="lower right")

        axes[1].plot(
            epochs, history["train_loss"], marker="o", markersize=3, label="Train Loss"
        )
        axes[1].plot(
            epochs, history["val_loss"], marker="s", markersize=3, label="Validation Loss"
        )
        axes[1].axvline(
            stage2_marker, color="gray", linestyle="--", linewidth=1.2,
            label="Stage 2 Start (Unfreeze)",
        )
        axes[1].set_title("Train vs. Validation Loss")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss")
        axes[1].grid(True, linestyle=":", alpha=0.6)
        axes[1].legend(loc="upper right")

        fig.suptitle("HAM10000 EfficientNet-B0 Training History", fontsize=14, fontweight="bold")
        out_path = output_dir / "training_curves.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved 300 DPI training curves to {out_path}")


# =============================================================================
# Entrypoint
# =============================================================================

def main(cfg: Config) -> None:
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | AMP Enabled: {cfg.use_amp and device.type == 'cuda'}")

    # 1 & 2. Clean, verify, split, and export CSVs
    prep = DataPreparation(cfg)
    train_df, val_df, test_df, label_to_idx, idx_to_label = prep.prepare()

    # 3. Datasets, DataLoaders & Train-only balanced class weights
    train_tf, eval_tf = get_transforms(cfg.image_size)
    train_ds = HAM10000Dataset(train_df, train_tf, cfg.shades_of_gray_power)
    train_eval_ds = HAM10000Dataset(train_df, eval_tf, cfg.shades_of_gray_power)
    val_ds = HAM10000Dataset(val_df, eval_tf, cfg.shades_of_gray_power)
    test_ds = HAM10000Dataset(test_df, eval_tf, cfg.shades_of_gray_power)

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

    class_weights_np = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(CLASSES)),
        y=train_df["label"].to_numpy(),
    )
    class_weights = torch.tensor(class_weights_np, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.label_smoothing)

    # 4. Model & Two-Stage Training
    model = build_efficientnet_b0(num_classes=len(CLASSES), dropout_p=cfg.dropout_p).to(device)
    trainer = Trainer(model, criterion, device, label_to_idx, idx_to_label, cfg)
    history = trainer.fit(train_loader, val_loader)

    # 5. Load best checkpoint & run final 4x TTA evaluation
    checkpoint = torch.load(trainer.ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(
        f"\nLoaded best checkpoint ({checkpoint['stage']} Epoch {checkpoint['epoch']}, "
        f"Val Macro F1: {checkpoint['best_val_macro_f1']:.4f})"
    )
    evaluator = Evaluator(model, device, label_to_idx, cfg)
    tta_acc, y_true, y_pred = evaluator.evaluate_all(train_eval_loader, test_loader)

    # 6. High-Resolution 300 DPI Visualizations
    Visualizer.save_confusion_matrix(y_true, y_pred, cfg.output_dir)
    Visualizer.save_training_curves(history, cfg.stage1_epochs, tta_acc, cfg.output_dir)


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="End-to-end HAM10000 EfficientNet-B0 PyTorch Pipeline")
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
    main(parse_args())
