"""Comprehensive evaluation & reporting module for trained HAM10000 EfficientNet-B0.

Outputs into <output-dir>/results/:
    - evaluation_summary.txt
    - classification_metrics.csv
    - test_predictions.csv
    - misclassified_samples.csv
    - confusion_matrix.png (300 DPI)
    - training_curves.png (300 DPI)
    - roc_curves.png (300 DPI)
    - per_class_performance.png (300 DPI)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# =============================================================================
# 1. Preprocessing & Dataset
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


class EvalDataset(Dataset):
    """Dataset for deterministic evaluation with Shades of Gray + ImageNet norm."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_size: int = 224,
        color_constancy_power: int = 6,
    ) -> None:
        self.paths = df["image_path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.power = color_constancy_power
        self.tf = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path = self.paths[idx]
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as img:
            img = img.convert("RGB")
            img = shades_of_gray(img, power=self.power)
            tensor = self.tf(img)
        return tensor, self.labels[idx]


# =============================================================================
# 2. Model & Inference (Standard + 4x TTA)
# =============================================================================

def load_trained_model(
    ckpt_path: Path, num_classes: int, device: torch.device
) -> tuple[nn.Module, dict]:
    """Load EfficientNet-B0 architecture and trained weights from checkpoint."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


@torch.no_grad()
def predict_standard(
    model: nn.Module, loader: DataLoader, device: torch.device, desc: str
) -> tuple[np.ndarray, np.ndarray]:
    """Run single-pass inference and return (y_true, probs)."""
    use_amp = device.type == "cuda"
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for images, targets in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            probs = F.softmax(model(images), dim=1)
        all_targets.append(targets.numpy())
        all_probs.append(probs.cpu().numpy())

    return np.concatenate(all_targets), np.concatenate(all_probs, axis=0)


@torch.no_grad()
def predict_tta_4x(
    model: nn.Module, loader: DataLoader, device: torch.device, desc: str = "4x TTA Test"
) -> tuple[np.ndarray, np.ndarray]:
    """Run 4x TTA (original, hflip, vflip, rot90) and return (y_true, avg_probs)."""
    use_amp = device.type == "cuda"
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for images, targets in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=True)
        views = (
            images,
            torch.flip(images, dims=[3]),
            torch.flip(images, dims=[2]),
            torch.rot90(images, k=1, dims=[2, 3]),
        )
        probs_sum = None
        for view in views:
            with torch.amp.autocast("cuda", enabled=use_amp):
                probs = F.softmax(model(view), dim=1)
            probs_sum = probs if probs_sum is None else (probs_sum + probs)

        avg_probs = probs_sum / 4.0
        all_targets.append(targets.numpy())
        all_probs.append(avg_probs.cpu().numpy())

    return np.concatenate(all_targets), np.concatenate(all_probs, axis=0)


# =============================================================================
# 3. Metrics & CSV Exports
# =============================================================================

def compute_per_class_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    class_names: list[str],
) -> tuple[pd.DataFrame, float]:
    """Compute Precision, Recall (Sensitivity), Specificity, F1, ROC-AUC, and Support."""
    y_pred = np.argmax(y_probs, axis=1)
    num_classes = len(class_names)
    labels_idx = np.arange(num_classes)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    specificities: list[float] = []
    for i in range(num_classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - (tp + fn + fp)
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        specificities.append(float(spec))

    y_true_bin = label_binarize(y_true, classes=labels_idx)
    roc_aucs: list[float] = []
    for i in range(num_classes):
        roc_aucs.append(float(roc_auc_score(y_true_bin[:, i], y_probs[:, i])))

    macro_roc_auc = float(roc_auc_score(y_true_bin, y_probs, average="macro", multi_class="ovr"))

    metrics_df = pd.DataFrame({
        "class": class_names,
        "precision": np.round(precision, 4),
        "recall_sensitivity": np.round(recall, 4),
        "specificity": np.round(specificities, 4),
        "f1_score": np.round(f1, 4),
        "roc_auc": np.round(roc_aucs, 4),
        "support": support.astype(int),
    })
    return metrics_df, macro_roc_auc


def export_prediction_csvs(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_probs: np.ndarray,
    class_names: list[str],
    results_dir: Path,
) -> None:
    """Export test_predictions.csv and misclassified_samples.csv."""
    y_pred = np.argmax(y_probs, axis=1)
    confidence = np.max(y_probs, axis=1)

    pred_df = pd.DataFrame({
        "image_id": test_df["image_id"].values,
        "lesion_id": test_df["lesion_id"].values,
        "true_label": [class_names[i] for i in y_true],
        "predicted_label": [class_names[i] for i in y_pred],
        "is_correct": (y_true == y_pred),
        "confidence_score": np.round(confidence, 6),
    })
    for idx, cls_name in enumerate(class_names):
        pred_df[f"prob_{cls_name}"] = np.round(y_probs[:, idx], 6)

    pred_path = results_dir / "test_predictions.csv"
    pred_df.to_csv(pred_path, index=False)

    mis_df = (
        pred_df.loc[~pred_df["is_correct"]]
        .sort_values(by="confidence_score", ascending=False)
        .reset_index(drop=True)
    )
    mis_path = results_dir / "misclassified_samples.csv"
    mis_df.to_csv(mis_path, index=False)
    print(f"Exported {len(pred_df)} predictions to {pred_path}")
    print(f"Exported {len(mis_df)} misclassified samples to {mis_path}")


# =============================================================================
# 4. Publication Figures (300 DPI)
# =============================================================================

def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str], out_path: Path
) -> None:
    """Save side-by-side raw counts and row-normalized Recall % confusion matrices."""
    labels_idx = np.arange(len(class_names))
    cm_raw = confusion_matrix(y_true, y_pred, labels=labels_idx)
    cm_norm = confusion_matrix(y_true, y_pred, labels=labels_idx, normalize="true")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    sns.heatmap(
        cm_raw, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, cbar=True, ax=axes[0],
    )
    axes[0].set_title("Confusion Matrix (Raw Counts)")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")

    sns.heatmap(
        cm_norm, annot=True, fmt=".1%", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, vmin=0.0, vmax=1.0, cbar=True, ax=axes[1],
    )
    axes[1].set_title("Confusion Matrix (Row-Normalized Recall %)")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")

    fig.suptitle("HAM10000 Isolated Test Set (4x TTA)", fontsize=14, fontweight="bold")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    y_true: np.ndarray, y_probs: np.ndarray, class_names: list[str], out_path: Path
) -> None:
    """Save multi-class One-vs-Rest ROC curves for all 7 classes."""
    labels_idx = np.arange(len(class_names))
    y_true_bin = label_binarize(y_true, classes=labels_idx)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    for i, cls_name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
        cls_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=2.0, label=f"{cls_name} (AUC = {cls_auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Random Chance (AUC = 0.5000)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("Multi-Class One-vs-Rest ROC Curves (4x TTA Test Set)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", frameon=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_performance(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Save grouped bar chart comparing Precision, Recall, and F1-Score per class."""
    classes = metrics_df["class"].tolist()
    x = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, metrics_df["precision"] * 100, width, label="Precision")
    ax.bar(x, metrics_df["recall_sensitivity"] * 100, width, label="Recall (Sensitivity)")
    ax.bar(x + width, metrics_df["f1_score"] * 100, width, label="F1-Score")

    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontsize=11)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)")
    ax.set_title("Per-Class Performance on HAM10000 Isolated Test Set (4x TTA)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_history_from_log(log_path: Path) -> tuple[dict[str, list[float]], int] | None:
    """Parse Stage 1 / Stage 2 epoch metrics from training log if present."""
    if not log_path.is_file():
        return None
    pattern = re.compile(
        r"\[(Stage [12])\] Ep\s+\d+/\d+\s+\|\s+"
        r"Train Loss:\s+([0-9.]+)\s+\|\s+Val Loss:\s+([0-9.]+)\s+\|\s+"
        r"Train Acc:\s+([0-9.]+)%\s+\|\s+Val Acc:\s+([0-9.]+)%"
    )
    history: dict[str, list[float]] = {
        "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []
    }
    stage1_epochs = 0
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = pattern.search(line)
        if m:
            stage, tr_l, va_l, tr_a, va_a = m.groups()
            if stage == "Stage 1":
                stage1_epochs += 1
            history["train_loss"].append(float(tr_l))
            history["val_loss"].append(float(va_l))
            history["train_acc"].append(float(tr_a) / 100.0)
            history["val_acc"].append(float(va_a) / 100.0)
    if not history["train_loss"]:
        return None
    return history, stage1_epochs


def plot_training_curves(
    history: dict[str, list[float]],
    stage1_epochs: int,
    tta_test_acc: float,
    out_path: Path,
) -> None:
    """Save side-by-side Accuracy and Loss curves across all epochs."""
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
        tta_test_acc * 100, color="green", linestyle="--", linewidth=1.5,
        label=f"4x TTA Test Acc ({tta_test_acc * 100:.2f}%)",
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

    axes[1].plot(epochs, history["train_loss"], marker="o", markersize=3, label="Train Loss")
    axes[1].plot(epochs, history["val_loss"], marker="s", markersize=3, label="Validation Loss")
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
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 5. Main Evaluation & Reporting
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained EfficientNet-B0 on HAM10000 Test Set")
    parser.add_argument(
        "--ckpt-path", type=Path,
        default=Path(r"d:\dermaai\training\end_to_end_output\best_efficientnet_b0_ham10000.pth"),
    )
    parser.add_argument(
        "--splits-dir", type=Path,
        default=Path(r"d:\dermaai\training\end_to_end_output\cleaned_splits"),
    )
    parser.add_argument(
        "--results-dir", type=Path,
        default=Path(r"d:\dermaai\training\end_to_end_output\results"),
    )
    parser.add_argument("--log-file", type=Path, default=None, help="Optional training log for curves")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load label mapping & splits
    mapping = json.loads((args.splits_dir / "label_mapping.json").read_text(encoding="utf-8"))
    label_to_idx: dict[str, int] = mapping["label_to_idx"]
    idx_to_label: dict[int, str] = {int(k): v for k, v in mapping["idx_to_label"].items()}
    class_names = [idx_to_label[i] for i in range(len(idx_to_label))]

    train_df = pd.read_csv(args.splits_dir / "train.csv")
    val_df = pd.read_csv(args.splits_dir / "val.csv")
    test_df = pd.read_csv(args.splits_dir / "test.csv")

    # Leakage verification
    tr_l, va_l, te_l = set(train_df["lesion_id"]), set(val_df["lesion_id"]), set(test_df["lesion_id"])
    assert len(tr_l & va_l) == 0 and len(tr_l & te_l) == 0 and len(va_l & te_l) == 0, (
        "Data leakage detected between splits!"
    )

    model, checkpoint = load_trained_model(args.ckpt_path, len(class_names), device)
    pin_mem = device.type == "cuda"

    train_loader = DataLoader(
        EvalDataset(train_df), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        EvalDataset(val_df), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        EvalDataset(test_df), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin_mem,
    )

    # Inference passes
    y_train_true, train_probs = predict_standard(model, train_loader, device, "Train Eval")
    y_val_true, val_probs = predict_standard(model, val_loader, device, "Val Eval")
    y_test_true, std_test_probs = predict_standard(model, test_loader, device, "Standard Test Eval")
    _, tta_test_probs = predict_tta_4x(model, test_loader, device, "4x TTA Test Eval")

    train_acc = float(accuracy_score(y_train_true, np.argmax(train_probs, axis=1)))
    val_acc = float(accuracy_score(y_val_true, np.argmax(val_probs, axis=1)))
    val_macro_f1 = float(f1_score(y_val_true, np.argmax(val_probs, axis=1), average="macro", zero_division=0))

    std_test_acc = float(accuracy_score(y_test_true, np.argmax(std_test_probs, axis=1)))
    tta_pred = np.argmax(tta_test_probs, axis=1)
    tta_test_acc = float(accuracy_score(y_test_true, tta_pred))
    tta_macro_f1 = float(f1_score(y_test_true, tta_pred, average="macro", zero_division=0))
    tta_weighted_f1 = float(f1_score(y_test_true, tta_pred, average="weighted", zero_division=0))
    overfit_gap = train_acc - tta_test_acc

    metrics_df, macro_roc_auc = compute_per_class_metrics(y_test_true, tta_test_probs, class_names)
    mel_row = metrics_df.loc[metrics_df["class"] == "mel"].iloc[0]

    # Save structured CSVs
    metrics_csv_path = args.results_dir / "classification_metrics.csv"
    metrics_df.to_csv(metrics_csv_path, index=False)
    export_prediction_csvs(test_df, y_test_true, tta_test_probs, class_names, args.results_dir)

    # Build comprehensive text report
    summary_lines = [
        "====================================================================",
        "           HAM10000 EfficientNet-B0 Evaluation Report               ",
        "====================================================================",
        f"Checkpoint        : {args.ckpt_path} ({checkpoint.get('stage', '?')} Ep {checkpoint.get('epoch', '?')})",
        f"Device            : {device}",
        "",
        "--- 1. Dataset & Leakage Verification ---",
        f"Train Samples     : {len(train_df)} ({len(tr_l)} unique lesions)",
        f"Val Samples       : {len(val_df)} ({len(va_l)} unique lesions)",
        f"Test Samples      : {len(test_df)} ({len(te_l)} unique lesions)",
        "Lesion ID Overlap : 0 across Train / Val / Test (Verified)",
        "",
        "--- 2. Headline Metrics Comparison ---",
        f"Best Val Accuracy          : {val_acc * 100:.2f}% (Macro F1: {val_macro_f1:.4f})",
        f"Final Train Accuracy       : {train_acc * 100:.2f}%",
        f"Standard Test Accuracy     : {std_test_acc * 100:.2f}%",
        f"4x TTA Test Accuracy       : {tta_test_acc * 100:.2f}%",
        f"Overfitting Gap (Train-TTA): {overfit_gap * 100:+.2f}%",
        f"4x TTA Macro F1-Score      : {tta_macro_f1:.4f}",
        f"4x TTA Weighted F1-Score   : {tta_weighted_f1:.4f}",
        f"4x TTA Macro ROC-AUC (OvR) : {macro_roc_auc:.4f}",
        f"Melanoma (mel) Sensitivity : {mel_row['recall_sensitivity'] * 100:.2f}%",
        "",
        "--- 3. Full Per-Class Classification Table (4x TTA Test Set) ---",
        metrics_df.to_string(index=False),
        "",
        "--- 4. Sklearn Classification Report ---",
        classification_report(
            y_test_true, tta_pred, target_names=class_names, digits=4, zero_division=0
        ),
    ]
    summary_text = "\n".join(summary_lines)
    print(summary_text)
    (args.results_dir / "evaluation_summary.txt").write_text(summary_text, encoding="utf-8")

    # Generate 300 DPI publication figures
    plot_confusion_matrix(
        y_test_true, tta_pred, class_names, args.results_dir / "confusion_matrix.png"
    )
    plot_roc_curves(
        y_test_true, tta_test_probs, class_names, args.results_dir / "roc_curves.png"
    )
    plot_per_class_performance(metrics_df, args.results_dir / "per_class_performance.png")

    parsed = parse_history_from_log(args.log_file) if args.log_file else None
    if parsed is not None:
        history, stage1_epochs = parsed
        plot_training_curves(
            history, stage1_epochs, tta_test_acc, args.results_dir / "training_curves.png"
        )
    else:
        fallback_curves = args.ckpt_path.parent / "training_curves.png"
        if fallback_curves.is_file():
            (args.results_dir / "training_curves.png").write_bytes(fallback_curves.read_bytes())

    print(f"\nAll reports and 300 DPI figures saved to: {args.results_dir.resolve()}")


if __name__ == "__main__":
    main()
