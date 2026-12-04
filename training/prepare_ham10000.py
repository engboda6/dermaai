"""Standalone preprocessing & anti-leakage splitting script for HAM10000.

Outputs in <output-dir> (default: d:\\dermaai\\training\\cleaned_splits):
    - train.csv (80%)
    - val.csv   (10%)
    - test.csv  (10%)
    - label_mapping.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold

CLASSES: tuple[str, ...] = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
EXPORT_COLUMNS: list[str] = [
    "image_id",
    "lesion_id",
    "image_path",
    "dx",
    "label",
    "age",
    "sex",
    "localization",
]


def discover_image_paths(data_dir: Path) -> dict[str, str]:
    """Map image_id -> absolute file path across part_1 and part_2 directories."""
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


def is_readable_image(path: str) -> bool:
    """Verify image integrity using PIL.Image.verify()."""
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (OSError, UnidentifiedImageError, ValueError):
        return False


def clean_and_validate_metadata(data_dir: Path) -> pd.DataFrame:
    """Load metadata, drop duplicates/missing/corrupted images, clean fields."""
    csv_path = data_dir / "HAM10000_metadata.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    initial_count = len(df)

    # Drop duplicate image_id rows
    df = df.drop_duplicates(subset=["image_id"], keep="first").reset_index(drop=True)
    dup_removed = initial_count - len(df)

    # Map image_id -> actual file path and drop missing files
    path_map = discover_image_paths(data_dir)
    df["image_path"] = df["image_id"].map(path_map)
    missing_count = int(df["image_path"].isna().sum())
    df = df.dropna(subset=["image_path"]).reset_index(drop=True)

    # Verify image readability with PIL.Image.verify()
    valid_mask = df["image_path"].map(is_readable_image)
    corrupted_count = int((~valid_mask).sum())
    df = df.loc[valid_mask].reset_index(drop=True)

    # Clean metadata columns
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["age"] = df["age"].fillna(df["age"].median())
    df["sex"] = df["sex"].fillna("unknown").astype(str).str.strip().replace("", "unknown")
    df["localization"] = (
        df["localization"].fillna("unknown").astype(str).str.strip().replace("", "unknown")
    )

    # Encode deterministic integer labels (0..6)
    unknown_dx = set(df["dx"].unique()) - set(CLASSES)
    if unknown_dx:
        raise ValueError(f"Unexpected dx labels in metadata: {unknown_dx}")

    label_to_idx = {cls_name: idx for idx, cls_name in enumerate(CLASSES)}
    df["label"] = df["dx"].map(label_to_idx).astype(int)

    print(
        f"Integrity Check: initial={initial_count} | duplicates_dropped={dup_removed} | "
        f"missing_files_dropped={missing_count} | corrupted_dropped={corrupted_count} | "
        f"valid_remaining={len(df)}"
    )
    return df


def split_leakage_free(
    df: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into 80% Train / 10% Val / 10% Test grouped strictly by lesion_id."""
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

    # Zero-leakage assertions
    train_lesions = set(train_df["lesion_id"])
    val_lesions = set(val_df["lesion_id"])
    test_lesions = set(test_df["lesion_id"])

    assert len(train_lesions & val_lesions) == 0, "Leakage: Train and Val share lesion_id!"
    assert len(train_lesions & test_lesions) == 0, "Leakage: Train and Test share lesion_id!"
    assert len(val_lesions & test_lesions) == 0, "Leakage: Val and Test share lesion_id!"

    return train_df, val_df, test_df


def export_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Save CSV splits, label_mapping.json, and print summary table."""
    output_dir.mkdir(parents=True, exist_ok=True)

    label_to_idx = {cls_name: idx for idx, cls_name in enumerate(CLASSES)}
    idx_to_label = {str(idx): cls_name for cls_name, idx in label_to_idx.items()}
    mapping_path = output_dir / "label_mapping.json"
    mapping_path.write_text(
        json.dumps(
            {"label_to_idx": label_to_idx, "idx_to_label": idx_to_label},
            indent=2,
        ),
        encoding="utf-8",
    )

    train_df[EXPORT_COLUMNS].to_csv(output_dir / "train.csv", index=False)
    val_df[EXPORT_COLUMNS].to_csv(output_dir / "val.csv", index=False)
    test_df[EXPORT_COLUMNS].to_csv(output_dir / "test.csv", index=False)

    summary = pd.DataFrame(
        {
            "Train (80%)": train_df["dx"].value_counts(),
            "Val (10%)": val_df["dx"].value_counts(),
            "Test (10%)": test_df["dx"].value_counts(),
        }
    ).reindex(CLASSES).fillna(0).astype(int)
    summary["Total"] = summary.sum(axis=1)
    summary.loc["TOTAL"] = summary.sum(axis=0)

    print("\n=== Cleaned HAM10000 Split Summary (0 lesion_id overlap verified) ===")
    print(summary.to_string())
    print(f"\nExported files to: {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean, validate, and split HAM10000 dataset.")
    parser.add_argument("--data-dir", type=Path, default=Path(r"D:\Dataset 1\archive"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path(r"d:\dermaai\training\cleaned_splits")
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = clean_and_validate_metadata(args.data_dir)
    train_df, val_df, test_df = split_leakage_free(df, seed=args.seed)
    export_splits(train_df, val_df, test_df, args.output_dir)


if __name__ == "__main__":
    main()
