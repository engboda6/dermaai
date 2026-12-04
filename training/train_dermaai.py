"""Local Deep Learning training pipeline for DermaAI (HAM10000 -> TFLite)."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf

DX_TO_NAME = {
    "akiec": "Actinic Keratosis",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis",
    "df": "Dermatofibroma",
    "nv": "Melanocytic Nevus",
    "mel": "Melanoma",
    "vasc": "Vascular Lesion",
}

CLASS_NAMES = sorted(DX_TO_NAME.values())
NAME_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IMG_SIZE = 224


def load_metadata(data_dir: Path) -> pd.DataFrame:
    """Load HAM10000 metadata and resolve full image paths across part_1/part_2."""
    csv_path = data_dir / "HAM10000_metadata.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    image_paths = {}
    for part in ("HAM10000_images_part_1", "HAM10000_images_part_2"):
        part_dir = data_dir / part
        if part_dir.exists():
            for p in part_dir.glob("*.jpg"):
                image_paths[p.stem] = str(p)

    df["image_path"] = df["image_id"].map(image_paths)
    missing = df["image_path"].isna().sum()
    if missing > 0:
        print(f"Warning: {missing} images not found on disk; dropping them.")
        df = df.dropna(subset=["image_path"]).reset_index(drop=True)

    df["class_name"] = df["dx"].map(DX_TO_NAME)
    df["label"] = df["class_name"].map(NAME_TO_IDX)
    return df


def make_dataset(
    paths: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    training: bool,
) -> tf.data.Dataset:
    """Build a tf.data.Dataset yielding raw [0, 255] float32 RGB images."""
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(buffer_size=min(len(paths), 2048), seed=42)

    def _load_image(path, label):
        raw = tf.io.read_file(path)
        img = tf.image.decode_jpeg(raw, channels=3)
        img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
        img = tf.cast(img, tf.float32)  # EfficientNetB0 expects 0..255
        return img, label

    ds = ds.map(_load_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def build_model(num_classes: int) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build EfficientNet-B0 classifier with built-in augmentation."""
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.2),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="data_augmentation",
    )

    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), dtype=tf.float32)
    x = augmentation(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="dermaai_efficientnet_b0")
    return model, base_model


def export_tflite(model: tf.keras.Model, tflite_path: Path) -> None:
    """Convert Keras model to TFLite and verify input/output tensors."""
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_bytes = converter.convert()
    tflite_path.write_bytes(tflite_bytes)

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_details = interpreter.get_input_details()[0]
    out_details = interpreter.get_output_details()[0]

    dummy = np.random.uniform(0, 255, size=(1, IMG_SIZE, IMG_SIZE, 3)).astype(np.float32)
    interpreter.set_tensor(in_details["index"], dummy)
    interpreter.invoke()
    preds = interpreter.get_tensor(out_details["index"])

    print(f"TFLite saved: {tflite_path} ({tflite_path.stat().st_size / 1e6:.2f} MB)")
    print(f"  Input:  {in_details['shape']} {in_details['dtype']}")
    print(f"  Output: {out_details['shape']} {out_details['dtype']} (sum={preds.sum():.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DermaAI EfficientNet-B0 locally")
    parser.add_argument("--data-dir", type=Path, default=Path(r"D:\Dataset 1\archive"))
    parser.add_argument("--output-dir", type=Path, default=Path(r"d:\dermaai\training\output"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs-head", type=int, default=6)
    parser.add_argument("--epochs-finetune", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="Run 1 batch smoke test")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(42)

    print(f"TensorFlow {tf.__version__} | Devices: {tf.config.list_physical_devices()}")
    df = load_metadata(args.data_dir)
    print(f"Loaded {len(df)} images across {len(CLASS_NAMES)} classes.")
    print(df["class_name"].value_counts().to_string())

    # Lesion-grouped stratified 80/20 split to avoid lesion leakage
    sgkf = StratifiedGroupKFold(n_splits=5)
    train_idx, val_idx = next(sgkf.split(df, df["label"], groups=df["lesion_id"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    print(f"Split: {len(train_df)} train | {len(val_df)} val (grouped by lesion_id)")

    weights_arr = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(CLASS_NAMES)),
        y=train_df["label"].to_numpy(),
    )
    class_weights = {i: float(w) for i, w in enumerate(weights_arr)}

    train_ds = make_dataset(
        train_df["image_path"].to_numpy(),
        train_df["label"].to_numpy(),
        args.batch_size,
        training=True,
    )
    val_ds = make_dataset(
        val_df["image_path"].to_numpy(),
        val_df["label"].to_numpy(),
        args.batch_size,
        training=False,
    )

    model, base_model = build_model(len(CLASS_NAMES))

    if args.dry_run:
        print("Running dry-run smoke test (1 epoch, 2 steps)...")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.fit(train_ds.take(2), validation_data=val_ds.take(1), epochs=1)
        export_tflite(model, args.output_dir / "smoke_test.tflite")
        return

    ckpt_path = args.output_dir / "best_model.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(ckpt_path), monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=3, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, verbose=1
        ),
    ]

    print("\n--- Stage 1: Training classification head ---")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_head,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    print("\n--- Stage 2: Fine-tuning top EfficientNet layers ---")
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_finetune,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    if ckpt_path.exists():
        model = tf.keras.models.load_model(ckpt_path)

    print("\n--- Evaluating on validation set ---")
    y_true = val_df["label"].to_numpy()
    y_prob = model.predict(val_ds, verbose=1)
    y_pred = np.argmax(y_prob, axis=1)
    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, digits=4, zero_division=0
    )
    print(report)

    tflite_path = args.output_dir / "efficientnet_b0_dermaai.tflite"
    export_tflite(model, tflite_path)

    summary = {
        "class_names": CLASS_NAMES,
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "val_accuracy": float(np.mean(y_pred == y_true)),
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (args.output_dir / "classification_report.txt").write_text(
        report, encoding="utf-8"
    )
    print("Training complete!")


if __name__ == "__main__":
    main()
