"""
Model training script for Human Activity Classification (Standing vs Walking)
using MobileNetV2 transfer learning.

Usage:
    python src/train.py
    python src/train.py --epochs 25 --fine_tune
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

try:
    from data_preprocessing import (
        IMAGE_SIZE,
        SEED,
        build_augmentation_layer,
        get_datasets,
        print_dataset_summary,
        set_seed,
    )
except ImportError:
    from src.data_preprocessing import (
        IMAGE_SIZE,
        SEED,
        build_augmentation_layer,
        get_datasets,
        print_dataset_summary,
        set_seed,
    )


def build_model(input_shape=(224, 224, 3), dropout_rate: float = 0.3) -> tuple:
    """
    Build a MobileNetV2 transfer learning model for binary classification.

    Returns:
        (model, base_model) so base_model can be selectively unfrozen for fine-tuning.
    """
    inputs = layers.Input(shape=input_shape, name="input_image")

    # Data augmentation is active only during training (model.fit)
    augmentation = build_augmentation_layer()
    x = augmentation(inputs)

    # Scale pixel values from [0, 255] to [-1, 1] (equivalent to mobilenet_v2.preprocess_input)
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenetv2_preprocess")(x)

    # Pretrained MobileNetV2 feature extractor (without ImageNet classification head)
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    # Keep BatchNormalization layers in inference mode while frozen
    x = base_model(x, training=False)

    # Custom binary classification head
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(dropout_rate, name="head_dropout_1")(x)
    x = layers.Dense(64, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.2, name="head_dropout_2")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output_prob")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="standing_vs_walking_mobilenetv2")
    return model, base_model


def merge_histories(hist1: Dict[str, List[float]], hist2: Dict[str, List[float]]) -> Dict[str, List[float]]:
    """Combine history dictionaries from initial training and fine-tuning."""
    merged: Dict[str, List[float]] = {}
    for key in hist1:
        merged[key] = list(hist1[key]) + list(hist2.get(key, []))
    return merged


def train(
    dataset_dir: Path,
    models_dir: Path,
    results_dir: Path,
    epochs: int = 25,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    fine_tune: bool = False,
    fine_tune_epochs: int = 10,
) -> None:
    """Train and optionally fine-tune the MobileNetV2 classifier."""
    set_seed(SEED)
    print_dataset_summary(dataset_dir)

    train_ds, val_ds, class_names = get_datasets(
        dataset_dir=dataset_dir,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        seed=SEED,
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "activity_classifier.keras"

    model, base_model = build_model(input_shape=(*IMAGE_SIZE, 3))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    print("\n--- Stage 1: Training custom classification head (base frozen) ---")
    history_stage1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )
    combined_history = {k: [float(v) for v in vals] for k, vals in history_stage1.history.items()}

    # Evaluate whether fine-tuning is requested or justified
    best_val_acc = max(combined_history.get("val_accuracy", [0.0]))
    if fine_tune or best_val_acc < 0.90:
        print(
            f"\n--- Stage 2: Fine-tuning top MobileNetV2 layers "
            f"(best Stage 1 val_accuracy={best_val_acc:.4f}) ---"
        )
        base_model.trainable = True
        # Freeze early layers; fine-tune only the last 25 layers
        for layer in base_model.layers[:-25]:
            layer.trainable = False
        # Keep BatchNormalization layers frozen for stability on small datasets
        for layer in base_model.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )

        best_stage1_val_loss = min(combined_history.get("val_loss", [float("inf")]))
        fine_tune_callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=4,
                restore_best_weights=True,
                verbose=1,
            ),
            ModelCheckpoint(
                filepath=str(model_path),
                monitor="val_loss",
                save_best_only=True,
                initial_value_threshold=best_stage1_val_loss,
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                min_lr=1e-7,
                verbose=1,
            ),
        ]

        total_epochs = len(combined_history["loss"]) + fine_tune_epochs
        history_stage2 = model.fit(
            train_ds,
            validation_data=val_ds,
            initial_epoch=len(combined_history["loss"]),
            epochs=total_epochs,
            callbacks=fine_tune_callbacks,
        )
        stage2_clean = {k: [float(v) for v in vals] for k, vals in history_stage2.history.items()}
        combined_history = merge_histories(combined_history, stage2_clean)

    # Save final model if ModelCheckpoint didn't already overwrite with best
    if not model_path.exists():
        model.save(model_path)

    # Save class mapping and model configuration
    config = {
        "class_names": class_names,
        "class_indices": {name: idx for idx, name in enumerate(class_names)},
        "image_size": list(IMAGE_SIZE),
        "seed": SEED,
        "batch_size": batch_size,
        "model_architecture": "MobileNetV2 (ImageNet) + GAP + Dropout + Dense(64) + Sigmoid",
    }
    config_path = models_dir / "class_indices.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    history_path = results_dir / "training_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(combined_history, f, indent=2)

    print(f"\nSaved best model to: {model_path}")
    print(f"Saved class mapping & config to: {config_path}")
    print(f"Saved training history to: {history_path}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description="Train Standing vs Walking MobileNetV2 model.")
    parser.add_argument("--dataset_dir", type=Path, default=project_root / "dataset")
    parser.add_argument("--models_dir", type=Path, default=project_root / "models")
    parser.add_argument("--results_dir", type=Path, default=project_root / "results")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--fine_tune", action="store_true", help="Always run Stage 2 fine-tuning.")
    parser.add_argument("--fine_tune_epochs", type=int, default=10)
    args = parser.parse_args()

    train(
        dataset_dir=args.dataset_dir,
        models_dir=args.models_dir,
        results_dir=args.results_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        fine_tune=args.fine_tune,
        fine_tune_epochs=args.fine_tune_epochs,
    )
