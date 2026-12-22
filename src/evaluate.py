"""
Evaluation script for the trained Standing vs Walking classifier.

Generates:
    - results/accuracy_plot.png
    - results/loss_plot.png
    - results/confusion_matrix.png
    - results/classification_report.txt

Usage:
    python src/evaluate.py
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import tensorflow as tf

try:
    from data_preprocessing import IMAGE_SIZE, SEED, get_datasets, set_seed
except ImportError:
    from src.data_preprocessing import IMAGE_SIZE, SEED, get_datasets, set_seed


def plot_training_curves(history: dict, results_dir: Path) -> None:
    """Plot and save training/validation accuracy and loss graphs."""
    epochs = range(1, len(history["accuracy"]) + 1)

    # Accuracy plot
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["accuracy"], marker="o", label="Training Accuracy")
    plt.plot(epochs, history["val_accuracy"], marker="s", label="Validation Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim(0.0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "accuracy_plot.png", dpi=150)
    plt.close()

    # Loss plot
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["loss"], marker="o", label="Training Loss")
    plt.plot(epochs, history["val_loss"], marker="s", label="Validation Loss")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "loss_plot.png", dpi=150)
    plt.close()


def evaluate_split(
    model: tf.keras.Model,
    split_ds: tf.data.Dataset,
    split_name: str,
    class_names: list,
    cm_path: Path,
    report_path: Path,
) -> None:
    """Evaluate model on a single dataset split and save confusion matrix + report."""
    y_true = []
    y_probs = []
    for images, labels in split_ds:
        preds = model.predict(images, verbose=0).flatten()
        y_probs.extend(preds.tolist())
        y_true.extend(labels.numpy().flatten().astype(int).tolist())

    y_true = np.array(y_true)
    y_probs = np.array(y_probs)
    y_pred = (y_probs >= 0.5).astype(int)

    overall_acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    report_str = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[c.upper() for c in class_names],
        yticklabels=[c.upper() for c in class_names],
    )
    plt.title(f"Confusion Matrix ({split_name} Set)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close()

    report_lines = [
        f"=== Human Activity Classification Evaluation Report ({split_name}) ===",
        f"{split_name} Samples : {len(y_true)}",
        f"Overall Accuracy   : {overall_acc:.4f} ({overall_acc * 100:.2f}%)",
        f"Weighted Precision : {precision:.4f}",
        f"Weighted Recall    : {recall:.4f}",
        f"Weighted F1-Score  : {f1:.4f}",
        "",
        "Detailed Classification Report:",
        report_str,
    ]

    if len(y_true) < 50:
        report_lines.append(
            f"Note: The {split_name.lower()} set contains fewer than 50 images. "
            "Metrics on a small sample have higher variance and should be "
            "interpreted with caution."
        )

    full_report = "\n".join(report_lines)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(full_report + "\n")

    print("\n" + full_report)
    print(f"Saved confusion matrix to: {cm_path}")
    print(f"Saved classification report to: {report_path}")


def evaluate(
    dataset_dir: Path,
    models_dir: Path,
    results_dir: Path,
    batch_size: int = 16,
) -> None:
    """Run evaluation on validation (and test, if present) and save plots and metrics."""
    set_seed(SEED)
    results_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "activity_classifier.keras"
    config_path = models_dir / "class_indices.json"
    history_path = results_dir / "training_history.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run src/train.py first.")

    model = tf.keras.models.load_model(model_path)

    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        class_names = config["class_names"]
    else:
        class_names = ["standing", "walking"]

    if history_path.exists():
        with open(history_path, "r", encoding="utf-8") as f:
            history = json.load(f)
        plot_training_curves(history, results_dir)
        print("Saved accuracy_plot.png and loss_plot.png")
    else:
        print(f"[WARNING] {history_path} not found; skipping accuracy/loss curve plots.")

    # Evaluate validation set
    _, val_ds, _ = get_datasets(
        dataset_dir=dataset_dir,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        seed=SEED,
    )
    evaluate_split(
        model=model,
        split_ds=val_ds,
        split_name="Validation",
        class_names=class_names,
        cm_path=results_dir / "confusion_matrix.png",
        report_path=results_dir / "classification_report.txt",
    )

    # Evaluate held-out test set if present
    test_dir = dataset_dir / "test"
    if test_dir.exists():
        test_ds = tf.keras.utils.image_dataset_from_directory(
            test_dir,
            labels="inferred",
            label_mode="binary",
            class_names=class_names,
            color_mode="rgb",
            batch_size=batch_size,
            image_size=IMAGE_SIZE,
            shuffle=False,
        ).cache().prefetch(buffer_size=tf.data.AUTOTUNE)
        evaluate_split(
            model=model,
            split_ds=test_ds,
            split_name="Test",
            class_names=class_names,
            cm_path=results_dir / "test_confusion_matrix.png",
            report_path=results_dir / "test_classification_report.txt",
        )


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description="Evaluate trained Standing vs Walking model.")
    parser.add_argument("--dataset_dir", type=Path, default=project_root / "dataset")
    parser.add_argument("--models_dir", type=Path, default=project_root / "models")
    parser.add_argument("--results_dir", type=Path, default=project_root / "results")
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    evaluate(
        dataset_dir=args.dataset_dir,
        models_dir=args.models_dir,
        results_dir=args.results_dir,
        batch_size=args.batch_size,
    )
