"""
Single-image inference script for Human Activity Classification (Standing vs Walking).

Usage:
    python src/predict_image.py --image test_images/person.jpg
    python src/predict_image.py --image test_images/person.jpg --save results/pred_person.jpg --no_show
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf


def load_model_and_classes(models_dir: Path):
    """Load the trained Keras model and class name mapping."""
    model_path = models_dir / "activity_classifier.keras"
    config_path = models_dir / "class_indices.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run src/train.py first.")

    model = tf.keras.models.load_model(model_path)

    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        class_names = config["class_names"]
        image_size = tuple(config.get("image_size", [224, 224]))
    else:
        class_names = ["standing", "walking"]
        image_size = (224, 224)

    return model, class_names, image_size


def predict_single_image(
    image_path: Path,
    models_dir: Path,
    show: bool = True,
    save_path: Path = None,
) -> tuple:
    """
    Run inference on a single image, print the result, and display/save the annotated image.
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    bgr_image = cv2.imread(str(image_path))
    if bgr_image is None:
        raise ValueError(f"Could not decode image: {image_path}")

    model, class_names, image_size = load_model_and_classes(models_dir)

    # Convert BGR (OpenCV) -> RGB and resize to 224x224
    # Note: The saved model includes the Rescaling([-1, 1]) preprocessing layer.
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb_image, image_size, interpolation=cv2.INTER_LINEAR)
    input_batch = np.expand_dims(resized.astype(np.float32), axis=0)

    # Binary sigmoid output: probability of class_names[1] ('walking')
    prob = float(model.predict(input_batch, verbose=0)[0][0])

    if prob >= 0.5:
        predicted_label = class_names[1].upper()
        confidence = prob * 100.0
        box_color = (0, 200, 0)  # Green for walking
    else:
        predicted_label = class_names[0].upper()
        confidence = (1.0 - prob) * 100.0
        box_color = (255, 165, 0)  # Blue/Orange tint in BGR for standing

    print(f"Predicted Activity: {predicted_label}")
    print(f"Confidence: {confidence:.2f}%")

    # Overlay prediction text on the original image (auto-scaled to image width)
    annotated = bgr_image.copy()
    img_h, img_w = annotated.shape[:2]
    label_text = f"{predicted_label} ({confidence:.2f}%)"
    font_scale = max(0.42, min(0.85, img_w / 380.0))
    thickness = 1 if font_scale < 0.6 else 2
    (text_w, text_h), baseline = cv2.getTextSize(
        label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    pad = 8
    cv2.rectangle(
        annotated,
        (6, 6),
        (min(img_w - 6, 6 + text_w + 2 * pad), 6 + text_h + baseline + 2 * pad),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        annotated,
        label_text,
        (6 + pad, 6 + pad + text_h),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        box_color,
        thickness,
        cv2.LINE_AA,
    )

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), annotated)
        print(f"Saved annotated image to: {save_path}")

    if show:
        cv2.imshow("Human Activity Prediction", annotated)
        print("Press any key on the image window to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return predicted_label, confidence


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description="Predict Standing vs Walking on a single image.")
    parser.add_argument("--image", type=Path, required=True, help="Path to input image.")
    parser.add_argument("--models_dir", type=Path, default=project_root / "models")
    parser.add_argument("--save", type=Path, default=None, help="Optional path to save annotated image.")
    parser.add_argument("--no_show", action="store_true", help="Do not open GUI window.")
    args = parser.parse_args()

    predict_single_image(
        image_path=args.image,
        models_dir=args.models_dir,
        show=not args.no_show,
        save_path=args.save,
    )
