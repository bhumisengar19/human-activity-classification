"""
Real-time webcam and prerecorded video inference for Human Activity Classification
(Standing vs Walking).

Features:
    - Supports both live webcam (--source 0) and prerecorded video files (--source video.mp4)
    - Temporal smoothing via rolling average over the last N frames (default: 12)
    - Lightweight OpenCV HOG person detector for colored bounding box overlay
    - Optional lightweight frame-difference motion score display
    - Live FPS counter and clean exit on pressing 'Q'

Usage:
    Webcam:
        python src/video_inference.py --source 0
    Prerecorded video:
        python src/video_inference.py --source test_images/sample_video.mp4
"""

import argparse
from collections import deque
import csv
import json
from pathlib import Path
import time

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


def init_person_detector():
    """Initialize OpenCV's built-in HOG + SVM pedestrian/person detector."""
    if not hasattr(cv2, "HOGDescriptor"):
        print("[WARNING] cv2.HOGDescriptor not available in this OpenCV build; skipping person boxes.")
        return None
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return hog


def compute_motion_score(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    """
    Compute a lightweight normalized frame-difference motion score in [0, 1].
    Higher values indicate more pixel movement between consecutive frames.
    """
    diff = cv2.absdiff(prev_gray, curr_gray)
    # Threshold out tiny sensor noise
    _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
    return float(np.mean(thresh) / 255.0)


def predict_rgb_region(model, rgb_region: np.ndarray, image_size: tuple) -> float:
    """Resize an RGB image region to 224x224 and return P(walking)."""
    resized = cv2.resize(rgb_region, image_size, interpolation=cv2.INTER_LINEAR)
    input_batch = np.expand_dims(resized.astype(np.float32), axis=0)
    return float(model.predict(input_batch, verbose=0)[0][0])


def center_square_crop(rgb_image: np.ndarray) -> np.ndarray:
    """Crop the largest centered square from an RGB frame to preserve aspect ratio."""
    h, w = rgb_image.shape[:2]
    side = min(h, w)
    y1 = (h - side) // 2
    x1 = (w - side) // 2
    return rgb_image[y1 : y1 + side, x1 : x1 + side]


def combine_cnn_and_motion(
    smoothed_prob: float,
    smoothed_motion: float,
    cnn_threshold: float,
    motion_threshold: float,
    class_names: list,
) -> tuple:
    """
    Combine MobileNetV2 walking probability with sustained rolling motion.

    Returns:
        (final_label, cnn_only_label, color_bgr)
    """
    cnn_is_walking = smoothed_prob >= cnn_threshold
    cnn_only_label = class_names[1].upper() if cnn_is_walking else class_names[0].upper()
    has_motion = smoothed_motion >= motion_threshold

    if cnn_is_walking and has_motion:
        return "WALKING", cnn_only_label, (0, 220, 0)              # Green
    if cnn_is_walking and not has_motion:
        return "STATIONARY / UNCERTAIN", cnn_only_label, (0, 220, 255)  # Yellow
    if not cnn_is_walking and not has_motion:
        return "STANDING", cnn_only_label, (255, 165, 0)          # Blue-orange
    return "UNCERTAIN", cnn_only_label, (0, 220, 255)             # Yellow


def run_video_inference(
    source: str,
    models_dir: Path,
    window_size: int = 12,
    motion_window: int = 10,
    detect_person: bool = True,
    output_path: Path = None,
    debug: bool = False,
    debug_dir: Path = None,
    threshold: float = 0.5,
    motion_threshold: float = None,
    calibrate_seconds: float = 3.0,
    max_debug_frames: int = 25,
    square_crop: bool = False,
) -> None:
    """Run real-time or prerecorded video inference with optional debug diagnostics."""
    model, class_names, image_size = load_model_and_classes(models_dir)
    hog = init_person_detector() if detect_person else None

    # Interpret numeric source (e.g. "0") as webcam device index
    cap_source = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_source)

    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    writer = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 20.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps_in, (width, height))

    csv_file = None
    csv_writer = None
    saved_debug_samples = 0
    if debug and debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        csv_file = open(debug_dir / "debug_log.csv", "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "frame", "timestamp", "raw_p_walking", "raw_p_standing",
            "smoothed_p_walking", "crop_p_walking", "raw_motion",
            "smoothed_motion", "motion_threshold", "cnn_only_label", "final_label",
        ])

    # Rolling windows for CNN probability and frame-to-frame motion
    prob_history = deque(maxlen=max(1, window_size))
    motion_history = deque(maxlen=max(1, motion_window))
    calib_samples = []
    calib_start_time = time.time()
    active_motion_thr = motion_threshold
    if active_motion_thr is None and calibrate_seconds <= 0:
        # Only if calibration is explicitly disabled and no threshold was given
        active_motion_thr = 0.0
        print("[WARNING] Both --motion_threshold and --calibrate_seconds=0 unset; motion gate disabled (thr=0.0).")
    elif active_motion_thr is None:
        print(f"Calibrating stationary motion baseline for {calibrate_seconds:.1f}s (please stand/sit still)...")

    prev_gray = None
    prev_time = time.time()
    fps = 0.0
    frame_count = 0
    cached_boxes = []

    print("Starting video inference. Press 'Q' to quit" + (" | 'S' to save debug frame." if debug else "."))

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("End of video stream reached.")
                break

            frame_count += 1
            raw_frame_copy = frame.copy() if debug else None

            # Preprocess full frame (optional square center-crop): BGR -> RGB, resize to 224x224
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            model_input_rgb = center_square_crop(rgb_frame) if square_crop else rgb_frame
            raw_prob = predict_rgb_region(model, model_input_rgb, image_size)
            raw_p_stand = 1.0 - raw_prob
            raw_label = class_names[1].upper() if raw_prob >= threshold else class_names[0].upper()
            prob_history.append(raw_prob)

            # Temporal smoothing: rolling average over the last N frames
            smoothed_prob = float(np.mean(prob_history))

            # Rolling grayscale frame-difference motion measurement
            gray_small = cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2GRAY)
            motion_score = 0.0
            if prev_gray is not None:
                motion_score = compute_motion_score(prev_gray, gray_small)
                motion_history.append(motion_score)
            prev_gray = gray_small
            smoothed_motion = float(np.mean(motion_history)) if motion_history else 0.0

            # Dynamic stationary baseline calibration if --motion_threshold was not passed
            is_calibrating = False
            if active_motion_thr is None:
                if (time.time() - calib_start_time) < calibrate_seconds:
                    is_calibrating = True
                    if prev_gray is not None and motion_history:
                        calib_samples.append(motion_score)
                    predicted_label = "CALIBRATING..."
                    cnn_only_label = class_names[1].upper() if smoothed_prob >= threshold else class_names[0].upper()
                    color = (200, 200, 200)
                else:
                    if calib_samples:
                        base_mean = float(np.mean(calib_samples))
                        base_std = float(np.std(calib_samples))
                        base_max = float(np.max(calib_samples))
                        active_motion_thr = max(base_mean + 2.5 * base_std, base_max * 1.25, 1e-4)
                    else:
                        active_motion_thr = 1e-4
                    print(
                        f"[CALIBRATION DONE] Stationary motion: mean={np.mean(calib_samples):.4f}, "
                        f"max={np.max(calib_samples):.4f} -> motion_threshold={active_motion_thr:.4f}"
                    )

            if not is_calibrating:
                predicted_label, cnn_only_label, color = combine_cnn_and_motion(
                    smoothed_prob=smoothed_prob,
                    smoothed_motion=smoothed_motion,
                    cnn_threshold=threshold,
                    motion_threshold=active_motion_thr,
                    class_names=class_names,
                )

            # Optional person detection (run every 3rd frame to keep FPS smooth)
            if hog is not None and frame_count % 3 == 1:
                h_orig, w_orig = frame.shape[:2]
                det_scale_w = min(480, w_orig)
                scale = det_scale_w / float(w_orig)
                det_frame = cv2.resize(frame, (det_scale_w, max(1, int(h_orig * scale))))
                boxes, _ = hog.detectMultiScale(
                    det_frame,
                    winStride=(8, 8),
                    padding=(8, 8),
                    scale=1.05,
                )
                cached_boxes = [
                    (int(x / scale), int(y / scale), int(w / scale), int(h / scale))
                    for (x, y, w, h) in boxes
                ]

            crop_p_walk = None
            best_crop_rgb = None
            if debug and cached_boxes:
                # Compare full-frame prediction against the largest HOG person crop
                bx, by, bw, bh = max(cached_boxes, key=lambda b: b[2] * b[3])
                if bw >= 64 and bh >= 64:
                    h_img, w_img = rgb_frame.shape[:2]
                    x1, y1 = max(0, bx), max(0, by)
                    x2, y2 = min(w_img, bx + bw), min(h_img, by + bh)
                    best_crop_rgb = rgb_frame[y1:y2, x1:x2]
                    if best_crop_rgb.size > 0:
                        crop_p_walk = predict_rgb_region(model, best_crop_rgb, image_size)

            for (x, y, w, h) in cached_boxes:
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame,
                    "Person (HOG)",
                    (x, max(y - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )

            # Calculate smoothed FPS (exponential moving average)
            curr_time = time.time()
            inst_fps = 1.0 / max(curr_time - prev_time, 1e-6)
            fps = inst_fps if fps == 0.0 else (0.9 * fps + 0.1 * inst_fps)
            prev_time = curr_time

            # Draw status overlay banner (expanded in debug mode)
            banner_h = 175 if debug else 105
            banner_w = 500 if debug else 430
            cv2.rectangle(frame, (10, 10), (banner_w, banner_h), (0, 0, 0), -1)
            cv2.putText(
                frame,
                f"Activity: {predicted_label}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.78,
                color,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"CNN P(walk): {smoothed_prob:.3f}  |  FPS: {fps:.1f}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            thr_str = f"{active_motion_thr:.4f}" if active_motion_thr is not None else "calibrating"
            cv2.putText(
                frame,
                f"Motion (avg {len(motion_history)}): {smoothed_motion:.4f} (thr={thr_str})",
                (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

            if debug:
                cv2.putText(
                    frame,
                    f"CNN-Only Raw: {raw_label} | P(w)={raw_prob:.3f} P(s)={raw_p_stand:.3f}",
                    (20, 122),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (180, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    f"CNN-Only Smoothed: {cnn_only_label} | P(w)={smoothed_prob:.3f} (thr={threshold:.2f})",
                    (20, 145),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (180, 255, 180),
                    1,
                    cv2.LINE_AA,
                )
                crop_str = f"{crop_p_walk:.3f}" if crop_p_walk is not None else "N/A (no HOG box)"
                cv2.putText(
                    frame,
                    f"Crop P(walk): {crop_str}",
                    (20, 168),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 220, 180),
                    1,
                    cv2.LINE_AA,
                )

                if csv_writer is not None:
                    csv_writer.writerow([
                        frame_count, f"{curr_time:.3f}", f"{raw_prob:.4f}", f"{raw_p_stand:.4f}",
                        f"{smoothed_prob:.4f}", f"{crop_p_walk:.4f}" if crop_p_walk is not None else "",
                        f"{motion_score:.4f}", f"{smoothed_motion:.4f}", thr_str,
                        cnn_only_label, predicted_label,
                    ])

            if writer is not None:
                writer.write(frame)

            cv2.imshow("Human Activity Classification - Standing vs Walking", frame)

            key = cv2.waitKey(1) & 0xFF
            # Save debug frame on 'S' or automatically every 10 frames (up to max_debug_frames)
            auto_save = (
                debug
                and debug_dir is not None
                and (frame_count % 10 == 1)
                and saved_debug_samples < max_debug_frames
            )
            if (key in (ord("s"), ord("S")) or auto_save) and debug and debug_dir is not None:
                saved_debug_samples += 1
                cv2.imwrite(str(debug_dir / f"raw_frame_{frame_count:04d}.jpg"), raw_frame_copy)
                cv2.imwrite(str(debug_dir / f"annotated_frame_{frame_count:04d}.jpg"), frame)
                if best_crop_rgb is not None:
                    cv2.imwrite(
                        str(debug_dir / f"crop_frame_{frame_count:04d}.jpg"),
                        cv2.cvtColor(best_crop_rgb, cv2.COLOR_RGB2BGR),
                    )

            # Exit when user presses 'Q' or 'q'
            if key in (ord("q"), ord("Q")):
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if csv_file is not None:
            csv_file.close()
        cv2.destroyAllWindows()
        print("Released video source and closed OpenCV windows.")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description="Video/Webcam inference for Standing vs Walking.")
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Webcam index (e.g. '0') or path to video file.",
    )
    parser.add_argument("--models_dir", type=Path, default=project_root / "models")
    parser.add_argument(
        "--window",
        type=int,
        default=12,
        help="Number of recent frames for temporal smoothing (recommended: 10-15).",
    )
    parser.add_argument(
        "--no_smooth",
        action="store_true",
        help="Disable temporal smoothing (sets window=1 to inspect raw frame predictions).",
    )
    parser.add_argument(
        "--no_detect",
        action="store_true",
        help="Disable HOG person bounding box detection for faster FPS.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug overlay, full-frame vs crop comparison, and frame/CSV logging.",
    )
    parser.add_argument(
        "--debug_dir",
        type=Path,
        default=project_root / "results" / "webcam_debug",
        help="Directory to save debug frames and debug_log.csv.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Decision threshold for CNN P(walking) (default: 0.5).",
    )
    parser.add_argument(
        "--motion_window",
        type=int,
        default=10,
        help="Number of recent frames for rolling motion averaging (default: 10).",
    )
    parser.add_argument(
        "--motion_threshold",
        type=float,
        default=None,
        help="Calibrated motion threshold. If omitted, calibrates stationary baseline at startup.",
    )
    parser.add_argument(
        "--calibrate_seconds",
        type=float,
        default=3.0,
        help="Seconds to measure stationary baseline when --motion_threshold is omitted (default: 3.0).",
    )
    parser.add_argument(
        "--max_debug_frames",
        type=int,
        default=25,
        help="Maximum auto-saved debug frames in --debug mode (default: 25).",
    )
    parser.add_argument(
        "--square_crop",
        action="store_true",
        help="Center-crop frame to a square before resizing to 224x224.",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Optional output video path (.mp4) to save annotated frames.",
    )
    args = parser.parse_args()

    effective_window = 1 if args.no_smooth else args.window
    run_video_inference(
        source=args.source,
        models_dir=args.models_dir,
        window_size=effective_window,
        motion_window=args.motion_window,
        detect_person=not args.no_detect,
        output_path=args.save,
        debug=args.debug,
        debug_dir=args.debug_dir,
        threshold=args.threshold,
        motion_threshold=args.motion_threshold,
        calibrate_seconds=args.calibrate_seconds,
        max_debug_frames=args.max_debug_frames,
        square_crop=args.square_crop,
    )
