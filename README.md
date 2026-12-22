# Human Activity Classification: Standing vs Walking

## 1. Project Overview
This project implements a binary image classifier to distinguish **Standing** from **Walking** using MobileNetV2 transfer learning in TensorFlow/Keras, along with single-image and webcam/video inference scripts in OpenCV.

## 2. Assignment Objective
- Build and train a binary classifier for `standing` (0) and `walking` (1) using transfer learning.
- Prepare a clean, deduplicated dataset without train/validation/test data leakage.
- Evaluate the trained model using accuracy/loss curves, confusion matrices, and precision, recall, and F1-score.
- Demonstrate inference on individual images and live webcam or prerecorded video streams, accounting for the limitations of frame-based classification on motion activities.

## 3. Technologies Used
- Python 3.11
- TensorFlow / Keras (`2.18.1`)
- MobileNetV2 (ImageNet pretrained weights)
- OpenCV (`4.14.0`)
- NumPy (`2.0.2`)
- Matplotlib (`3.11.2`) & Seaborn (`0.13.2`)
- Scikit-learn (`1.9.1`)
- Pillow (`13.0.0`)

## 4. Dataset Source and Attribution
- **Source:** [Roboflow Universe — Human Activity Detection](https://universe.roboflow.com/ss-wq1cw/human-activity-detection-hrscm) (`v3` unaugmented in `raw_dataset/` and `v2` augmented in `raw_dataset_v2/`)
- **License:** CC BY 4.0 (attribution to the Roboflow dataset author as stated in `raw_dataset/README.dataset.txt` and `raw_dataset_v2/README.dataset.txt`).
- **Classes Used:** `standing` and `walking` only (`sitting` and `jogging` were excluded).

## 5. Dataset Preparation and Class Distribution
- `raw_dataset/` (`v3`) contains 647 `standing` and 484 `walking` unaugmented images (`256x256`).
- `raw_dataset_v2/` (`v2`) contains 1,620 `standing` and 1,249 `walking` images, including 3x Roboflow training augmentations (-6° to +6° rotation, 0–1 px Gaussian blur).
- `src/data_preprocessing.py` removes corrupted files (0 found) and exact SHA-256 duplicates (1,316 removed), groups images by source stem (`stand-<id>`, `walk-<id>`) so augmented variants are never counted as independent samples or split across splits, balances classes to 484 unique original stems each, and resizes all images to `224x224` RGB:

| Split | Standing | Walking | Total | Notes |
|---|---|---|---|---|
| `dataset/train/` | 796 | 796 | 1,592 | 338 original stems/class (`v3` + `v2` variants) |
| `dataset/val/` | 73 | 73 | 146 | 73 original stems/class (unaugmented `v3` only) |
| `dataset/test/` | 73 | 73 | 146 | 73 original stems/class (unaugmented `v3` only) |

## 6. Model Architecture and Training Approach
- **Why Transfer Learning:** With a modest number of unique source images, training a deep CNN from scratch risks overfitting. Freezing MobileNetV2's ImageNet backbone (`2,257,984` parameters) reuses general visual features while training only a small classification head (`82,049` parameters).
- **Architecture:**
  `Input (224x224x3)` -> `Training-Only Augmentation (Horizontal Flip, Small Rotation, Zoom, Brightness)` -> `Rescaling(1/127.5, offset=-1.0)` -> `MobileNetV2 (frozen)` -> `GlobalAveragePooling2D` -> `Dropout(0.3)` -> `Dense(64, ReLU)` -> `Dropout(0.2)` -> `Dense(1, Sigmoid)`
- **Training Configuration (`SEED = 42`, CPU):**
  - Optimizer: Adam (`lr = 1e-3`, reduced to `2.5e-4` via `ReduceLROnPlateau`)
  - Loss: Binary cross-entropy
  - Callbacks: `EarlyStopping` (patience=6), `ModelCheckpoint`, `ReduceLROnPlateau`
  - Stopped at Epoch 15 and restored best weights from Epoch 9 (`val_loss = 0.00112`). Stage 2 fine-tuning was skipped automatically because Stage 1 `val_accuracy` reached `1.0000` (`>= 0.90`).

## 7. Evaluation Methodology and Actual Results
`src/evaluate.py` evaluates `models/activity_classifier.keras` on the unaugmented `val/` (146 images) and held-out `test/` (146 images) splits without using `test/` during training or model selection:

| Split | Samples | Accuracy | Precision | Recall | F1-Score | Confusion Matrix |
|---|---|---|---|---|---|---|
| Validation (`dataset/val/`) | 146 | 1.0000 (100.00%) | 1.0000 | 1.0000 | 1.0000 | 73/73 Standing, 73/73 Walking |
| Held-Out Test (`dataset/test/`) | 146 | 1.0000 (100.00%) | 1.0000 | 1.0000 | 1.0000 | 73/73 Standing, 73/73 Walking |

Generated outputs in `results/`: `accuracy_plot.png`, `loss_plot.png`, `confusion_matrix.png`, `test_confusion_matrix.png`, `classification_report.txt`, and `test_classification_report.txt`.

## 8. How to Install Dependencies (Windows PowerShell)
```powershell
cd human-activity-classification
uv venv --python 3.11 .venv
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

## 9. How to Train the Model
```powershell
# (Optional) Rebuild dataset/ from raw_dataset/ and raw_dataset_v2/
python src\data_preprocessing.py --raw_dirs raw_dataset raw_dataset_v2

# Train and evaluate
python src\train.py
python src\evaluate.py
```

## 10. How to Run Image Prediction
```powershell
python src\predict_image.py --image test_images\standing_sample.jpg --no_show --save results\pred_standing_sample.jpg
python src\predict_image.py --image test_images\walking_sample.jpg --no_show --save results\pred_walking_sample.jpg
```

## 11. How to Run Webcam / Video Inference
```powershell
# Live webcam with 3-second stationary motion calibration (press Q to exit)
python src\video_inference.py --source 0 --calibrate_seconds 3.0

# Debug mode (shows CNN-only raw/smoothed probabilities, motion score, and HOG crop comparison)
python src\video_inference.py --source 0 --debug --calibrate_seconds 3.0

# Prerecorded video with a calibrated motion threshold
python src\video_inference.py --source path\to\video.mp4 --motion_threshold 0.035
```

## 12. Motion-Aware Prediction Explanation
The MobileNetV2 CNN predicts from **individual frames** (`224x224` RGB), not video sequences. Motion analysis in `src/video_inference.py` is an additional inference-time step that computes a rolling grayscale frame-difference score (`--motion_window`, default 10 frames) and combines it with the smoothed CNN probability:
- `CNN = WALKING` and `Motion >= threshold` -> `WALKING`
- `CNN = WALKING` and `Motion < threshold` -> `STATIONARY / UNCERTAIN`
- `CNN = STANDING` and `Motion < threshold` -> `STANDING`
- `CNN = STANDING` and `Motion >= threshold` -> `UNCERTAIN`

## 13. Known Limitations
- **Single-environment dataset:** Both `v2` and `v3` come from the same indoor corridor dataset, so high validation/test accuracy does not guarantee generalization to different rooms, lighting, or camera angles.
- **Full-body framing assumption:** Training images show full-body subjects; close-up webcam framing (e.g., head-and-shoulders while seated) is out-of-distribution and can trigger high-confidence `WALKING` false positives in CNN-only mode.
- **Frame-based CNN vs. temporal modeling:** Grayscale frame differencing detects any pixel change (such as camera exposure shifts or arm movement), not specifically walking leg motion. True temporal recognition requires a sequence model (e.g., CNN + LSTM or pose-keypoint sequences).
- **Live webcam verification:** Live webcam GUI playback (`--source 0`) was not executed in this automated environment and must be verified locally on your machine.
