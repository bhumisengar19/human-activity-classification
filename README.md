# Human Activity Classification Using Deep Learning

This project uses transfer learning with **MobileNetV2** to classify human activity into two categories:
- **Standing (Static)**
- **Walking**

It also includes single-image prediction and OpenCV webcam inference with rolling motion analysis to make live video predictions more stable and practical. This project was developed as part of the **EyeROV** internship technical assignment.

<p align="center">
  <img src="results/pred_standing_sample.jpg" width="220" alt="Standing prediction example" />
  &nbsp;&nbsp;&nbsp;
  <img src="results/pred_walking_sample.jpg" width="220" alt="Walking prediction example" />
</p>
<p align="center"><em>Sample predictions from the trained MobileNetV2 classifier on validation images.</em></p>

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset Details](#dataset-details)
- [Data Preprocessing](#data-preprocessing)
- [Model Architecture](#model-architecture)
- [Training Configuration](#training-configuration)
- [Model Evaluation](#model-evaluation)
- [Project Demonstration and Result Images](#project-demonstration-and-result-images)
- [Image Inference](#image-inference)
- [Webcam Inference](#webcam-inference)
- [Installation and Setup](#installation-and-setup)
- [Project Structure](#project-structure)
- [Limitations and Future Improvements](#limitations-and-future-improvements)
- [Technologies Used](#technologies-used)

---

## Project Overview

The project follows a complete supervised computer vision workflow:

1. **Dataset collection and inspection** from two Roboflow Universe exports (`v3` and `v2`).
2. **Data cleaning and duplicate removal** using image verification and SHA-256 hashing.
3. **Image preprocessing** (`224x224` RGB conversion, source-stem grouping, and 70/15/15 splitting).
4. **Transfer learning using MobileNetV2** pretrained on ImageNet.
5. **Model training and validation** with early stopping, checkpointing, and learning-rate scheduling.
6. **Testing on a held-out test dataset** never touched during training or model selection.
7. **Single-image prediction** via OpenCV and TensorFlow.
8. **Webcam inference** using OpenCV video capture.
9. **Motion-aware prediction** combining frame-level CNN probabilities with rolling frame differences.

```mermaid
flowchart LR
    A["Raw Datasets (v3 and v2)"] --> B["Clean, SHA-256 Deduplicate, Group by Stem"]
    B --> C["70/15/15 Split (Train / Val / Test)"]
    C --> D["MobileNetV2 Transfer Learning"]
    D --> E["Evaluate on Val and Held-Out Test"]
    D --> F["Single-Image Inference"]
    D --> G["Webcam Inference + Rolling Motion Gate"]
```

---

## Dataset Details

- **Source:** [Roboflow Universe — Human Activity Detection](https://universe.roboflow.com/ss-wq1cw/human-activity-detection-hrscm)
- **Versions Used:**
  - `v3` (`raw_dataset/`): 2,584 unaugmented `256x256` images across four classes.
  - `v2` (`raw_dataset_v2/`): 6,153 `256x256` images including 3x Roboflow training augmentations (-6° to +6° rotation and 0–1 px Gaussian blur).
- **License:** **CC BY 4.0** (attribution to the Roboflow dataset author as stated in `README.dataset.txt` in both exports).

Only **standing** and **walking** were retained for this assignment; **sitting** and **jogging** were excluded from training and evaluation. Duplicate images were removed using SHA-256 hashes, and images were grouped by source stem (`stand-<id>`, `walk-<id>`) so that augmented `v2` variants were restricted strictly to the training split while validation and test splits contain only unaugmented `v3` images.

| Split | Standing | Walking | Total |
|---|---:|---:|---:|
| Training | 796 | 796 | 1,592 |
| Validation | 73 | 73 | 146 |
| Testing | 73 | 73 | 146 |
| **Total** | **942** | **942** | **1,884** |

> **Note:** These numbers are image-file counts. Training includes `v2` augmented variants alongside `v3` originals (representing 338 unique original source stems per class in training, 73 in validation, and 73 in testing). Because the images come from a single Roboflow project, these splits do not establish independence across separate recording sessions.

The raw downloaded folders (`raw_dataset/`, `raw_dataset_v2/`) are ignored by `.gitignore` and not stored in Git. To reconstruct `dataset/`, download both `v3` and `v2` in **Folder Structure** format from the Roboflow link above, extract them to `raw_dataset/` and `raw_dataset_v2/`, and run `src\data_preprocessing.py`.

---

## Data Preprocessing

Implemented in `src/data_preprocessing.py`:

- **Image loading & class filtering:** Walks source directories and retains only `standing` and `walking` folders (`sitting` and `jogging` are ignored).
- **Corrupted image handling:** Verifies every file with `PIL.Image.verify()` and `cv2.imread()` (0 corrupted images found in `v2`/`v3`).
- **Duplicate removal:** Computes SHA-256 hashes across all scanned images (1,316 exact duplicates skipped).
- **Source-stem grouping:** Extracts source stems (`extract_source_group()`) so all variants of the same original image stay in the same split, preventing near-duplicate leakage between training, validation, and testing.
- **Class balancing & splitting:** Balances classes to 484 unique original stems per class and splits 70/15/15 (`SEED = 42`) into `dataset/train/`, `dataset/val/`, and `dataset/test/`.
- **Resizing & RGB conversion:** Converts all images to `RGB` and resizes to `224x224` JPEGs.
- **Training-only augmentation:** `build_augmentation_layer()` applies `RandomFlip("horizontal")`, `RandomRotation(0.05)`, `RandomZoom(0.1)`, and `RandomBrightness(0.1)` only during `training=True` in `model.fit()`.

---

## Model Architecture

The classifier in `src/train.py` uses **MobileNetV2** pretrained on ImageNet (`include_top=False`) as a frozen feature extractor, paired with a lightweight binary classification head. MobileNetV2 was selected because it provides strong pretrained visual features with low computational cost, avoiding the overfitting that occurs when training a CNN from scratch on a small dataset.

```mermaid
flowchart TD
    A["Input Image (224 x 224 x 3 RGB)"] --> B["Training-Only Augmentation"]
    B --> C["Rescaling to [-1, 1]"]
    C --> D["MobileNetV2 Backbone (ImageNet, Frozen)"]
    D --> E["GlobalAveragePooling2D (1280)"]
    E --> F["Dropout (0.3)"]
    F --> G["Dense (64, ReLU)"]
    G --> H["Dropout (0.2)"]
    H --> I["Dense (1, Sigmoid)"]
    I --> J["Standing (0) / Walking (1)"]
```

- **Binary class mapping (`models/class_indices.json`):** `standing = 0`, `walking = 1`.
- **Callbacks:** `EarlyStopping` (patience=6, restoring best weights), `ModelCheckpoint` (saving best `val_loss` to `models/activity_classifier.keras`), and `ReduceLROnPlateau` (factor=0.5, patience=3).
- **Optional fine-tuning:** Stage 2 unfreezes the last 25 backbone layers (with `BatchNormalization` kept frozen) at `lr=1e-5` only if `--fine_tune` is passed or Stage 1 `val_accuracy < 0.90`. Since Stage 1 reached `1.0000` validation accuracy, Stage 2 was skipped automatically.

---

## Training Configuration

| Parameter | Value |
|---|---|
| Input image size | `224 x 224 x 3` (RGB) |
| Pretrained weights | ImageNet (`MobileNetV2`) |
| Batch size | `16` |
| Epoch limit | `25` (stopped at Epoch 15 via `EarlyStopping`, best weights from Epoch 9) |
| Optimizer | `Adam` |
| Initial learning rate | `1e-3` (reduced to `2.5e-4` by `ReduceLROnPlateau`) |
| Loss function | `binary_crossentropy` |
| Random seed | `42` |
| Early stopping | `monitor="val_loss"`, `patience=6`, `restore_best_weights=True` |
| Transfer learning mode | Frozen MobileNetV2 base (`2,257,984` non-trainable, `82,049` trainable params) |

---

## Model Evaluation

The saved model (`models/activity_classifier.keras`) was evaluated separately on the unaugmented validation set (146 images: 73 standing, 73 walking) and held-out test set (146 images: 73 standing, 73 walking). Test data was never used during training or model selection.

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 100% | 100% |
| Precision | 1.00 | 1.00 |
| Recall | 1.00 | 1.00 |
| F1-score | 1.00 | 1.00 |
| Incorrect predictions | 0 | 0 |

> **Important:** The validation and test images come from the same Roboflow project and a similar indoor corridor environment. These metrics do **not** represent 100% real-world accuracy; performance on a different webcam, room, lighting condition, person, or camera angle will differ.

---

## Project Demonstration and Result Images

### A. Dataset Samples
<p align="center">
  <img src="results/sample_training_grid.png" width="520" alt="Sample training grid" />
</p>
<p align="center"><em>Example images from the prepared standing and walking dataset.</em></p>

### B. Training Accuracy and Loss
<table>
  <tr>
    <td align="center">
      <img src="results/accuracy_plot.png" width="420" alt="Training and validation accuracy" /><br/>
      <em>Training and validation accuracy across epochs.</em>
    </td>
    <td align="center">
      <img src="results/loss_plot.png" width="420" alt="Training and validation loss" /><br/>
      <em>Training and validation loss across epochs.</em>
    </td>
  </tr>
</table>

### C. Validation and Test Confusion Matrices
<table>
  <tr>
    <td align="center">
      <img src="results/confusion_matrix.png" width="380" alt="Validation confusion matrix" /><br/>
      <em>Confusion matrix on the validation dataset.</em>
    </td>
    <td align="center">
      <img src="results/test_confusion_matrix.png" width="380" alt="Test confusion matrix" /><br/>
      <em>Confusion matrix on the held-out test dataset.</em>
    </td>
  </tr>
</table>

### D. Single-Image Prediction Examples
<table>
  <tr>
    <td align="center">
      <img src="results/pred_standing_sample.jpg" width="240" alt="Standing prediction" /><br/>
      <em>Example model prediction for a standing image.</em>
    </td>
    <td align="center">
      <img src="results/pred_walking_sample.jpg" width="240" alt="Walking prediction" /><br/>
      <em>Example model prediction for a walking image.</em>
    </td>
  </tr>
</table>

### E. Test Sample Inputs
<table>
  <tr>
    <td align="center">
      <img src="test_images/standing_sample.jpg" width="224" alt="Standing sample input" /><br/>
      <em><code>test_images/standing_sample.jpg</code></em>
    </td>
    <td align="center">
      <img src="test_images/walking_sample.jpg" width="224" alt="Walking sample input" /><br/>
      <em><code>test_images/walking_sample.jpg</code></em>
    </td>
  </tr>
</table>

---

## Image Inference

Run `src/predict_image.py` on a single image path:

```powershell
python src\predict_image.py --image test_images\standing_sample.jpg
python src\predict_image.py --image test_images\walking_sample.jpg
```

Optional flags:
- `--save <path>`: Save the annotated output image (e.g., `--save results\pred_out.jpg`).
- `--no_show`: Skip opening the OpenCV display window.
- `--models_dir <path>`: Custom model directory (defaults to `models/`).

The script prints the predicted class (`STANDING` or `WALKING`) and confidence percentage, and displays the annotated image.

---

## Webcam Inference

Run `src/video_inference.py` for live webcam inference:

```powershell
python src\video_inference.py --source 0 --calibrate_seconds 3.0
```

How the pipeline works:
1. Captures frames via OpenCV (`--source 0` for webcam or `--source path\to\video.mp4` for video files).
2. Converts each frame to `RGB`, resizes to `224x224`, and runs MobileNetV2 (`--window 12` rolling probability average).
3. Computes grayscale frame differences (`compute_motion_score()`) averaged over a rolling window (`--motion_window 10`).
4. Calibrates the stationary camera-noise baseline during startup (`--calibrate_seconds 3.0`) unless `--motion_threshold` is explicitly specified.
5. Combines the CNN prediction with the rolling motion score, draws optional HOG person bounding boxes (`Person (HOG)`), displays FPS, and exits cleanly when **`Q`** is pressed.

| CNN Result | Motion Level | Final Result |
|---|---|---|
| Walking | High | Walking |
| Walking | Low | Stationary / Uncertain |
| Standing | Low | Standing |
| Standing | High | Uncertain |

Supported CLI flags: `--source`, `--models_dir`, `--window`, `--no_smooth`, `--no_detect`, `--debug`, `--debug_dir`, `--threshold`, `--motion_window`, `--motion_threshold`, `--calibrate_seconds`, `--max_debug_frames`, `--square_crop`, and `--save`.

> **Note:** Frame differencing measures general pixel changes, not human walking specifically. Camera movement, lighting changes, or background motion can raise the motion score. This is a frame-based image classifier with an inference-time motion gate, not a true temporal deep learning model.

---

## Installation and Setup

All commands below are for **Windows PowerShell**. Inference requires `models/activity_classifier.keras` and `models/class_indices.json`; training requires `dataset/` (or `raw_dataset/` + `raw_dataset_v2/` to rebuild `dataset/`). Run all scripts from the repository root (`human-activity-classification/`).

### Clone Repository
```powershell
git clone https://github.com/bhumisengar19/human-activity-classification.git
cd human-activity-classification
```

### Create Virtual Environment (Python 3.11)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install Dependencies
```powershell
pip install -r requirements.txt
```

### Run Image Inference
```powershell
python src\predict_image.py --image test_images\standing_sample.jpg
```

### Run Webcam Inference
```powershell
python src\video_inference.py --source 0 --calibrate_seconds 3.0
```

### Prepare Dataset and Train the Model
If `dataset/` is not already present, download the Roboflow `v3` and `v2` Folder Structure exports into `raw_dataset/` and `raw_dataset_v2/`, then run:
```powershell
python src\data_preprocessing.py --raw_dirs raw_dataset raw_dataset_v2
python src\train.py
python src\evaluate.py
```

*(For a single raw dataset folder, `python src\data_preprocessing.py --raw_dir raw_dataset` is also supported; if `dataset/` already exists, `python src\data_preprocessing.py --visualize_only` inspects counts and regenerates the sample grid.)*

---

## Project Structure

```text
human-activity-classification/
├── src/
│   ├── data_preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict_image.py
│   └── video_inference.py
├── dataset/
│   ├── train/
│   ├── val/
│   └── test/
├── models/
│   ├── activity_classifier.keras
│   └── class_indices.json
├── results/
│   ├── accuracy_plot.png
│   ├── loss_plot.png
│   ├── confusion_matrix.png
│   ├── test_confusion_matrix.png
│   ├── classification_report.txt
│   ├── test_classification_report.txt
│   ├── training_history.json
│   ├── sample_training_grid.png
│   ├── pred_standing_sample.jpg
│   └── pred_walking_sample.jpg
├── test_images/
│   ├── standing_sample.jpg
│   └── walking_sample.jpg
├── README.md
├── PROJECT_AUDIT.md
├── requirements.txt
└── .gitignore
```

---

## Limitations and Future Improvements

### Known Limitations
1. The CNN classifies individual frames rather than learning motion sequences.
2. Only `standing` and `walking` are supported; `sitting` and `jogging` are not supported classes.
3. Webcam predictions vary with framing (full-body vs. close-up), background, camera angle, lighting, and distance.
4. Frame differencing responds to any pixel change, including camera shake or background movement.
5. The dataset comes from a limited indoor corridor environment.
6. The current evaluation does not establish generalization to independent recording sessions, and live webcam playback was not tested in this automated environment.

### Future Improvements
- Collect more diverse standing and walking images across varied rooms, outdoor scenes, lighting, and camera angles.
- Use consistent person detection and cropping during both training and inference.
- Explore MediaPipe pose landmarks or CNN-LSTM sequence models for true temporal action recognition.
- Evaluate on independently recorded webcam videos.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python (`3.11`) | Main implementation |
| TensorFlow / Keras | Deep learning model |
| MobileNetV2 | Transfer learning backbone |
| OpenCV | Image and webcam processing |
| NumPy | Numerical operations |
| Matplotlib | Training plots |
| scikit-learn | Evaluation metrics |
| Seaborn | Confusion matrix visualization |
| Pillow | Image verification and resizing |
