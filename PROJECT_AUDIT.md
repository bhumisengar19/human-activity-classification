# Project Audit

Complete file and folder audit for `human-activity-classification`.

| Path | Purpose | Required for Run / Train / Eval | Action Taken |
|---|---|---|---|
| `src/data_preprocessing.py` | Cleans raw Roboflow exports, deduplicates via SHA-256, groups by source stem, and builds `224x224` RGB `train`/`val`/`test` splits | Required (training & evaluation) | Retained |
| `src/train.py` | Builds and trains the MobileNetV2 transfer learning classifier (`SEED=42`) | Required (training) | Retained |
| `src/evaluate.py` | Generates accuracy/loss curves, confusion matrices, and classification reports for `val/` and `test/` | Required (evaluation) | Retained |
| `src/predict_image.py` | Runs single-image inference and saves/displays annotated output | Required (inference) | Retained |
| `src/video_inference.py` | Runs webcam/video inference with temporal smoothing, HOG person boxes, and motion-aware decision logic | Required (inference) | Retained |
| `src/__pycache__/` | Compiled Python `.pyc` bytecode cache | No (auto-regenerated) | Deleted |
| `dataset/train/`, `dataset/val/`, `dataset/test/` | Organized 70/15/15 split (`1,592` train, `146` val, `146` test, `224x224` RGB) | Required (training & evaluation) | Retained |
| `raw_dataset/` | Extracted Roboflow `v3` dataset (`CC BY 4.0` README preserved) | Required only to re-run preprocessing | Retained locally (gitignored) |
| `raw_dataset_v2/` | Extracted Roboflow `v2` dataset (`CC BY 4.0` README preserved) | Required only to re-run combined preprocessing | Retained locally (gitignored) |
| `models/activity_classifier.keras` | Final trained MobileNetV2 model | Required (evaluation & inference) | Retained |
| `models/class_indices.json` | Binary class mapping (`standing: 0`, `walking: 1`) and model config | Required (evaluation & inference) | Retained |
| `models/activity_classifier_v3_backup.keras` | Earlier `v3`-only model backup | No (historical backup) | Moved to `archive/` (gitignored) |
| `results/accuracy_plot.png`, `results/loss_plot.png` | Training and validation accuracy/loss curves | Submission artifact | Retained |
| `results/confusion_matrix.png`, `results/test_confusion_matrix.png` | Validation and held-out test confusion matrices | Submission artifact | Retained |
| `results/classification_report.txt`, `results/test_classification_report.txt` | Precision, recall, F1-score, and accuracy reports | Submission artifact | Retained |
| `results/training_history.json` | Saved epoch-by-epoch metrics from `train.py` | Required by `evaluate.py` for plots | Retained |
| `results/sample_training_grid.png` | 3x3 sample training grid | Submission artifact | Retained |
| `results/pred_standing_sample.jpg`, `results/pred_walking_sample.jpg` | Single-image prediction demonstration outputs | Submission artifact | Retained |
| `results/webcam_debug/` | Temporary sitting screenshot debug output | No (temporary debug artifact) | Deleted |
| `test_images/standing_sample.jpg`, `test_images/walking_sample.jpg` | Sample images for quick `predict_image.py` testing | Demonstration artifact | Added from `dataset/test/` |
| `.venv/` | Local Python 3.11 virtual environment | Required locally (excluded from git) | Retained locally (gitignored) |
| `requirements.txt`, `.gitignore`, `README.md`, `PROJECT_AUDIT.md` | Dependencies, git hygiene, and project documentation | Required (setup & submission) | Updated & retained |
