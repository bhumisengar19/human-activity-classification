"""
Data preparation, cleaning, splitting, augmentation, and loading utilities
for Human Activity Classification (Standing vs Walking).

Usage (to organize a raw Roboflow export into dataset/train and dataset/val):
    python src/data_preprocessing.py --raw_dir path/to/raw_dataset --max_per_class 100

Usage (to inspect and visualize an already-organized dataset/):
    python src/data_preprocessing.py --visualize_only
"""

import argparse
import hashlib
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, UnidentifiedImageError
import tensorflow as tf
from tensorflow.keras import layers

# Fixed random seed for reproducibility across runs
SEED = 42
IMAGE_SIZE = (224, 224)
TARGET_CLASSES = ("standing", "walking")
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def set_seed(seed: int = SEED) -> None:
    """Set random seeds for Python, NumPy, and TensorFlow."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hash of a file to detect exact duplicate images."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def is_valid_image(file_path: Path) -> bool:
    """
    Verify that a file is a readable, non-corrupted image with valid dimensions.
    """
    try:
        with Image.open(file_path) as img:
            img.verify()
        # Re-open with OpenCV to ensure pixel decoding works cleanly
        bgr = cv2.imread(str(file_path))
        if bgr is None or bgr.size == 0:
            return False
        h, w = bgr.shape[:2]
        if h < 32 or w < 32:
            return False
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def extract_source_group(filename: str) -> str:
    """
    Extract a source video/clip identifier from a filename to prevent data leakage.

    Roboflow video-frame exports often look like:
        'walk_clip01_frame12_jpg.rf.abc123.jpg' -> group 'walk_clip01'
    Whereas numbered image datasets look like:
        'stand-1000_jpg.rf.abc123.jpg' -> group 'stand-1000' (each image is independent)

    Only explicit frame suffixes (_frame01, _frm02, _f12, _img03) are stripped so
    standalone numbered images like 'stand-1000' are not collapsed into one group.
    """
    stem = filename.split(".rf.")[0]
    # Remove trailing image extension tokens that Roboflow embeds (e.g., _jpg, _png)
    stem = re.sub(r"_(jpg|jpeg|png|bmp|webp)$", "", stem, flags=re.IGNORECASE)
    # Remove explicit frame numbering suffixes like _frame001, _frm12, _f05, -img03
    group = re.sub(r"([_-](frame|frm|f|img)\d+)$", "", stem, flags=re.IGNORECASE)
    return group if group else stem


def collect_clean_images(
    raw_dir: Path,
    target_classes: Tuple[str, ...] = TARGET_CLASSES,
    max_per_class: int = 100,
    seed: int = SEED,
) -> Dict[str, List[Path]]:
    """
    Scan raw_dir for folders matching target_classes (case-insensitive),
    remove corrupted and duplicate images, and sample up to max_per_class images.
    """
    rng = random.Random(seed)
    seen_hashes = set()
    collected: Dict[str, List[Path]] = {cls: [] for cls in target_classes}

    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {raw_dir}\n"
            "Please download the dataset from:\n"
            "https://universe.roboflow.com/ss-wq1cw/human-activity-detection-hrscm"
        )

    # Walk subdirectories so both flat (raw_dir/standing) and split (raw_dir/train/standing) work
    for root, _, files in os.walk(raw_dir):
        folder_name = Path(root).name.lower().strip()
        if folder_name not in target_classes:
            continue

        for fname in sorted(files):
            fpath = Path(root) / fname
            if fpath.suffix.lower() not in VALID_EXTENSIONS:
                continue

            if not is_valid_image(fpath):
                print(f"[SKIP] Corrupted or unreadable image: {fpath}")
                continue

            file_hash = compute_file_hash(fpath)
            if file_hash in seen_hashes:
                print(f"[SKIP] Duplicate image: {fpath}")
                continue

            seen_hashes.add(file_hash)
            collected[folder_name].append(fpath)

    # Shuffle deterministically and cap at max_per_class
    for cls in target_classes:
        rng.shuffle(collected[cls])
        if max_per_class and len(collected[cls]) > max_per_class:
            collected[cls] = collected[cls][:max_per_class]

    return collected


def group_aware_split(
    image_paths: List[Path],
    val_ratio: float = 0.2,
    seed: int = SEED,
) -> Tuple[List[Path], List[Path]]:
    """
    Split image_paths into (train_paths, val_paths) while keeping frames from the
    same source video/group in the same split to avoid data leakage.
    """
    rng = random.Random(seed)
    groups: Dict[str, List[Path]] = {}
    for path in image_paths:
        group_id = extract_source_group(path.name)
        groups.setdefault(group_id, []).append(path)

    group_keys = list(groups.keys())
    rng.shuffle(group_keys)

    target_val_count = max(1, int(round(len(image_paths) * val_ratio)))
    train_paths: List[Path] = []
    val_paths: List[Path] = []

    for key in group_keys:
        items = groups[key]
        if len(val_paths) < target_val_count and len(val_paths) + len(items) <= target_val_count + 2:
            val_paths.extend(items)
        else:
            train_paths.extend(items)

    # Fallback: if there are multiple groups but none fit the size cap,
    # move the smallest group to val_paths without splitting any group.
    if not val_paths and len(group_keys) >= 2:
        smallest_key = min(group_keys, key=lambda k: len(groups[k]))
        val_paths = list(groups[smallest_key])
        train_paths = [p for k in group_keys if k != smallest_key for p in groups[k]]
    elif not val_paths and len(train_paths) > 1:
        # Only when all images belong to a single group
        val_paths = train_paths[:target_val_count]
        train_paths = train_paths[target_val_count:]

    return train_paths, val_paths


def save_resized_rgb(src_path: Path, dst_path: Path, size: Tuple[int, int] = IMAGE_SIZE) -> None:
    """Load an image, convert to RGB, resize to 224x224, and save as JPEG."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as img:
        rgb_img = img.convert("RGB")
        resized_img = rgb_img.resize(size, Image.Resampling.BILINEAR)
        resized_img.save(dst_path, format="JPEG", quality=95)


def collect_clean_images_multi(
    raw_dirs: List[Tuple[str, Path]],
    target_classes: Tuple[str, ...] = TARGET_CLASSES,
    max_per_class: int = 0,
    seed: int = SEED,
) -> Tuple[Dict[str, List[Tuple[str, Path]]], Dict[str, int]]:
    """
    Scan multiple (version_tag, raw_dir) sources for target_classes,
    remove corrupted images and exact SHA-256 duplicates, and return
    {class_name: [(version_tag, path), ...]} plus deduplication stats.
    """
    rng = random.Random(seed)
    seen_hashes = set()
    collected: Dict[str, List[Tuple[str, Path]]] = {cls: [] for cls in target_classes}
    stats = {"corrupted": 0, "duplicates": 0}

    for ver_tag, raw_dir in raw_dirs:
        if not raw_dir.exists():
            raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

        for root, _, files in os.walk(raw_dir):
            folder_name = Path(root).name.lower().strip()
            if folder_name not in target_classes:
                continue

            for fname in sorted(files):
                fpath = Path(root) / fname
                if fpath.suffix.lower() not in VALID_EXTENSIONS:
                    continue

                if not is_valid_image(fpath):
                    stats["corrupted"] += 1
                    continue

                file_hash = compute_file_hash(fpath)
                if file_hash in seen_hashes:
                    stats["duplicates"] += 1
                    continue

                seen_hashes.add(file_hash)
                collected[folder_name].append((ver_tag, fpath))

    for cls in target_classes:
        rng.shuffle(collected[cls])
        if max_per_class and max_per_class > 0 and len(collected[cls]) > max_per_class:
            collected[cls] = collected[cls][:max_per_class]

    return collected, stats


def prepare_combined_dataset(
    raw_dirs: List[Tuple[str, Path]],
    output_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    balance_classes: bool = True,
    seed: int = SEED,
) -> None:
    """
    Combine multiple Roboflow dataset versions (v3 unaugmented + v2 augmented),
    deduplicate by SHA-256, and split unique source stems 70/15/15 into
    train/val/test. Validation and test splits use ONLY unaugmented v3 images,
    while train includes v3 + v2 variants of the train source stems only
    (zero source-group leakage across splits).
    """
    rng = random.Random(seed)
    collected, stats = collect_clean_images_multi(raw_dirs, TARGET_CLASSES, max_per_class=0, seed=seed)
    print(f"\nDeduplication stats: skipped {stats['corrupted']} corrupted, {stats['duplicates']} exact SHA-256 duplicates.")

    # Group all images by source stem so augmented variants are never counted as independent samples
    class_groups: Dict[str, Dict[str, List[Tuple[str, Path]]]] = {}
    for cls in TARGET_CLASSES:
        groups: Dict[str, List[Tuple[str, Path]]] = {}
        for ver_tag, path in collected[cls]:
            grp = extract_source_group(path.name)
            groups.setdefault(grp, []).append((ver_tag, path))
        class_groups[cls] = groups

    # Determine balanced number of unique original source stems (must have a v3 original)
    v3_keys_by_cls = {
        cls: sorted([k for k, items in class_groups[cls].items() if any(v == "v3" for v, _ in items)])
        for cls in TARGET_CLASSES
    }
    min_source_groups = min(len(v3_keys_by_cls[cls]) for cls in TARGET_CLASSES)

    split_data: Dict[str, Dict[str, List[Tuple[str, Path]]]] = {"train": {}, "val": {}, "test": {}}
    print("\n=== Unique Original Source-Stem Split (70 / 15 / 15) ===")

    for cls in TARGET_CLASSES:
        keys = list(v3_keys_by_cls[cls])
        rng.shuffle(keys)
        if balance_classes:
            keys = keys[:min_source_groups]

        n_total = len(keys)
        n_val = int(round(n_total * val_ratio))
        n_test = int(round(n_total * test_ratio))
        n_train = n_total - n_val - n_test

        train_keys = set(keys[:n_train])
        val_keys = set(keys[n_train : n_train + n_val])
        test_keys = set(keys[n_train + n_val :])

        train_items: List[Tuple[str, Path]] = []
        val_items: List[Tuple[str, Path]] = []
        test_items: List[Tuple[str, Path]] = []

        for k in keys:
            items = class_groups[cls][k]
            if k in train_keys:
                train_items.extend(items)
            elif k in val_keys:
                val_items.extend([item for item in items if item[0] == "v3"][:1])
            else:
                test_items.extend([item for item in items if item[0] == "v3"][:1])

        split_data["train"][cls] = train_items
        split_data["val"][cls] = val_items
        split_data["test"][cls] = test_items

        print(
            f"  {cls:8s}: {n_total} original stems -> "
            f"train={len(train_keys)} stems ({len(train_items)} files incl. v2 variants), "
            f"val={len(val_keys)} stems ({len(val_items)} v3 files), "
            f"test={len(test_keys)} stems ({len(test_items)} v3 files)"
        )

    if balance_classes:
        min_train_files = min(len(split_data["train"][cls]) for cls in TARGET_CLASSES)
        for cls in TARGET_CLASSES:
            rng.shuffle(split_data["train"][cls])
            split_data["train"][cls] = split_data["train"][cls][:min_train_files]

    for cls in TARGET_CLASSES:
        for split in ("train", "val", "test"):
            split_cls_dir = output_dir / split / cls
            if split_cls_dir.exists():
                for old_file in split_cls_dir.iterdir():
                    if old_file.is_file() and old_file.suffix.lower() in VALID_EXTENSIONS:
                        old_file.unlink()
            for idx, (ver_tag, src) in enumerate(split_data[split][cls]):
                dst = split_cls_dir / f"{ver_tag}_{cls}_{idx:04d}.jpg"
                save_resized_rgb(src, dst)

    print_dataset_summary(output_dir)


def prepare_dataset(
    raw_dir: Path,
    output_dir: Path,
    max_per_class: int = 100,
    val_ratio: float = 0.2,
    seed: int = SEED,
) -> None:
    """
    Clean, resize (224x224 RGB), and split raw_dir into output_dir/train and output_dir/val.
    """
    collected = collect_clean_images(raw_dir, TARGET_CLASSES, max_per_class, seed)

    for cls in TARGET_CLASSES:
        paths = collected[cls]
        if not paths:
            print(
                f"[WARNING] No images found for class '{cls}' in {raw_dir}. "
                "Make sure you exported the Roboflow dataset in 'Folder Structure' format."
            )
            continue

        # Clear existing images in target split folders to prevent stale-file leakage on re-runs
        for split in ("train", "val"):
            split_cls_dir = output_dir / split / cls
            if split_cls_dir.exists():
                for old_file in split_cls_dir.iterdir():
                    if old_file.is_file() and old_file.suffix.lower() in VALID_EXTENSIONS:
                        old_file.unlink()

        train_paths, val_paths = group_aware_split(paths, val_ratio=val_ratio, seed=seed)

        for idx, src in enumerate(train_paths):
            dst = output_dir / "train" / cls / f"{cls}_{idx:04d}.jpg"
            save_resized_rgb(src, dst)

        for idx, src in enumerate(val_paths):
            dst = output_dir / "val" / cls / f"{cls}_{idx:04d}.jpg"
            save_resized_rgb(src, dst)

    print_dataset_summary(output_dir)


def print_dataset_summary(dataset_dir: Path) -> Dict[str, Dict[str, int]]:
    """Print and return the image count for every class and split."""
    summary: Dict[str, Dict[str, int]] = {}
    print("\n=== Dataset Summary ===")
    splits = ("train", "val", "test") if (dataset_dir / "test").exists() else ("train", "val")
    for split in splits:
        summary[split] = {}
        split_total = 0
        for cls in TARGET_CLASSES:
            cls_dir = dataset_dir / split / cls
            count = 0
            if cls_dir.exists():
                count = len([
                    f for f in cls_dir.iterdir()
                    if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS
                ])
            summary[split][cls] = count
            split_total += count
            print(f"  {split:5s} / {cls:8s}: {count} images")
        print(f"  {split:5s} total     : {split_total} images\n")
    return summary


def build_augmentation_layer() -> tf.keras.Sequential:
    """
    Create training-only data augmentation layer.

    Uses mild transformations so the semantic meaning of 'standing' vs 'walking'
    is preserved (no vertical flips or extreme rotations).
    """
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=SEED),
            layers.RandomRotation(0.05, seed=SEED),      # ~ +/- 18 degrees
            layers.RandomZoom(0.1, seed=SEED),           # +/- 10% zoom
            layers.RandomBrightness(0.1, seed=SEED),     # mild brightness variation
        ],
        name="training_augmentation",
    )


def get_datasets(
    dataset_dir: Path,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    batch_size: int = 16,
    seed: int = SEED,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, List[str]]:
    """
    Load train and validation datasets using Keras image_dataset_from_directory.
    Returns (train_ds, val_ds, class_names).
    """
    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"

    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            f"Expected 'train' and 'val' directories inside {dataset_dir}."
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="binary",
        class_names=list(TARGET_CLASSES),
        color_mode="rgb",
        batch_size=batch_size,
        image_size=image_size,
        shuffle=True,
        seed=seed,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="binary",
        class_names=list(TARGET_CLASSES),
        color_mode="rgb",
        batch_size=batch_size,
        image_size=image_size,
        shuffle=False,
    )

    class_names = train_ds.class_names

    # Optimize pipeline performance with caching and prefetching
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=autotune)
    val_ds = val_ds.cache().prefetch(buffer_size=autotune)

    return train_ds, val_ds, class_names


def save_sample_training_grid(
    dataset_dir: Path,
    output_path: Path,
    num_samples: int = 9,
) -> None:
    """Display and save a 3x3 grid of sample training images with their labels."""
    train_ds, _, class_names = get_datasets(dataset_dir, batch_size=num_samples)

    for images, labels in train_ds.take(1):
        plt.figure(figsize=(9, 9))
        count = min(num_samples, images.shape[0])
        for i in range(count):
            ax = plt.subplot(3, 3, i + 1)
            plt.imshow(images[i].numpy().astype("uint8"))
            label_idx = int(labels[i].numpy().item())
            plt.title(class_names[label_idx].upper(), fontsize=11, fontweight="bold")
            plt.axis("off")

        plt.suptitle("Sample Training Images (Standing vs Walking)", fontsize=14)
        plt.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"Saved sample training grid to: {output_path}")


if __name__ == "__main__":
    set_seed(SEED)
    project_root = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description="Prepare and inspect Standing vs Walking dataset.")
    parser.add_argument(
        "--raw_dir",
        type=Path,
        default=None,
        help="Path to a single raw downloaded Roboflow dataset folder.",
    )
    parser.add_argument(
        "--raw_dirs",
        nargs="+",
        type=Path,
        default=None,
        help="Multiple raw dataset folders to combine (e.g., raw_dataset raw_dataset_v2).",
    )
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=project_root / "dataset",
        help="Destination organized dataset directory.",
    )
    parser.add_argument(
        "--max_per_class",
        type=int,
        default=100,
        help="Maximum number of images to retain per class (0 = no cap).",
    )
    parser.add_argument(
        "--visualize_only",
        action="store_true",
        help="Skip raw preparation and only print counts + save sample training grid.",
    )
    args = parser.parse_args()

    if args.raw_dirs and not args.visualize_only:
        tagged_dirs = []
        for idx, d in enumerate(args.raw_dirs):
            tag = "v2" if "v2" in d.name.lower() else ("v3" if idx == 0 else f"src{idx+1}")
            tagged_dirs.append((tag, d))
        prepare_combined_dataset(
            raw_dirs=tagged_dirs,
            output_dir=args.dataset_dir,
            balance_classes=True,
        )
    elif args.raw_dir and not args.visualize_only:
        prepare_dataset(
            raw_dir=args.raw_dir,
            output_dir=args.dataset_dir,
            max_per_class=args.max_per_class,
        )
    else:
        print_dataset_summary(args.dataset_dir)

    # Save sample grid if training images exist
    train_standing = list((args.dataset_dir / "train" / "standing").glob("*"))
    train_walking = list((args.dataset_dir / "train" / "walking").glob("*"))
    if train_standing or train_walking:
        save_sample_training_grid(
            args.dataset_dir,
            project_root / "results" / "sample_training_grid.png",
        )
    else:
        print(
            "No training images found in dataset/train/.\n"
            "Download the dataset from:\n"
            "  https://universe.roboflow.com/ss-wq1cw/human-activity-detection-hrscm\n"
            "Then run:\n"
            "  python src/data_preprocessing.py --raw_dir path/to/downloaded_folder"
        )
