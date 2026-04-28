from __future__ import annotations
"""
prepare_classifier_data.py — Organise datasets into the classifier directory
structure expected by train_classifier.py.

Run:
    python prepare_classifier_data.py

What it does:
  1. Collects images for each hazard class from the paths below.
  2. Resizes every image to CLASSIFIER_IMAGE_SIZE (224x224).
  3. Copies them to data/classifier/{class_name}/.
  4. Prints a final per-class count.
"""

import os
import glob
import random
import cv2
from tqdm import tqdm

from config import CLASSIFIER_DATA_DIR, CLASSIFIER_IMAGE_SIZE, HAZARD_CLASSES
from logger import get_logger

logger = get_logger()

# =============================================================================
# DATASET PATHS  (already configured for your machine)
# =============================================================================

BASE = r"C:\Users\RANVIR\OneDrive\Desktop\ClearSight"

# Fog images — RTTS real-world + ITS synthetic hazy
FOG_DIRS = [
    os.path.join(BASE, "RTTS", "JPEGImages"),
    os.path.join(BASE, "ITS", "archive", "hazy"),
]

# Rain — Rain100L folder; files named rain-*.png are rainy, norain-*.png are clear
RAIN_DIR = os.path.join(BASE, "Rain")

# Snow — synthetic subfolder only (gt subfolder is the paired clear images)
SNOW_DIRS = [
    os.path.join(BASE, "snow", "synthetic"),
]

# Low-light — ExDark dataset with 12 object-class subfolders
LOWLIGHT_DIRS = [
    os.path.join(BASE, "Dark"),   # scanned recursively across all subfolders
]

# Clear — ITS clear images + snow ground-truth pairs + COCO + Rain norain images
# (norain images from Rain100L added programmatically below)
CLEAR_DIRS = [
    os.path.join(BASE, "ITS", "archive", "clear"),
    os.path.join(BASE, "snow", "gt"),
    os.path.join(BASE, "coco_clear", "tiny_coco", "train2017"),
    os.path.join(BASE, "coco_clear", "tiny_coco", "val2017"),
]

# Glare — no dedicated dataset; auto-detected from COCO images
GLARE_AUTO_SCAN_DIRS = [
    os.path.join(BASE, "coco_clear", "tiny_coco", "train2017"),
    os.path.join(BASE, "coco_clear", "tiny_coco", "val2017"),
    os.path.join(BASE, "ITS", "archive", "clear"),
]

# Max images copied per class — keeps training dataset balanced
MAX_PER_CLASS = 1500

# =============================================================================
# HELPERS
# =============================================================================

def _collect_images(directories: list[str], recursive: bool = True) -> list[str]:
    """Collect all image paths from a list of directories.

    Args:
        directories: List of directory paths to scan.
        recursive:   If True, walk into subdirectories.

    Returns:
        Deduplicated sorted list of image file paths.
    """
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
    paths = []
    for d in directories:
        if not d or not os.path.isdir(d):
            logger.warning(f"  Directory not found — skipping: {d}")
            continue
        if recursive:
            for root, _, _ in os.walk(d):
                for ext in exts:
                    paths.extend(glob.glob(os.path.join(root, ext)))
        else:
            for ext in exts:
                paths.extend(glob.glob(os.path.join(d, ext)))
    return sorted(set(paths))


def _collect_rain_only(rain_dir: str) -> list[str]:
    """Return only the rainy images from the Rain100L folder.

    Files named rain-*.png are rainy; norain-*.png are clear.

    Args:
        rain_dir: Path to the Rain folder.

    Returns:
        List of paths to rain-*.png files.
    """
    pattern = os.path.join(rain_dir, "rain-*.png")
    paths = glob.glob(pattern)
    if not paths:
        logger.warning(f"  No rain-*.png files found in {rain_dir}")
    return sorted(paths)


def _collect_norain_only(rain_dir: str) -> list[str]:
    """Return only the clear (no-rain) images from the Rain100L folder.

    Args:
        rain_dir: Path to the Rain folder.

    Returns:
        List of paths to norain-*.png files.
    """
    pattern = os.path.join(rain_dir, "norain-*.png")
    return sorted(glob.glob(pattern))


def _is_overexposed(img_path: str, threshold: float = 0.06) -> bool:
    """Return True if enough pixels are saturated to classify as glare.

    Args:
        img_path:  Path to image file.
        threshold: Fraction of pixels above 240 brightness that triggers glare.

    Returns:
        True if image is likely overexposed / glare.
    """
    img = cv2.imread(img_path)
    if img is None:
        return False
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float((grey > 240).mean()) > threshold


def _copy_resized(src: str, dst: str) -> bool:
    """Read, resize to CLASSIFIER_IMAGE_SIZE, and save one image.

    Args:
        src: Source image path.
        dst: Destination image path.

    Returns:
        True on success, False if the image could not be read.
    """
    img = cv2.imread(src)
    if img is None:
        return False
    h, w = CLASSIFIER_IMAGE_SIZE
    resized = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    cv2.imwrite(dst, resized)
    return True


def _copy_batch(paths: list[str], out_dir: str, prefix: str) -> int:
    """Resize and copy a list of images into out_dir.

    Args:
        paths:   Image paths to copy.
        out_dir: Destination directory (must already exist).
        prefix:  Filename prefix (e.g. class name).

    Returns:
        Number of images successfully copied.
    """
    ok = 0
    for i, src in enumerate(tqdm(paths, desc=prefix, leave=False)):
        dst = os.path.join(out_dir, f"{prefix}_{i:05d}.jpg")
        if _copy_resized(src, dst):
            ok += 1
    return ok


# =============================================================================
# PER-CLASS COLLECTION
# =============================================================================

def _get_fog_paths() -> list[str]:
    """Collect fog images from RTTS and ITS hazy directories."""
    paths = _collect_images(FOG_DIRS, recursive=False)
    logger.info(f"  fog: {len(paths)} images found (RTTS + ITS hazy)")
    return paths


def _get_rain_paths() -> list[str]:
    """Collect rain images — rain-*.png files from Rain100L folder."""
    paths = _collect_rain_only(RAIN_DIR)
    logger.info(f"  rain: {len(paths)} images found (Rain100L rain-*.png)")
    return paths


def _get_snow_paths() -> list[str]:
    """Collect snow images from Snow100K synthetic subfolder."""
    paths = _collect_images(SNOW_DIRS, recursive=False)
    logger.info(f"  snow: {len(paths)} images found (Snow100K synthetic)")
    return paths


def _get_lowlight_paths() -> list[str]:
    """Collect low-light images from ExDark (all 12 class subfolders)."""
    paths = _collect_images(LOWLIGHT_DIRS, recursive=True)
    logger.info(f"  lowlight: {len(paths)} images found (ExDark all classes)")
    return paths


def _get_clear_paths() -> list[str]:
    """Collect clear images from ITS clear + snow gt + COCO + norain."""
    paths = _collect_images(CLEAR_DIRS, recursive=False)
    # Add norain images from Rain folder
    norain = _collect_norain_only(RAIN_DIR)
    paths = list(set(paths + norain))
    logger.info(f"  clear: {len(paths)} images found (ITS clear + snow gt + COCO + norain)")
    return paths


def _get_glare_paths() -> list[str]:
    """Auto-detect glare images by scanning for overexposed pixels in COCO + ITS clear."""
    candidates = _collect_images(GLARE_AUTO_SCAN_DIRS, recursive=False)
    random.shuffle(candidates)
    # Scan up to 3000 candidates to find overexposed ones (fast check)
    glare = [p for p in candidates[:3000] if _is_overexposed(p)]
    logger.info(f"  glare: {len(glare)} overexposed images auto-detected")
    return glare


# =============================================================================
# MAIN
# =============================================================================

def prepare() -> None:
    """Build the full classifier dataset from all configured sources."""
    os.makedirs(CLASSIFIER_DATA_DIR, exist_ok=True)
    random.seed(42)

    collectors = {
        "fog":      _get_fog_paths,
        "rain":     _get_rain_paths,
        "snow":     _get_snow_paths,
        "lowlight": _get_lowlight_paths,
        "glare":    _get_glare_paths,
        "clear":    _get_clear_paths,
    }

    counts: dict[str, int] = {}

    for cls in HAZARD_CLASSES:
        out_dir = os.path.join(CLASSIFIER_DATA_DIR, cls)
        os.makedirs(out_dir, exist_ok=True)

        logger.info(f"\n[{cls.upper()}]")
        all_paths = collectors[cls]()

        if not all_paths:
            logger.warning(f"  No images — skipping {cls}.")
            counts[cls] = 0
            continue

        random.shuffle(all_paths)
        selected = all_paths[:MAX_PER_CLASS]
        counts[cls] = _copy_batch(selected, out_dir, cls)

    # ---- Summary ----
    logger.info("\n" + "=" * 45)
    logger.info("Classifier dataset ready:")
    total = 0
    for cls in HAZARD_CLASSES:
        n = counts.get(cls, 0)
        total += n
        status = "OK" if n >= 100 else "LOW — need at least 100 images"
        logger.info(f"  {cls:<12} {n:>5} images   {status}")
    logger.info(f"  {'TOTAL':<12} {total:>5}")
    logger.info("=" * 45)
    logger.info(f"\nSaved to: {CLASSIFIER_DATA_DIR}")
    logger.info("Next: python train_classifier.py")


if __name__ == "__main__":
    prepare()
