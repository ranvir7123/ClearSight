from __future__ import annotations
"""
training.py — AOD-Net training on the RESIDE ITS dataset.

Run this script directly:
    python training.py

Trains AOD-Net on hazy/clean image pairs, saves the best checkpoint to
models/aodnet_weights.pth, and plots the training loss curve to
training_graphs/aodnet_loss.png.
"""

import os
import glob
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from config import (
    TRAIN_HAZY_DIR, TRAIN_CLEAN_DIR,
    TEST_HAZY_DIR, TEST_CLEAN_DIR,
    AODNET_WEIGHTS, AODNET_EPOCHS,
    AODNET_BATCH_SIZE, AODNET_LR,
    AODNET_IMAGE_SIZE, AODNET_SAVE_EVERY,
    TRAINING_GRAPHS_DIR, LOGS_DIR,
)
from preprocessing import AODNet
from logger import get_logger, log_section

logger = get_logger()

# =============================================================================
# DATASET
# =============================================================================

def _pair_images(hazy_dir: str, clean_dir: str) -> list[tuple[str, str]]:
    """Match hazy images to their clean counterparts.

    Supports two RESIDE naming conventions:
        - Same filename in both folders (e.g. "0001.png" / "0001.png")
        - RESIDE ITS format: "1_0.8_0.2.png" → "1.png"

    Args:
        hazy_dir:  Directory containing hazy images.
        clean_dir: Directory containing clean reference images.

    Returns:
        List of (hazy_path, clean_path) tuples.
    """
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
    hazy_files = []
    for ext in exts:
        hazy_files.extend(glob.glob(os.path.join(hazy_dir, ext)))
    hazy_files.sort()

    pairs = []
    missing = 0
    for hazy_path in hazy_files:
        stem = os.path.splitext(os.path.basename(hazy_path))[0]

        # Try exact match first
        found = False
        for ext in [".png", ".jpg", ".jpeg", ".bmp"]:
            candidate = os.path.join(clean_dir, stem + ext)
            if os.path.exists(candidate):
                pairs.append((hazy_path, candidate))
                found = True
                break

        if not found:
            # RESIDE ITS: "1_0.8_0.2" → id is "1"
            img_id = stem.split("_")[0]
            for ext in [".png", ".jpg", ".jpeg", ".bmp"]:
                candidate = os.path.join(clean_dir, img_id + ext)
                if os.path.exists(candidate):
                    pairs.append((hazy_path, candidate))
                    found = True
                    break

        if not found:
            missing += 1

    if missing:
        logger.warning(f"{missing} hazy images had no matching clean image — skipped.")
    logger.info(f"Paired {len(pairs)} hazy/clean image pairs from {hazy_dir}")
    return pairs


class HazeDataset(Dataset):
    """PyTorch Dataset for hazy / clean image pairs.

    Loads both images, applies the same spatial transform (resize + random
    horizontal flip), and normalises to [0, 1] float tensors.
    """

    def __init__(self, pairs: list[tuple[str, str]], augment: bool = False):
        """Initialise the dataset with pre-paired file paths.

        Args:
            pairs:   List of (hazy_path, clean_path) tuples.
            augment: If True, apply random horizontal flip for data augmentation.
        """
        self.pairs = pairs
        self.augment = augment
        self.h, self.w = AODNET_IMAGE_SIZE   # (H, W) from config

    def __len__(self) -> int:
        """Return number of image pairs."""
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Load and return the hazy and clean tensors for one pair.

        Args:
            idx: Dataset index.

        Returns:
            Tuple of (hazy_tensor, clean_tensor), each shape (3, H, W) in [0, 1].
        """
        hazy_path, clean_path = self.pairs[idx]

        hazy_bgr  = cv2.imread(hazy_path)
        clean_bgr = cv2.imread(clean_path)

        if hazy_bgr is None:
            raise FileNotFoundError(f"Cannot read hazy image: {hazy_path}")
        if clean_bgr is None:
            raise FileNotFoundError(f"Cannot read clean image: {clean_path}")

        # Resize both to training resolution
        hazy_bgr  = cv2.resize(hazy_bgr,  (self.w, self.h))
        clean_bgr = cv2.resize(clean_bgr, (self.w, self.h))

        # BGR → RGB
        hazy_rgb  = cv2.cvtColor(hazy_bgr,  cv2.COLOR_BGR2RGB)
        clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)

        # HWC → CHW, [0,255] → [0,1]
        hazy_t  = torch.from_numpy(hazy_rgb.transpose(2, 0, 1)).float().div(255.0)
        clean_t = torch.from_numpy(clean_rgb.transpose(2, 0, 1)).float().div(255.0)

        # Random horizontal flip (applied identically to both)
        if self.augment and torch.rand(1).item() > 0.5:
            hazy_t  = torch.flip(hazy_t,  dims=[2])
            clean_t = torch.flip(clean_t, dims=[2])

        return hazy_t, clean_t


# =============================================================================
# TRAINING LOOP
# =============================================================================

def train() -> None:
    """Full AOD-Net training run.

    Trains for AODNET_EPOCHS, validates every epoch, saves the best checkpoint
    (lowest validation MSE), and plots the loss curves on completion.
    """
    os.makedirs(os.path.dirname(AODNET_WEIGHTS), exist_ok=True)
    os.makedirs(TRAINING_GRAPHS_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on: {device}")

    # --- Data ---
    all_pairs = _pair_images(TRAIN_HAZY_DIR, TRAIN_CLEAN_DIR)

    if not all_pairs:
        raise RuntimeError(
            f"No training pairs found. Check TRAIN_HAZY_DIR={TRAIN_HAZY_DIR} "
            f"and TRAIN_CLEAN_DIR={TRAIN_CLEAN_DIR}"
        )

    # 90/10 train/val split from ITS — RTTS has no clean refs so we split ITS instead
    import random as _random
    _random.seed(42)
    _random.shuffle(all_pairs)
    n_val       = max(int(len(all_pairs) * 0.10), 1)
    val_pairs   = all_pairs[:n_val]
    train_pairs = all_pairs[n_val:]

    train_ds = HazeDataset(train_pairs, augment=True)
    val_ds   = HazeDataset(val_pairs,  augment=False)

    # num_workers=0 required on Windows — shared memory multiprocessing is blocked
    train_loader = DataLoader(train_ds, batch_size=AODNET_BATCH_SIZE,
                              shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=AODNET_BATCH_SIZE,
                              shuffle=False, num_workers=0, pin_memory=False)

    logger.info(f"Train: {len(train_ds)} pairs | Val: {len(val_ds)} pairs")

    # --- Model, loss, optimiser ---
    model     = AODNet().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=AODNET_LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

    best_val_loss = float("inf")
    train_losses, val_losses = [], []

    log_section(logger, "AOD-Net Training Started")

    for epoch in range(1, AODNET_EPOCHS + 1):
        # ---- Train ----
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{AODNET_EPOCHS} [train]",
                    leave=False)
        for hazy, clean in pbar:
            hazy, clean = hazy.to(device), clean.to(device)
            optimizer.zero_grad()
            output = model(hazy)
            loss   = criterion(output, clean)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / len(train_loader)
        train_losses.append(train_loss)

        # ---- Validate ----
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for hazy, clean in val_loader:
                hazy, clean = hazy.to(device), clean.to(device)
                output    = model(hazy)
                val_loss += criterion(output, clean).item()
        val_loss /= max(len(val_loader), 1)
        val_losses.append(val_loss)

        scheduler.step()

        logger.info(
            f"Epoch {epoch:03d}/{AODNET_EPOCHS} | "
            f"Train: {train_loss:.5f} | Val: {val_loss:.5f} | "
            f"LR: {scheduler.get_last_lr()[0]:.6f}"
        )

        # ---- Save best ----
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), AODNET_WEIGHTS)
            logger.info(f"  ✓ Best model saved (val_loss={val_loss:.5f})")

        # ---- Periodic checkpoint ----
        if epoch % AODNET_SAVE_EVERY == 0:
            ckpt = AODNET_WEIGHTS.replace(".pth", f"_ep{epoch}.pth")
            torch.save(model.state_dict(), ckpt)

    # ---- Plot ----
    _plot_loss(train_losses, val_losses)
    log_section(logger, f"Training complete — best val loss: {best_val_loss:.5f}")


def _plot_loss(train_losses: list[float], val_losses: list[float]) -> None:
    """Save the training and validation loss curve to training_graphs/.

    Args:
        train_losses: Per-epoch training MSE loss values.
        val_losses:   Per-epoch validation MSE loss values.
    """
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Train MSE", color="steelblue")
    plt.plot(val_losses,   label="Val MSE",   color="coral")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("AOD-Net Training Loss")
    plt.legend()
    plt.tight_layout()
    out_path = os.path.join(TRAINING_GRAPHS_DIR, "aodnet_loss.png")
    plt.savefig(out_path, dpi=120)
    plt.close()
    logger.info(f"Loss curve saved → {out_path}")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    train()
