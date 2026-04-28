from __future__ import annotations
"""
train_classifier.py — Training script for the 6-class hazard CNN.

Run this script directly:
    python train_classifier.py

Expects the classifier dataset at data/classifier/{class_name}/*.jpg|png.
Class names must match HAZARD_CLASSES in config.py exactly:
    clear / fog / rain / snow / lowlight / glare

Saves the best checkpoint to models/classifier_weights.pth and plots the
training accuracy/loss curve to training_graphs/classifier_loss.png.
"""

import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from config import (
    CLASSIFIER_DATA_DIR,
    CLASSIFIER_WEIGHTS,
    CLASSIFIER_IMAGE_SIZE,
    CLASSIFIER_EPOCHS,
    CLASSIFIER_BATCH_SIZE,
    CLASSIFIER_LR,
    CLASSIFIER_SAVE_EVERY,
    HAZARD_CLASSES,
    TRAINING_GRAPHS_DIR,
)
from classifier_model import HazardCNN
from logger import get_logger, log_section

logger = get_logger()

# =============================================================================
# TRANSFORMS
# =============================================================================

_train_transform = transforms.Compose([
    transforms.Resize(CLASSIFIER_IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

_val_transform = transforms.Compose([
    transforms.Resize(CLASSIFIER_IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# =============================================================================
# DATASET
# =============================================================================

class HazardDataset(Dataset):
    """Dataset that loads images from data/classifier/{class_name}/ folders.

    Scans each class subdirectory and stores (image_path, label_index) pairs.
    Applies a torchvision transform pipeline on __getitem__.
    """

    def __init__(self, root_dir: str, transform=None):
        """Scan the root directory and build the sample list.

        Args:
            root_dir:  Root of classifier data (CLASSIFIER_DATA_DIR).
            transform: torchvision transform pipeline to apply per sample.
        """
        self.transform = transform
        self.class_to_idx = {c: i for i, c in enumerate(HAZARD_CLASSES)}
        self.samples: list[tuple[str, int]] = []

        for cls in HAZARD_CLASSES:
            cls_dir = os.path.join(root_dir, cls)
            if not os.path.isdir(cls_dir):
                logger.warning(f"Class folder missing: {cls_dir} — skipping.")
                continue
            exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
            paths = []
            for ext in exts:
                paths.extend(glob.glob(os.path.join(cls_dir, ext)))
            for p in paths:
                self.samples.append((p, self.class_to_idx[cls]))
            logger.info(f"  {cls}: {len(paths)} images")

        if not self.samples:
            raise RuntimeError(
                f"No images found under {root_dir}. "
                "Run prepare_classifier_data.py first."
            )

    def __len__(self) -> int:
        """Return total number of labelled samples."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """Load and transform one sample.

        Args:
            idx: Dataset index.

        Returns:
            Tuple of (image_tensor, label_index).
        """
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


# =============================================================================
# TRAINING LOOP
# =============================================================================

def train() -> None:
    """Full hazard classifier training run.

    Splits the dataset 80/20 train/val, trains for CLASSIFIER_EPOCHS,
    saves the best checkpoint, and plots loss + accuracy curves.
    """
    os.makedirs(os.path.dirname(CLASSIFIER_WEIGHTS), exist_ok=True)
    os.makedirs(TRAINING_GRAPHS_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on: {device}")

    # --- Dataset ---
    full_ds = HazardDataset(CLASSIFIER_DATA_DIR, transform=None)
    n_total = len(full_ds)
    n_val   = max(int(n_total * 0.20), len(HAZARD_CLASSES))
    n_train = n_total - n_val
    train_ds_raw, val_ds_raw = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    # Wrap with separate transforms
    class _TransformWrapper(Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform
        def __len__(self):
            return len(self.subset)
        def __getitem__(self, idx):
            path, label = self.subset.dataset.samples[self.subset.indices[idx]]
            img = Image.open(path).convert("RGB")
            return self.transform(img), label

    train_ds = _TransformWrapper(train_ds_raw, _train_transform)
    val_ds   = _TransformWrapper(val_ds_raw,   _val_transform)

    # num_workers=0 required on Windows — shared memory multiprocessing is blocked
    train_loader = DataLoader(train_ds, batch_size=CLASSIFIER_BATCH_SIZE,
                              shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=CLASSIFIER_BATCH_SIZE,
                              shuffle=False, num_workers=0, pin_memory=False)

    logger.info(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    # --- Model ---
    model     = HazardCNN(num_classes=len(HAZARD_CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=CLASSIFIER_LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CLASSIFIER_EPOCHS, eta_min=1e-5
    )

    best_val_acc = 0.0
    train_losses, val_losses, val_accs = [], [], []

    log_section(logger, "Hazard Classifier Training Started")

    for epoch in range(1, CLASSIFIER_EPOCHS + 1):
        # ---- Train ----
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{CLASSIFIER_EPOCHS} [train]",
                    leave=False)
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss   = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / len(train_loader)
        train_losses.append(train_loss)

        # ---- Validate ----
        model.eval()
        val_loss    = 0.0
        correct     = 0
        total       = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                logits    = model(imgs)
                val_loss += criterion(logits, labels).item()
                preds     = logits.argmax(dim=1)
                correct  += (preds == labels).sum().item()
                total    += labels.size(0)

        val_loss /= max(len(val_loader), 1)
        val_acc   = correct / total if total > 0 else 0.0
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        scheduler.step()

        logger.info(
            f"Epoch {epoch:03d}/{CLASSIFIER_EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val_loss:.4f} | Val acc: {val_acc:.3f}"
        )

        # ---- Save best ----
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), CLASSIFIER_WEIGHTS)
            logger.info(f"  ✓ Best model saved (val_acc={val_acc:.3f})")

        if epoch % CLASSIFIER_SAVE_EVERY == 0:
            ckpt = CLASSIFIER_WEIGHTS.replace(".pth", f"_ep{epoch}.pth")
            torch.save(model.state_dict(), ckpt)

    _plot_curves(train_losses, val_losses, val_accs)
    log_section(logger, f"Training complete — best val acc: {best_val_acc:.3f}")


def _plot_curves(
    train_losses: list[float],
    val_losses: list[float],
    val_accs: list[float],
) -> None:
    """Save loss and accuracy curves to training_graphs/.

    Args:
        train_losses: Per-epoch training cross-entropy loss.
        val_losses:   Per-epoch validation cross-entropy loss.
        val_accs:     Per-epoch validation accuracy.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(train_losses, label="Train Loss", color="steelblue")
    ax1.plot(val_losses,   label="Val Loss",   color="coral")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("Hazard Classifier Loss")
    ax1.legend()

    ax2.plot(val_accs, color="seagreen")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Validation Accuracy")
    ax2.set_ylim(0, 1)

    plt.tight_layout()
    out_path = os.path.join(TRAINING_GRAPHS_DIR, "classifier_loss.png")
    plt.savefig(out_path, dpi=120)
    plt.close()
    logger.info(f"Curves saved → {out_path}")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    train()
