from __future__ import annotations
"""
ffa_net.py — Feature Fusion Attention Network for single image dehazing.

Reference: Qin et al., "FFA-Net: Feature Fusion Attention Network for Single
Image Dehazing", AAAI 2020. https://arxiv.org/abs/1911.07559

Architecture: multiple Feature Attention Groups, each containing stacked
Feature Attention Blocks (channel attention + pixel attention). All group
outputs are fused via 1x1 convolution and added to the input residually.
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from config import (
    TRAIN_HAZY_DIR, TRAIN_CLEAN_DIR,
    FFA_WEIGHTS, FFA_EPOCHS, FFA_BATCH_SIZE,
    FFA_LR, FFA_NUM_GROUPS, FFA_NUM_BLOCKS,
    FFA_CHANNELS, FFA_IMAGE_SIZE, FFA_SAVE_EVERY,
    AODNET_IMAGE_SIZE, TRAINING_GRAPHS_DIR,
)
from logger import get_logger

logger = get_logger()


# ---------------------------------------------------------------------------
# Attention modules
# ---------------------------------------------------------------------------

class _ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        mid = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c = x.shape[:2]
        w = self.fc(self.pool(x).view(b, c)).view(b, c, 1, 1)
        return x * w


class _PixelAttention(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.proj(x)


# ---------------------------------------------------------------------------
# Core blocks
# ---------------------------------------------------------------------------

class _FeatureAttentionBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.ca = _ChannelAttention(channels)
        self.pa = _PixelAttention(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.pa(self.ca(self.body(x)))
        return res + x


class _FeatureAttentionGroup(nn.Module):
    def __init__(self, channels: int, num_blocks: int):
        super().__init__()
        self.blocks = nn.Sequential(
            *[_FeatureAttentionBlock(channels) for _ in range(num_blocks)]
        )
        self.tail = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.tail(self.blocks(x)) + x


# ---------------------------------------------------------------------------
# FFA-Net
# ---------------------------------------------------------------------------

class FFANet(nn.Module):
    """FFA-Net: feature-fusion attention dehazing network.

    Input:  (B, 3, H, W) normalised hazy image in [0, 1].
    Output: (B, 3, H, W) dehazed image in [0, 1].
    """

    def __init__(
        self,
        num_groups: int = 3,
        num_blocks: int = 4,
        channels: int = 64,
    ):
        super().__init__()
        self.head = nn.Conv2d(3, channels, 3, padding=1)
        self.groups = nn.ModuleList(
            [_FeatureAttentionGroup(channels, num_blocks) for _ in range(num_groups)]
        )
        fusion_in = (num_groups + 1) * channels
        self.fusion = nn.Sequential(
            nn.Conv2d(fusion_in, channels, 1),
            nn.Conv2d(channels, 3, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        group_outs = [feat]
        for g in self.groups:
            feat = g(feat)
            group_outs.append(feat)
        out = self.fusion(torch.cat(group_outs, dim=1))
        return torch.clamp(x + out, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Weight loading
# ---------------------------------------------------------------------------

def load_ffa(device: torch.device) -> FFANet:
    """Load FFA-Net weights from config.FFA_WEIGHTS.

    Raises FileNotFoundError if weights are missing.
    """
    if not os.path.exists(FFA_WEIGHTS):
        raise FileNotFoundError(
            f"FFA-Net weights not found: {FFA_WEIGHTS}\n"
            "Run: python ffa_net.py"
        )
    model = FFANet(FFA_NUM_GROUPS, FFA_NUM_BLOCKS, FFA_CHANNELS).to(device)
    model.load_state_dict(torch.load(FFA_WEIGHTS, map_location=device))
    model.eval()
    logger.info(f"FFA-Net loaded from {FFA_WEIGHTS}")
    return model


# ---------------------------------------------------------------------------
# Single-frame inference
# ---------------------------------------------------------------------------

def dehaze_frame_ffa(model: FFANet, frame: np.ndarray, device: torch.device) -> np.ndarray:
    """Dehaze a BGR uint8 frame with FFA-Net."""
    oh, ow = frame.shape[:2]
    h, w = FFA_IMAGE_SIZE

    resized = cv2.resize(frame, (w, h))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb.transpose(2, 0, 1)).float().div(255.0).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(t)

    out_np = (out.squeeze(0).cpu().numpy().transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)
    return cv2.resize(cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR), (ow, oh))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train() -> None:
    """Train FFA-Net on the RESIDE ITS dataset."""
    import glob, random as _random
    from training import _pair_images, HazeDataset

    os.makedirs(os.path.dirname(FFA_WEIGHTS), exist_ok=True)
    os.makedirs(TRAINING_GRAPHS_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"FFA-Net training on {device}")

    all_pairs = _pair_images(TRAIN_HAZY_DIR, TRAIN_CLEAN_DIR)
    if not all_pairs:
        raise RuntimeError(f"No pairs found in {TRAIN_HAZY_DIR}")

    _random.seed(42)
    _random.shuffle(all_pairs)
    n_val = max(int(len(all_pairs) * 0.10), 1)
    val_pairs   = all_pairs[:n_val]
    train_pairs = all_pairs[n_val:]

    # Temporarily patch image size for FFA
    import config as _cfg
    _orig = _cfg.AODNET_IMAGE_SIZE
    _cfg.AODNET_IMAGE_SIZE = FFA_IMAGE_SIZE

    train_ds = HazeDataset(train_pairs, augment=True)
    val_ds   = HazeDataset(val_pairs,  augment=False)

    _cfg.AODNET_IMAGE_SIZE = _orig

    train_loader = DataLoader(train_ds, batch_size=FFA_BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=FFA_BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)

    model     = FFANet(FFA_NUM_GROUPS, FFA_NUM_BLOCKS, FFA_CHANNELS).to(device)
    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=FFA_LR, betas=(0.9, 0.999))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=FFA_EPOCHS, eta_min=1e-6)

    best_val, train_losses, val_losses = float("inf"), [], []

    for epoch in range(1, FFA_EPOCHS + 1):
        model.train()
        running = 0.0
        for hazy, clean in tqdm(train_loader, desc=f"FFA Epoch {epoch}/{FFA_EPOCHS}", leave=False):
            hazy, clean = hazy.to(device), clean.to(device)
            optimizer.zero_grad()
            loss = criterion(model(hazy), clean)
            loss.backward()
            optimizer.step()
            running += loss.item()
        train_loss = running / len(train_loader)
        train_losses.append(train_loss)

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for hazy, clean in val_loader:
                vl += criterion(model(hazy.to(device)), clean.to(device)).item()
        val_loss = vl / max(len(val_loader), 1)
        val_losses.append(val_loss)
        scheduler.step()

        logger.info(f"FFA Epoch {epoch:03d}/{FFA_EPOCHS} | train={train_loss:.5f} | val={val_loss:.5f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), FFA_WEIGHTS)
            logger.info(f"  saved (val={val_loss:.5f})")

        if epoch % FFA_SAVE_EVERY == 0:
            torch.save(model.state_dict(), FFA_WEIGHTS.replace(".pth", f"_ep{epoch}.pth"))

    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Train L1")
    plt.plot(val_losses,   label="Val L1")
    plt.xlabel("Epoch"); plt.ylabel("L1 Loss")
    plt.title("FFA-Net Training"); plt.legend(); plt.tight_layout()
    out = os.path.join(TRAINING_GRAPHS_DIR, "ffa_loss.png")
    plt.savefig(out, dpi=120); plt.close()
    logger.info(f"FFA-Net curve → {out}")


if __name__ == "__main__":
    train()
