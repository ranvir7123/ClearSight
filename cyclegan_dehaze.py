from __future__ import annotations
"""
cyclegan_dehaze.py — Cycle-consistent GAN for unpaired image dehazing.

Reference: Engin et al., "Cycle-Dehaze: Enhanced CycleGAN for Single Image
Dehazing", CVPR Workshops 2018. https://arxiv.org/abs/1805.05308

Key idea: learns hazy ↔ clear mapping without paired training data, using
cycle-consistency + perceptual loss to constrain the mapping. Useful when
paired clean/hazy images are not available for a target domain.

Training data: hazy images (RTTS) + clean images (ITS clear) — unpaired.
"""

import os
import glob
import random
import itertools
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from config import (
    TRAIN_HAZY_DIR, TRAIN_CLEAN_DIR,
    CYCLEGAN_G_WEIGHTS, CYCLEGAN_EPOCHS,
    CYCLEGAN_BATCH_SIZE, CYCLEGAN_LR,
    CYCLEGAN_IMAGE_SIZE, CYCLEGAN_SAVE_EVERY,
    TRAINING_GRAPHS_DIR,
)
from logger import get_logger

logger = get_logger()


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def _conv_block(in_ch: int, out_ch: int, stride: int = 1, norm: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(in_ch, out_ch, 4, stride=stride, padding=1, bias=not norm)
    ]
    if norm:
        layers.append(nn.InstanceNorm2d(out_ch))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


class _ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3, bias=False),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3, bias=False),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


# ---------------------------------------------------------------------------
# Generator (ResNet-style encoder-decoder)
# ---------------------------------------------------------------------------

class Generator(nn.Module):
    """ResNet generator with reflection padding and instance normalisation."""

    def __init__(self, in_ch: int = 3, out_ch: int = 3, n_res: int = 6, base: int = 64):
        super().__init__()
        enc = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_ch, base, 7, bias=False),
            nn.InstanceNorm2d(base),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, base * 2, 3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(base * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base * 2, base * 4, 3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(base * 4),
            nn.ReLU(inplace=True),
        ]
        res = [_ResBlock(base * 4) for _ in range(n_res)]
        dec = [
            nn.ConvTranspose2d(base * 4, base * 2, 3, stride=2, padding=1, output_padding=1, bias=False),
            nn.InstanceNorm2d(base * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base * 2, base, 3, stride=2, padding=1, output_padding=1, bias=False),
            nn.InstanceNorm2d(base),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(3),
            nn.Conv2d(base, out_ch, 7),
            nn.Tanh(),
        ]
        self.model = nn.Sequential(*enc, *res, *dec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ---------------------------------------------------------------------------
# PatchGAN Discriminator
# ---------------------------------------------------------------------------

class Discriminator(nn.Module):
    """70×70 PatchGAN discriminator."""

    def __init__(self, in_ch: int = 3, base: int = 64):
        super().__init__()
        self.model = nn.Sequential(
            _conv_block(in_ch,     base,     stride=2, norm=False),
            _conv_block(base,      base * 2, stride=2),
            _conv_block(base * 2,  base * 4, stride=2),
            _conv_block(base * 4,  base * 8, stride=1),
            nn.Conv2d(base * 8, 1, 4, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ---------------------------------------------------------------------------
# Dataset (unpaired)
# ---------------------------------------------------------------------------

class UnpairedDataset(Dataset):
    """Loads hazy and clean images independently — no pairing needed."""

    def __init__(self, hazy_dir: str, clean_dir: str, size: tuple[int, int]):
        exts = ("*.png", "*.jpg", "*.jpeg")
        self.hazy  = []
        self.clean = []
        for ext in exts:
            self.hazy.extend(glob.glob(os.path.join(hazy_dir,  ext)))
            self.clean.extend(glob.glob(os.path.join(clean_dir, ext)))
        if not self.hazy or not self.clean:
            raise RuntimeError(f"No images found in {hazy_dir} or {clean_dir}")
        self.size = size  # (H, W)

    def __len__(self) -> int:
        return max(len(self.hazy), len(self.clean))

    def _load(self, path: str) -> torch.Tensor:
        img = cv2.imread(path)
        img = cv2.resize(img, (self.size[1], self.size[0]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
        return torch.from_numpy(img.transpose(2, 0, 1))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        h = self._load(self.hazy[idx % len(self.hazy)])
        c = self._load(self.clean[random.randint(0, len(self.clean) - 1)])
        return h, c


# ---------------------------------------------------------------------------
# Weight loading and inference
# ---------------------------------------------------------------------------

def load_cyclegan_generator(device: torch.device) -> Generator:
    """Load the hazy-to-clear generator from config.CYCLEGAN_G_WEIGHTS."""
    if not os.path.exists(CYCLEGAN_G_WEIGHTS):
        raise FileNotFoundError(
            f"CycleGAN generator not found: {CYCLEGAN_G_WEIGHTS}\n"
            "Run: python cyclegan_dehaze.py"
        )
    G = Generator().to(device)
    G.load_state_dict(torch.load(CYCLEGAN_G_WEIGHTS, map_location=device))
    G.eval()
    logger.info(f"CycleGAN generator loaded from {CYCLEGAN_G_WEIGHTS}")
    return G


def dehaze_frame_cyclegan(G: Generator, frame: np.ndarray, device: torch.device) -> np.ndarray:
    """Dehaze a BGR uint8 frame using the CycleGAN generator."""
    oh, ow = frame.shape[:2]
    h, w = CYCLEGAN_IMAGE_SIZE
    resized = cv2.resize(frame, (w, h))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    t = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        out = G(t)
    out_np = ((out.squeeze(0).cpu().numpy().transpose(1, 2, 0) + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    return cv2.resize(cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR), (ow, oh))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train() -> None:
    """Train Cycle-Dehaze GAN."""
    os.makedirs(os.path.dirname(CYCLEGAN_G_WEIGHTS), exist_ok=True)
    os.makedirs(TRAINING_GRAPHS_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"CycleGAN training on {device}")

    ds = UnpairedDataset(TRAIN_HAZY_DIR, TRAIN_CLEAN_DIR, CYCLEGAN_IMAGE_SIZE)
    loader = DataLoader(ds, batch_size=CYCLEGAN_BATCH_SIZE, shuffle=True,
                        num_workers=0, pin_memory=False)

    G_h2c = Generator().to(device)
    G_c2h = Generator().to(device)
    D_h   = Discriminator().to(device)
    D_c   = Discriminator().to(device)

    adv   = nn.MSELoss()
    cycle = nn.L1Loss()
    idt   = nn.L1Loss()
    lam_cycle, lam_idt = 10.0, 5.0

    opt_G = optim.Adam(itertools.chain(G_h2c.parameters(), G_c2h.parameters()),
                       lr=CYCLEGAN_LR, betas=(0.5, 0.999))
    opt_D = optim.Adam(itertools.chain(D_h.parameters(), D_c.parameters()),
                       lr=CYCLEGAN_LR, betas=(0.5, 0.999))

    g_losses, d_losses = [], []

    for epoch in range(1, CYCLEGAN_EPOCHS + 1):
        g_ep, d_ep = 0.0, 0.0
        pbar = tqdm(loader, desc=f"CycleGAN Epoch {epoch}/{CYCLEGAN_EPOCHS}", leave=False)
        for hazy, clean in pbar:
            hazy, clean = hazy.to(device), clean.to(device)
            ones  = torch.ones
            zeros = torch.zeros

            # --- Generator step ---
            opt_G.zero_grad()
            fake_c  = G_h2c(hazy)
            fake_h  = G_c2h(clean)
            rec_h   = G_c2h(fake_c)
            rec_c   = G_h2c(fake_h)
            idt_h   = G_c2h(hazy)
            idt_c   = G_h2c(clean)

            out_fake_c = D_c(fake_c)
            out_fake_h = D_h(fake_h)
            real_label_c = ones(out_fake_c.shape, device=device)
            real_label_h = ones(out_fake_h.shape, device=device)

            loss_G = (adv(out_fake_c, real_label_c)
                      + adv(out_fake_h, real_label_h)
                      + lam_cycle * (cycle(rec_h, hazy) + cycle(rec_c, clean))
                      + lam_idt   * (idt(idt_h, hazy)   + idt(idt_c, clean)))
            loss_G.backward()
            opt_G.step()

            # --- Discriminator step ---
            opt_D.zero_grad()
            r_c = D_c(clean)
            f_c = D_c(fake_c.detach())
            r_h = D_h(hazy)
            f_h = D_h(fake_h.detach())

            loss_D = 0.5 * (adv(r_c, ones(r_c.shape, device=device))
                            + adv(f_c, zeros(f_c.shape, device=device))
                            + adv(r_h, ones(r_h.shape, device=device))
                            + adv(f_h, zeros(f_h.shape, device=device)))
            loss_D.backward()
            opt_D.step()

            g_ep += loss_G.item()
            d_ep += loss_D.item()
            pbar.set_postfix(G=f"{loss_G.item():.3f}", D=f"{loss_D.item():.3f}")

        g_ep /= len(loader)
        d_ep /= len(loader)
        g_losses.append(g_ep)
        d_losses.append(d_ep)
        logger.info(f"CycleGAN Epoch {epoch:03d}/{CYCLEGAN_EPOCHS} | G={g_ep:.4f} D={d_ep:.4f}")

        if epoch % CYCLEGAN_SAVE_EVERY == 0:
            torch.save(G_h2c.state_dict(), CYCLEGAN_G_WEIGHTS)
            logger.info(f"  saved G_h2c epoch {epoch}")

    torch.save(G_h2c.state_dict(), CYCLEGAN_G_WEIGHTS)

    plt.figure(figsize=(8, 4))
    plt.plot(g_losses, label="Generator")
    plt.plot(d_losses, label="Discriminator")
    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.title("Cycle-Dehaze Training"); plt.legend(); plt.tight_layout()
    out = os.path.join(TRAINING_GRAPHS_DIR, "cyclegan_loss.png")
    plt.savefig(out, dpi=120); plt.close()
    logger.info(f"CycleGAN curve → {out}")


if __name__ == "__main__":
    train()
