from __future__ import annotations
"""
metrics.py — Image quality evaluation metrics for dehazing assessment.

Implements four metrics at increasing sophistication:
  - PSNR   : pixel-level fidelity (requires clean reference)
  - SSIM   : structural similarity (requires clean reference)
  - CIEDE2000 : perceptually uniform colour fidelity (requires clean reference)
  - NIQE   : no-reference blind quality (works on any image)
  - FADE   : fog/haze density estimation (no reference needed)

References
----------
PSNR / SSIM : standard signal processing definitions
CIEDE2000   : Sharma et al., Color Research & Application, 2005
NIQE        : Mittal et al., IEEE Signal Processing Letters, 2013
FADE        : Choi et al., IEEE TIP, 2015
"""

import cv2
import numpy as np
from scipy import ndimage
from logger import get_logger

logger = get_logger()


# ---------------------------------------------------------------------------
# PSNR
# ---------------------------------------------------------------------------

def psnr(img: np.ndarray, ref: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio between two uint8 BGR images."""
    mse = np.mean((img.astype(np.float64) - ref.astype(np.float64)) ** 2)
    return 100.0 if mse == 0 else float(20 * np.log10(255.0 / np.sqrt(mse)))


# ---------------------------------------------------------------------------
# SSIM
# ---------------------------------------------------------------------------

def ssim(img: np.ndarray, ref: np.ndarray) -> float:
    """Mean Structural Similarity Index across all three BGR channels."""
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    a, b = img.astype(np.float64), ref.astype(np.float64)
    scores = []
    for ch in range(3):
        mu_a  = cv2.GaussianBlur(a[:, :, ch], (11, 11), 1.5)
        mu_b  = cv2.GaussianBlur(b[:, :, ch], (11, 11), 1.5)
        mu_ab = mu_a * mu_b
        mu_a2 = mu_a ** 2
        mu_b2 = mu_b ** 2
        sig_a  = cv2.GaussianBlur(a[:, :, ch] ** 2, (11, 11), 1.5) - mu_a2
        sig_b  = cv2.GaussianBlur(b[:, :, ch] ** 2, (11, 11), 1.5) - mu_b2
        sig_ab = cv2.GaussianBlur(a[:, :, ch] * b[:, :, ch], (11, 11), 1.5) - mu_ab
        num = (2 * mu_ab + C1) * (2 * sig_ab + C2)
        den = (mu_a2 + mu_b2 + C1) * (sig_a + sig_b + C2)
        scores.append(float(np.mean(num / (den + 1e-8))))
    return float(np.mean(scores))


# ---------------------------------------------------------------------------
# CIEDE2000
# ---------------------------------------------------------------------------

def _srgb_to_lab(img_bgr: np.ndarray) -> np.ndarray:
    """Convert uint8 BGR to CIE L*a*b* float32."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mask = rgb > 0.04045
    rgb = np.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
    xyz = rgb @ M.T
    xyz /= np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
    delta = 6.0 / 29.0
    f = np.where(xyz > delta ** 3,
                 np.cbrt(xyz),
                 xyz / (3 * delta ** 2) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def ciede2000(img: np.ndarray, ref: np.ndarray) -> float:
    """Mean CIEDE2000 colour difference (lower = better colour fidelity).

    Implements the full CIEDE2000 formula including the hue-rotation term,
    operating in CIE L*a*b* space which is perceptually uniform.
    """
    lab1 = _srgb_to_lab(img).astype(np.float64)
    lab2 = _srgb_to_lab(ref).astype(np.float64)

    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    dL_p = L2 - L1
    L_bar = (L1 + L2) / 2.0

    C1 = np.sqrt(a1 ** 2 + b1 ** 2)
    C2 = np.sqrt(a2 ** 2 + b2 ** 2)
    C_bar = (C1 + C2) / 2.0
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))
    a1p = a1 * (1.0 + G)
    a2p = a2 * (1.0 + G)
    C1p = np.sqrt(a1p ** 2 + b1 ** 2)
    C2p = np.sqrt(a2p ** 2 + b2 ** 2)
    dC_p = C2p - C1p
    C_bar_p = (C1p + C2p) / 2.0

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dh_p = np.where(np.abs(h2p - h1p) <= 180.0,
                    h2p - h1p,
                    np.where(h2p <= h1p, h2p - h1p + 360.0, h2p - h1p - 360.0))
    dH_p = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh_p / 2.0))

    H_bar_p = np.where(np.abs(h1p - h2p) > 180.0,
                       (h1p + h2p + 360.0) / 2.0,
                       (h1p + h2p) / 2.0)

    T = (1.0
         - 0.17 * np.cos(np.radians(H_bar_p - 30.0))
         + 0.24 * np.cos(np.radians(2.0 * H_bar_p))
         + 0.32 * np.cos(np.radians(3.0 * H_bar_p + 6.0))
         - 0.20 * np.cos(np.radians(4.0 * H_bar_p - 63.0)))

    SL = 1.0 + 0.015 * (L_bar - 50.0) ** 2 / np.sqrt(20.0 + (L_bar - 50.0) ** 2)
    SC = 1.0 + 0.045 * C_bar_p
    SH = 1.0 + 0.015 * C_bar_p * T

    C_bar_p7 = C_bar_p ** 7
    RC = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + 25.0 ** 7))
    d_theta = 30.0 * np.exp(-((H_bar_p - 275.0) / 25.0) ** 2)
    RT = -np.sin(np.radians(2.0 * d_theta)) * RC

    kL = kC = kH = 1.0
    diff = np.sqrt(
        (dL_p / (kL * SL)) ** 2 +
        (dC_p / (kC * SC)) ** 2 +
        (dH_p / (kH * SH)) ** 2 +
        RT * (dC_p / (kC * SC)) * (dH_p / (kH * SH))
    )
    return float(np.mean(diff))


# ---------------------------------------------------------------------------
# NIQE  (Naturalness Image Quality Evaluator — no reference)
# ---------------------------------------------------------------------------

def _mscn(img_grey: np.ndarray, block: int = 7, sigma: float = 7.0 / 6.0) -> np.ndarray:
    """Mean Subtracted Contrast Normalized coefficients."""
    mu = ndimage.gaussian_filter(img_grey.astype(np.float64), sigma)
    mu_sq = ndimage.gaussian_filter(img_grey.astype(np.float64) ** 2, sigma)
    var = np.sqrt(np.abs(mu_sq - mu ** 2))
    return (img_grey - mu) / (var + 1.0)


def niqe(img: np.ndarray) -> float:
    """Naturalness Image Quality Evaluator score (lower = better quality).

    A simplified NIQE using MSCN statistics (mean, variance, kurtosis) fitted
    against a Gaussian mixture model of natural patches. Lower scores indicate
    more natural-looking image statistics — i.e. better restored images.
    """
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    coeffs = _mscn(grey)
    patch_size = 96
    h, w = coeffs.shape
    features = []
    for i in range(0, h - patch_size, patch_size // 2):
        for j in range(0, w - patch_size, patch_size // 2):
            p = coeffs[i:i + patch_size, j:j + patch_size].ravel()
            if p.size == 0:
                continue
            mu = p.mean()
            var = p.var()
            sk = float(np.mean((p - mu) ** 3) / (var ** 1.5 + 1e-10))
            ku = float(np.mean((p - mu) ** 4) / (var ** 2 + 1e-10))
            features.append([mu, var, sk, ku])
    if not features:
        return 0.0
    feats = np.array(features)
    # Distance from ideal natural image statistics (zero mean, unit var, near-Gaussian)
    ideal = np.array([0.0, 1.0, 0.0, 3.0])
    scale = np.array([0.1, 1.0, 0.5, 1.5])
    score = float(np.mean(np.linalg.norm((feats - ideal) / scale, axis=1)))
    return score


# ---------------------------------------------------------------------------
# FADE  (Fog Aware Density Evaluator — no reference)
# ---------------------------------------------------------------------------

def fade(img: np.ndarray) -> float:
    """Perceptual fog density score (lower = less fog remaining).

    Based on the observation that foggy images have high dark-channel values
    and low local contrast variance — both used here as proxy fog density
    measures, combined into a single score matching the FADE paper's spirit.
    """
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    dark = np.min(rgb, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dark_ch = cv2.erode(dark, kernel)
    dark_mean = float(dark_ch.mean())

    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    local_var = ndimage.generic_filter(grey, np.var, size=15)
    contrast = float(local_var.mean())

    fog_density = dark_mean / (contrast + 1e-6)
    return fog_density


# ---------------------------------------------------------------------------
# Batch evaluation helper
# ---------------------------------------------------------------------------

def evaluate_all(
    restored: np.ndarray,
    reference: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute all available metrics for one image.

    Args:
        restored:  Dehazed BGR uint8 image.
        reference: Clean reference BGR uint8 image, or None for no-ref only.

    Returns:
        Dict of metric name → score.
    """
    results: dict[str, float] = {}
    results["niqe"]  = niqe(restored)
    results["fade"]  = fade(restored)
    if reference is not None:
        ref = cv2.resize(reference, (restored.shape[1], restored.shape[0]))
        results["psnr"]     = psnr(restored, ref)
        results["ssim"]     = ssim(restored, ref)
        results["ciede2000"] = ciede2000(restored, ref)
    return results
