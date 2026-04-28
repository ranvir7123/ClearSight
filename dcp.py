from __future__ import annotations
"""
dcp.py — Dark Channel Prior dehazing (classical baseline).

Reference: He et al., "Single Image Haze Removal Using Dark Channel Prior",
           IEEE CVPR 2009 / TPAMI 2011.

Used as a classical comparison baseline to benchmark against AOD-Net.
No training required — pure NumPy/OpenCV implementation.
"""

import cv2
import numpy as np
from config import DCP_PATCH_SIZE, DCP_OMEGA, DCP_T_MIN
from logger import get_logger

logger = get_logger()

# =============================================================================
# CORE DCP FUNCTIONS
# =============================================================================

def _dark_channel(image: np.ndarray, patch_size: int) -> np.ndarray:
    """Compute the dark channel of an RGB image.

    The dark channel J_dark(x) = min over patch and channels of J(y, c).
    Hazy pixels have high dark-channel values; haze-free patches are near zero.

    Args:
        image:      Float RGB image normalised to [0, 1], shape (H, W, 3).
        patch_size: Side length of the local minimum filter patch.

    Returns:
        Dark channel map, shape (H, W), dtype float32.
    """
    # Per-pixel minimum across the three colour channels
    min_channel = np.min(image, axis=2)

    # Local minimum over a patch_size × patch_size neighbourhood
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (patch_size, patch_size)
    )
    dark = cv2.erode(min_channel, kernel)
    return dark


def _estimate_atmospheric_light(image: np.ndarray, dark: np.ndarray) -> np.ndarray:
    """Estimate the global atmospheric light A from the hazy image.

    Selects the top 0.1% brightest pixels in the dark channel (these are most
    likely haze pixels), then picks the brightest of those in the original image
    as the atmospheric light estimate.

    Args:
        image: Float RGB image normalised to [0, 1], shape (H, W, 3).
        dark:  Dark channel map, shape (H, W).

    Returns:
        Atmospheric light vector, shape (3,), values in [0, 1].
    """
    h, w = dark.shape
    num_pixels = h * w
    num_candidates = max(int(num_pixels * 0.001), 1)   # top 0.1%

    # Flatten and sort dark channel descending; take top indices
    flat_dark = dark.ravel()
    indices = np.argpartition(flat_dark, -num_candidates)[-num_candidates:]

    # Among candidate pixels pick the one with maximum intensity in original
    flat_image = image.reshape(num_pixels, 3)
    candidates = flat_image[indices]
    brightest = candidates[np.argmax(np.sum(candidates, axis=1))]
    return brightest


def _estimate_transmission(
    image: np.ndarray,
    atm_light: np.ndarray,
    patch_size: int,
    omega: float,
) -> np.ndarray:
    """Estimate the raw (un-refined) transmission map.

    t(x) = 1 - ω · dark_channel(I(x) / A)

    omega < 1 retains a small amount of haze to preserve natural depth cues.

    Args:
        image:      Float RGB image normalised to [0, 1], shape (H, W, 3).
        atm_light:  Atmospheric light vector, shape (3,).
        patch_size: Patch size for dark channel computation.
        omega:      Dehazing strength in (0, 1].

    Returns:
        Raw transmission map, shape (H, W), values in [0, 1].
    """
    # Normalise each channel by atmospheric light
    normalised = image / (atm_light + 1e-6)
    dark = _dark_channel(normalised, patch_size)
    transmission = 1.0 - omega * dark
    return transmission.astype(np.float32)


def _guided_filter(
    guide: np.ndarray,
    src: np.ndarray,
    radius: int,
    epsilon: float,
) -> np.ndarray:
    """Refine the transmission map with a guided filter.

    Preserves edges from the guide image (the original hazy frame) while
    smoothing the transmission map. Implemented from scratch so there is no
    dependency on opencv-contrib.

    Args:
        guide:   Greyscale guide image, shape (H, W), float32 in [0, 1].
        src:     Source map to filter (transmission), shape (H, W), float32.
        radius:  Box-filter radius.
        epsilon: Regularisation term preventing over-sharpening.

    Returns:
        Refined map, same shape as src.
    """
    ksize = (2 * radius + 1, 2 * radius + 1)

    mean_I  = cv2.boxFilter(guide,       cv2.CV_32F, ksize)
    mean_p  = cv2.boxFilter(src,         cv2.CV_32F, ksize)
    mean_Ip = cv2.boxFilter(guide * src, cv2.CV_32F, ksize)
    mean_II = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)

    cov_Ip = mean_Ip - mean_I * mean_p
    var_I  = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + epsilon)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)

    return mean_a * guide + mean_b


def _recover_scene(
    image: np.ndarray,
    transmission: np.ndarray,
    atm_light: np.ndarray,
    t_min: float,
) -> np.ndarray:
    """Recover the haze-free scene radiance.

    J(x) = (I(x) - A) / max(t(x), t_min) + A

    Args:
        image:        Float RGB image, shape (H, W, 3), values in [0, 1].
        transmission: Refined transmission map, shape (H, W).
        atm_light:    Atmospheric light, shape (3,).
        t_min:        Minimum transmission clamp to prevent divide-by-zero.

    Returns:
        Recovered scene radiance, shape (H, W, 3), values clipped to [0, 1].
    """
    t = np.maximum(transmission[:, :, np.newaxis], t_min)
    scene = (image - atm_light) / t + atm_light
    return np.clip(scene, 0.0, 1.0)


# =============================================================================
# PUBLIC INTERFACE
# =============================================================================

def dehaze_frame_dcp(frame: np.ndarray) -> np.ndarray:
    """Dehaze a single BGR frame using Dark Channel Prior.

    Full pipeline: dark channel → atmospheric light → transmission →
    guided-filter refinement → scene recovery.

    Args:
        frame: Raw BGR frame from OpenCV, shape (H, W, 3), dtype uint8.

    Returns:
        Dehazed BGR frame, same shape and dtype as input.
    """
    # BGR → RGB float [0, 1]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    dark     = _dark_channel(rgb, DCP_PATCH_SIZE)
    atm      = _estimate_atmospheric_light(rgb, dark)
    raw_t    = _estimate_transmission(rgb, atm, DCP_PATCH_SIZE, DCP_OMEGA)

    # Greyscale guide for guided filter (avoids colour fringing)
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    refined_t = _guided_filter(grey, raw_t, radius=40, epsilon=1e-3)

    scene = _recover_scene(rgb, refined_t, atm, DCP_T_MIN)

    # Float RGB → uint8 BGR
    out = (scene * 255).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
