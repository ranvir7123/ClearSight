"""
enhancement.py — Classical image restoration filters for non-fog hazards.

Each public function takes a BGR uint8 frame and returns a restored BGR uint8 frame.
The apply_restoration() function is the single entry point used by the pipeline.
"""

import cv2
import numpy as np
from config import (
    CLAHE_CLIP_LIMIT, CLAHE_TILE_SIZE,
    RAIN_MEDIAN_KERNEL, RAIN_MORPH_KERNEL,
    SNOW_NLM_H, SNOW_NLM_TEMPLATE, SNOW_NLM_SEARCH,
    GAMMA_VALUE, TONE_MAP_GAMMA,
    BLEND_THRESHOLD, HAZARD_CLASSES,
    FOG_RESTORATION_MODEL,
)
from __future__ import annotations
from typing import Optional
from logger import get_logger

logger = get_logger()

# Pre-built CLAHE object — created once, reused every frame
_clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_SIZE)

# =============================================================================
# LOW-LIGHT ENHANCEMENT
# =============================================================================

def enhance_lowlight(frame: np.ndarray) -> np.ndarray:
    """Enhance a low-light frame using CLAHE on the L channel + gamma correction.

    Converts to LAB, applies CLAHE only to the luminance channel so colour
    hue is preserved, then applies a gamma lift to brighten mid-tones.

    Args:
        frame: BGR uint8 frame.

    Returns:
        Brightened BGR uint8 frame.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_clahe = _clahe.apply(l)
    merged = cv2.merge([l_clahe, a, b])
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    # Gamma correction: pixel' = pixel^(1/gamma) lifts dark regions
    inv_gamma = 1.0 / GAMMA_VALUE
    table = np.array([((i / 255.0) ** inv_gamma) * 255
                      for i in range(256)], dtype=np.uint8)
    return cv2.LUT(enhanced, table)


# =============================================================================
# GLARE / OVEREXPOSURE REDUCTION
# =============================================================================

def reduce_glare(frame: np.ndarray) -> np.ndarray:
    """Reduce overexposure / glare using Reinhard tone mapping on the L channel.

    Applies Reinhard's photographic tone-mapping operator in LAB space so only
    luminance is compressed, preserving colour saturation.

    Args:
        frame: BGR uint8 frame.

    Returns:
        Tone-mapped BGR uint8 frame.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    l, a, b = cv2.split(lab)

    # Normalise L to [0, 1]
    l_norm = l / 255.0

    # Reinhard operator: L' = L / (1 + L)
    l_mapped = l_norm / (1.0 + l_norm)

    # Rescale back; boost slightly to compensate for overall darkening
    l_mapped = np.clip(l_mapped * 1.5 * 255.0, 0, 255).astype(np.uint8)

    merged = cv2.merge([l_mapped, a.astype(np.uint8), b.astype(np.uint8)])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


# =============================================================================
# RAIN REMOVAL
# =============================================================================

def remove_rain(frame: np.ndarray) -> np.ndarray:
    """Remove rain streaks using a directional morphological filter + median blur.

    Rain streaks are near-vertical, elongated bright structures. A morphological
    closing with a small horizontal kernel fills them, and a median blur smooths
    residual noise without blurring edges significantly.

    Args:
        frame: BGR uint8 frame.

    Returns:
        De-rained BGR uint8 frame.
    """
    # Horizontal structuring element — perpendicular to rain streak direction
    h_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (RAIN_MORPH_KERNEL * 3, 1)
    )
    # Morphological closing fills vertical bright streaks
    closed = cv2.morphologyEx(frame, cv2.MORPH_CLOSE, h_kernel)

    # Median blur suppresses remaining high-frequency streak noise
    k = RAIN_MEDIAN_KERNEL if RAIN_MEDIAN_KERNEL % 2 == 1 else RAIN_MEDIAN_KERNEL + 1
    derained = cv2.medianBlur(closed, k)
    return derained


# =============================================================================
# SNOW REMOVAL
# =============================================================================

def remove_snow(frame: np.ndarray) -> np.ndarray:
    """Remove snow using Non-Local Means denoising.

    Snow appears as bright random blobs. NLM denoising suppresses them
    while preserving image structure better than Gaussian blur.

    Args:
        frame: BGR uint8 frame.

    Returns:
        De-snowed BGR uint8 frame.
    """
    desnowed = cv2.fastNlMeansDenoisingColored(
        frame,
        None,
        h=SNOW_NLM_H,
        hColor=SNOW_NLM_H,
        templateWindowSize=SNOW_NLM_TEMPLATE,
        searchWindowSize=SNOW_NLM_SEARCH,
    )
    return desnowed


# =============================================================================
# RESTORATION ROUTER — main pipeline entry point
# =============================================================================

def apply_restoration(
    frame: np.ndarray,
    hazard: str,
    aodnet,
    device,
    class_confidences: Optional[dict] = None,
) -> np.ndarray:
    """Route a frame to the correct restoration method based on hazard class.

    If the classifier is uncertain (top confidence < BLEND_THRESHOLD), blends
    the outputs of the top-2 restoration methods weighted by their confidence.

    Args:
        frame:             BGR uint8 frame.
        hazard:            Top hazard class string from the classifier.
        aodnet:            Loaded AODNet model (used for fog).
        device:            torch.device the AODNet lives on.
        class_confidences: Dict mapping class name → confidence score.
                           If provided, enables confidence-weighted blending.

    Returns:
        Restored BGR uint8 frame.
    """
    # Lazy imports avoid circular dependency (preprocessing/dcp import from config only)
    from preprocessing import dehaze_frame as aod_dehaze
    from dcp import dehaze_frame_dcp

    def _fog_restore(frame: np.ndarray) -> np.ndarray:
        """Route fog frames to the configured fog restoration model."""
        model_choice = FOG_RESTORATION_MODEL
        if model_choice == "ffa":
            try:
                from ffa_net import load_ffa, dehaze_frame_ffa
                if not hasattr(_fog_restore, "_ffa"):
                    _fog_restore._ffa = load_ffa(device)
                return dehaze_frame_ffa(_fog_restore._ffa, frame, device)
            except (FileNotFoundError, Exception):
                pass
        if model_choice == "cyclegan":
            try:
                from cyclegan_dehaze import load_cyclegan_generator, dehaze_frame_cyclegan
                if not hasattr(_fog_restore, "_cgan"):
                    _fog_restore._cgan = load_cyclegan_generator(device)
                return dehaze_frame_cyclegan(_fog_restore._cgan, frame, device)
            except (FileNotFoundError, Exception):
                pass
        if model_choice == "ensemble":
            try:
                from ffa_net import load_ffa, dehaze_frame_ffa
                if not hasattr(_fog_restore, "_ffa"):
                    _fog_restore._ffa = load_ffa(device)
                aod_out = aod_dehaze(aodnet, frame, device)
                ffa_out = dehaze_frame_ffa(_fog_restore._ffa, frame, device)
                return cv2.addWeighted(aod_out, 0.4, ffa_out, 0.6, 0)
            except (FileNotFoundError, Exception):
                pass
        if model_choice == "dcp":
            from dcp import dehaze_frame_dcp
            return dehaze_frame_dcp(frame)
        return aod_dehaze(aodnet, frame, device)

    def _single(frame: np.ndarray, cls: str) -> np.ndarray:
        """Apply the restoration for one hazard class."""
        if cls == "fog":
            return _fog_restore(frame)
        elif cls == "rain":
            return remove_rain(frame)
        elif cls == "snow":
            return remove_snow(frame)
        elif cls == "lowlight":
            return enhance_lowlight(frame)
        elif cls == "glare":
            return reduce_glare(frame)
        else:  # "clear" or unknown
            return frame.copy()

    # --- Confidence-weighted blending when classifier is uncertain ---
    if class_confidences and len(class_confidences) >= 2:
        sorted_classes = sorted(class_confidences.items(), key=lambda x: -x[1])
        top_cls, top_conf = sorted_classes[0]
        sec_cls, sec_conf = sorted_classes[1]

        if top_conf < BLEND_THRESHOLD and sec_conf > 0:
            logger.debug(
                f"Blending [{top_cls}:{top_conf:.2f}] + [{sec_cls}:{sec_conf:.2f}]"
            )
            out1 = _single(frame, top_cls)
            out2 = _single(frame, sec_cls)
            total = top_conf + sec_conf
            alpha = top_conf / total
            return cv2.addWeighted(out1, alpha, out2, 1.0 - alpha, 0)

    return _single(frame, hazard)


# =============================================================================
# STRESS-TEST HAZARD SYNTHESISERS (used by benchmark.py)
# =============================================================================

def synthesise_fog(frame: np.ndarray, intensity: float) -> np.ndarray:
    """Blend frame with a white overlay to simulate fog at a given intensity.

    Args:
        frame:     BGR uint8 frame.
        intensity: Float in [0, 1]; 0 = no fog, 1 = fully white.

    Returns:
        Fogged BGR uint8 frame.
    """
    fog_layer = np.full_like(frame, 255)
    return cv2.addWeighted(frame, 1.0 - intensity, fog_layer, intensity, 0)


def synthesise_rain(frame: np.ndarray, intensity: float) -> np.ndarray:
    """Add synthetic rain streaks to simulate rain at a given intensity.

    Args:
        frame:     BGR uint8 frame.
        intensity: Float in [0, 1]; controls streak density.

    Returns:
        Rainy BGR uint8 frame.
    """
    h, w = frame.shape[:2]
    rain = frame.copy()
    n_streaks = int(intensity * 800)
    for _ in range(n_streaks):
        x = np.random.randint(0, w)
        y = np.random.randint(0, h - 25)
        length = np.random.randint(10, 25)
        cv2.line(rain, (x, y), (x + np.random.randint(-2, 3), min(y + length, h - 1)),
                 (200, 200, 220), 1)
    return rain


def synthesise_snow(frame: np.ndarray, intensity: float) -> np.ndarray:
    """Add synthetic snow blobs to simulate snowfall at a given intensity.

    Args:
        frame:     BGR uint8 frame.
        intensity: Float in [0, 1]; controls flake density.

    Returns:
        Snowy BGR uint8 frame.
    """
    h, w = frame.shape[:2]
    snow = frame.copy()
    n_flakes = int(intensity * 1200)
    for _ in range(n_flakes):
        x = np.random.randint(0, w)
        y = np.random.randint(0, h)
        r = np.random.randint(1, 3)
        cv2.circle(snow, (x, y), r, (255, 255, 255), -1)
    return snow
