from __future__ import annotations
"""
utils.py — Frame manipulation, overlay drawing, and display composition.

All functions are pure (no model loading, no global state) and operate on
NumPy BGR arrays. build_display_frame() is the single call used by main.py
to compose the full side-by-side output frame.
"""

import time
import cv2
import numpy as np
from collections import deque
from config import (
    DISPLAY_WIDTH, DISPLAY_HEIGHT,
    FONT_SCALE, FONT_COLOR, FONT_THICKNESS,
    BADGE_HEIGHT, HAZARD_COLORS, HAZARD_CLASSES,
)

# =============================================================================
# FPS COUNTER
# =============================================================================

class FPSCounter:
    """Rolling-window frames-per-second counter.

    Measures actual wall-clock throughput over the last `window` frames
    so the displayed FPS smooths out instead of spiking every frame.
    """

    def __init__(self, window: int = 30):
        """Initialise the timestamp ring buffer.

        Args:
            window: Number of recent frames used for the FPS average.
        """
        self._ts: deque[float] = deque(maxlen=window)

    def tick(self) -> float:
        """Record the current timestamp and return the rolling FPS.

        Returns:
            Frames per second as a float. Returns 0.0 until at least
            two frames have been recorded.
        """
        self._ts.append(time.perf_counter())
        if len(self._ts) < 2:
            return 0.0
        elapsed = self._ts[-1] - self._ts[0]
        return (len(self._ts) - 1) / elapsed if elapsed > 0 else 0.0


# =============================================================================
# FRAME RESIZING
# =============================================================================

def resize_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize a frame to the given pixel dimensions.

    Args:
        frame:  BGR uint8 frame.
        width:  Target width in pixels.
        height: Target height in pixels.

    Returns:
        Resized BGR uint8 frame.
    """
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)


# =============================================================================
# YOLO DETECTION DRAWING
# =============================================================================

def draw_detections(frame: np.ndarray, detections: list) -> np.ndarray:
    """Draw bounding boxes, labels, and confidence scores on a frame.

    Args:
        frame:      BGR uint8 frame to draw on (modified in-place copy).
        detections: List of Detection objects from inference.py.

    Returns:
        Annotated BGR uint8 frame.
    """
    out = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = det.box
        label = f"{det.label} {det.confidence:.2f}"

        # Box
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Label background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                       FONT_SCALE, FONT_THICKNESS)
        cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 4, y1), (0, 200, 0), -1)

        # Label text
        cv2.putText(out, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE,
                    (0, 0, 0), FONT_THICKNESS, cv2.LINE_AA)
    return out


# =============================================================================
# HAZARD BADGE (top banner)
# =============================================================================

def draw_hazard_badge(
    frame: np.ndarray,
    hazard: str,
    confidence: float,
    method: str,
    flash: bool = False,
) -> np.ndarray:
    """Draw the hazard status banner at the top of a frame.

    The banner shows the detected hazard class, confidence score, and which
    classifier stage produced the result. When `flash` is True (first few
    frames after a hazard transition) the background pulses white to signal
    the change visually.

    Args:
        frame:      BGR uint8 frame — hazard banner is prepended vertically.
        hazard:     Hazard class string (e.g. "fog").
        confidence: Confidence score in [0, 1].
        method:     "rules" or "cnn" — which classifier stage decided.
        flash:      True to draw a bright flash background (transition animation).

    Returns:
        New BGR frame with BADGE_HEIGHT extra rows on top.
    """
    h, w = frame.shape[:2]
    badge = np.zeros((BADGE_HEIGHT, w, 3), dtype=np.uint8)

    # Background colour — flash white on transition, else hazard colour
    bg_color = (255, 255, 255) if flash else HAZARD_COLORS.get(hazard, (80, 80, 80))
    badge[:] = bg_color

    # Hazard icon emoji-substitute: a filled circle on the left
    dot_color = (0, 0, 0) if flash else (255, 255, 255)
    cv2.circle(badge, (BADGE_HEIGHT // 2, BADGE_HEIGHT // 2),
               BADGE_HEIGHT // 2 - 6, dot_color, -1)

    text_color = (0, 0, 0) if flash else (255, 255, 255)

    # Main hazard label (large)
    main_text = f"HAZARD: {hazard.upper()}"
    cv2.putText(badge, main_text, (BADGE_HEIGHT + 4, BADGE_HEIGHT // 2 - 2),
                cv2.FONT_HERSHEY_DUPLEX, 0.75, text_color, 2, cv2.LINE_AA)

    # Confidence + method (smaller, right-aligned)
    sub_text = f"conf: {confidence:.0%}  |  via: {method}"
    (sw, _), _ = cv2.getTextSize(sub_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.putText(badge, sub_text, (w - sw - 10, BADGE_HEIGHT // 2 + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, text_color, 1, cv2.LINE_AA)

    return np.vstack([badge, frame])


# =============================================================================
# STATS OVERLAY (FPS + timing + detections)
# =============================================================================

def draw_stats_overlay(
    frame: np.ndarray,
    fps: float,
    aod_ms: float,
    yolo_ms: float,
    n_detections: int,
    avg_conf: float,
) -> np.ndarray:
    """Overlay runtime statistics on the bottom-left of a frame.

    Args:
        frame:        BGR uint8 frame.
        fps:          Measured frames per second.
        aod_ms:       AOD-Net / restoration inference time in milliseconds.
        yolo_ms:      YOLOv8 inference time in milliseconds.
        n_detections: Number of objects detected in this frame.
        avg_conf:     Average detection confidence for this frame.

    Returns:
        Frame with text overlay (modified copy).
    """
    out = frame.copy()
    h = frame.shape[0]

    lines = [
        f"FPS: {fps:.1f}",
        f"Restore: {aod_ms:.1f}ms",
        f"YOLO: {yolo_ms:.1f}ms",
        f"Dets: {n_detections}  AvgConf: {avg_conf:.2f}",
    ]
    y = h - (len(lines) * 22) - 8
    for line in lines:
        cv2.putText(out, line, (8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE,
                    (0, 0, 0), FONT_THICKNESS + 1, cv2.LINE_AA)
        cv2.putText(out, line, (8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE,
                    FONT_COLOR, FONT_THICKNESS, cv2.LINE_AA)
        y += 22
    return out


# =============================================================================
# HAZARD TIMELINE STRIP (bottom of dashboard frame)
# =============================================================================

def draw_hazard_timeline(width: int, hazard_history: list[str]) -> np.ndarray:
    """Render a colour-coded horizontal timeline strip of past hazard detections.

    Each pixel column represents one historical frame coloured by hazard class.
    The strip is always `width` pixels wide; older history is cropped from the left.

    Args:
        width:          Width of the strip in pixels.
        hazard_history: List of hazard class strings (oldest first).

    Returns:
        BGR uint8 image of shape (24, width, 3).
    """
    strip_h = 24
    strip = np.zeros((strip_h, width, 3), dtype=np.uint8)

    history = hazard_history[-width:]   # keep only the most recent `width` entries
    for i, cls in enumerate(history):
        color = HAZARD_COLORS.get(cls, (80, 80, 80))
        strip[:, i] = color

    # Overlay class label every ~200px for readability
    if hazard_history:
        latest = hazard_history[-1]
        cv2.putText(strip, latest, (4, strip_h - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

    return strip


# =============================================================================
# SIDE-BY-SIDE LAYOUT
# =============================================================================

def make_side_by_side(
    left: np.ndarray,
    right: np.ndarray,
) -> np.ndarray:
    """Resize and horizontally concatenate two frames into a single display frame.

    Each panel gets half of DISPLAY_WIDTH and all of DISPLAY_HEIGHT.

    Args:
        left:  BGR frame for the left panel (original foggy).
        right: BGR frame for the right panel (restored + detections).

    Returns:
        Combined BGR frame of shape (DISPLAY_HEIGHT, DISPLAY_WIDTH, 3).
    """
    panel_w = DISPLAY_WIDTH // 2
    panel_h = DISPLAY_HEIGHT

    left_r  = resize_frame(left,  panel_w, panel_h)
    right_r = resize_frame(right, panel_w, panel_h)

    # Panel labels
    _label(left_r,  "Original")
    _label(right_r, "ClearSight")

    return np.hstack([left_r, right_r])


def _label(panel: np.ndarray, text: str) -> None:
    """Draw a panel label in the top-right corner (modifies in-place).

    Args:
        panel: BGR frame to draw on.
        text:  Label string.
    """
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    x = panel.shape[1] - tw - 8
    cv2.putText(panel, text, (x, th + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(panel, text, (x, th + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


# =============================================================================
# MASTER DISPLAY COMPOSER
# =============================================================================

def build_display_frame(
    original: np.ndarray,
    restored: np.ndarray,
    detections: list,
    hazard: str,
    confidence: float,
    method: str,
    fps: float,
    aod_ms: float,
    yolo_ms: float,
    hazard_history: list[str],
    flash: bool = False,
) -> np.ndarray:
    """Compose the full output frame shown in the ClearSight window.

    Layout (top → bottom):
        BADGE_HEIGHT px  — hazard status banner
        DISPLAY_HEIGHT px — side-by-side panels [Original | Restored + YOLO]
        24 px            — hazard timeline strip

    Args:
        original:       Raw foggy BGR frame.
        restored:       Dehazed / restored BGR frame.
        detections:     List of Detection objects for the restored frame.
        hazard:         Classified hazard string.
        confidence:     Classifier confidence.
        method:         "rules" or "cnn".
        fps:            Current FPS.
        aod_ms:         Restoration inference time ms.
        yolo_ms:        YOLO inference time ms.
        hazard_history: List of past hazard class strings for the timeline.
        flash:          True if this is a hazard-transition frame.

    Returns:
        Full composite BGR frame ready for cv2.imshow().
    """
    from inference import average_confidence

    annotated = draw_detections(restored, detections)
    annotated = draw_stats_overlay(
        annotated, fps, aod_ms, yolo_ms,
        len(detections), average_confidence(detections),
    )

    combined = make_side_by_side(original, annotated)
    combined = draw_hazard_badge(combined, hazard, confidence, method, flash)

    timeline = draw_hazard_timeline(combined.shape[1], hazard_history)
    return np.vstack([combined, timeline])
