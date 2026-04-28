from __future__ import annotations
"""
hazard_classifier.py — Hybrid hazard classification: rule-based fast path + CNN.

Stage 1 (rules, ~1 ms): Analyses pixel statistics to detect obvious hazard cues.
Stage 2 (CNN, ~5 ms): Runs only when rules are uncertain. Provides soft class
                       probabilities that are then temporally smoothed.

Public interface: HazardClassifier.classify(frame) → (class, confidence, method)
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from collections import deque
from torchvision import transforms

from config import (
    HAZARD_CLASSES,
    CLASSIFIER_WEIGHTS,
    CLASSIFIER_IMAGE_SIZE,
    CLASSIFIER_CNN_THRESHOLD,
    TEMPORAL_SMOOTHING_WINDOW,
    BLEND_THRESHOLD,
)
from classifier_model import load_classifier
from logger import get_logger

logger = get_logger()

# =============================================================================
# IMAGE TRANSFORM FOR CNN INPUT
# =============================================================================

_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(CLASSIFIER_IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# =============================================================================
# RULE-BASED DETECTORS (fast, no model required)
# =============================================================================

def _mean_brightness(frame: np.ndarray) -> float:
    """Return mean pixel brightness of a BGR frame (0–255)."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()


def _saturated_pixel_ratio(frame: np.ndarray, threshold: int = 240) -> float:
    """Return fraction of pixels above a brightness threshold (glare indicator)."""
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float((grey > threshold).mean())


def _dark_channel_mean(frame: np.ndarray, patch: int = 15) -> float:
    """Return mean of the dark channel map (high = fog/haze present)."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    min_ch = np.min(rgb, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    return float(cv2.erode(min_ch, kernel).mean())


def _rain_score(frame: np.ndarray) -> float:
    """Score likelihood of rain by detecting high-frequency vertical structures."""
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Second-derivative vertical filter highlights thin bright streaks
    kernel = np.array([[-1.0], [2.0], [-1.0]], dtype=np.float32)
    resp = cv2.filter2D(grey, -1, kernel)
    return float((np.abs(resp) > 25).mean())


def _snow_score(frame: np.ndarray) -> float:
    """Score likelihood of snow by detecting isolated bright blobs."""
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, bright = cv2.threshold(grey, 225, 255, cv2.THRESH_BINARY)
    # Erode removes large bright regions (sky, lights); keeps isolated flakes
    kernel = np.ones((7, 7), np.uint8)
    isolated = cv2.erode(bright, kernel)
    return float(isolated.sum()) / (255.0 * grey.shape[0] * grey.shape[1] + 1e-6)


def _rule_based_classify(frame: np.ndarray) -> tuple[str, float]:
    """Apply all rule detectors and return the most likely hazard class.

    Detectors run in priority order. The first strong match wins.

    Args:
        frame: BGR uint8 frame.

    Returns:
        Tuple of (hazard_class, rule_confidence).
    """
    brightness   = _mean_brightness(frame)
    glare_ratio  = _saturated_pixel_ratio(frame)
    dark_ch      = _dark_channel_mean(frame)
    rain_sc      = _rain_score(frame)
    snow_sc      = _snow_score(frame)

    # --- Decision tree ---
    if brightness < 55:
        return "lowlight", min(1.0, (55 - brightness) / 55 + 0.4)

    if glare_ratio > 0.08:
        return "glare", min(1.0, glare_ratio * 5)

    if snow_sc > 0.012:
        return "snow", min(1.0, snow_sc * 40)

    if rain_sc > 0.06:
        return "rain", min(1.0, rain_sc * 8)

    if dark_ch > 0.38:
        return "fog", min(1.0, dark_ch * 1.8)

    return "clear", 0.85


# =============================================================================
# TEMPORAL SMOOTHER
# =============================================================================

class _TemporalSmoother:
    """Averages per-class confidence scores over the last N frames.

    Prevents the hazard badge from jittering when the classifier oscillates
    between two similar classes (e.g. light fog vs. clear).
    """

    def __init__(self, window: int = TEMPORAL_SMOOTHING_WINDOW):
        """Initialise the deque history buffer.

        Args:
            window: Number of past frames to average over.
        """
        self._history: deque[dict[str, float]] = deque(maxlen=window)

    def update(self, scores: dict[str, float]) -> dict[str, float]:
        """Add new scores and return the smoothed average.

        Args:
            scores: Dict mapping class name → confidence score for this frame.

        Returns:
            Dict mapping class name → averaged confidence over the window.
        """
        self._history.append(scores)
        smoothed = {}
        for cls in HAZARD_CLASSES:
            smoothed[cls] = float(np.mean([h.get(cls, 0.0) for h in self._history]))
        return smoothed


# =============================================================================
# PUBLIC CLASSIFIER
# =============================================================================

class HazardClassifier:
    """Hybrid hazard classifier: rules → CNN → temporal smoothing.

    Usage:
        classifier = HazardClassifier(device)
        hazard, confidence, method = classifier.classify(frame)
        class_confidences = classifier.last_confidences
    """

    def __init__(self, device: torch.device):
        """Load CNN weights if available, set up temporal smoother.

        Falls back gracefully to rules-only mode if classifier weights are
        not found (i.e. before train_classifier.py has been run).

        Args:
            device: torch.device for CNN inference.
        """
        self.device = device
        self._smoother = _TemporalSmoother()
        self.last_confidences: dict[str, float] = {c: 0.0 for c in HAZARD_CLASSES}

        try:
            self._cnn = load_classifier(CLASSIFIER_WEIGHTS, device)
            self._cnn_available = True
            logger.info("Hazard CNN loaded — hybrid mode active.")
        except FileNotFoundError:
            self._cnn = None
            self._cnn_available = False
            logger.warning(
                "Classifier weights not found — running rules-only mode. "
                "Run train_classifier.py to enable CNN confirmation."
            )

    # ------------------------------------------------------------------
    def _cnn_classify(self, frame: np.ndarray) -> dict[str, float]:
        """Run the CNN on a frame and return per-class softmax probabilities.

        Args:
            frame: BGR uint8 frame.

        Returns:
            Dict mapping class name → probability.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = _transform(rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self._cnn(tensor)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        return {cls: float(probs[i]) for i, cls in enumerate(HAZARD_CLASSES)}

    # ------------------------------------------------------------------
    def classify(self, frame: np.ndarray) -> tuple[str, float, str]:
        """Classify the environmental hazard in a single frame.

        Pipeline:
            1. Rule-based fast path.
            2. If CNN is available AND rule confidence < CNN_THRESHOLD,
               run CNN and use its probabilities instead.
            3. Temporally smooth confidences over the window.
            4. Return top class, smoothed confidence, and method label.

        Args:
            frame: BGR uint8 frame.

        Returns:
            Tuple of:
                hazard (str)     — winning hazard class name.
                confidence (float) — smoothed confidence in [0, 1].
                method (str)     — "rules" or "cnn" indicating which stage decided.
        """
        rule_cls, rule_conf = _rule_based_classify(frame)
        method = "rules"

        if self._cnn_available and rule_conf < CLASSIFIER_CNN_THRESHOLD:
            cnn_scores = self._cnn_classify(frame)
            method = "cnn"
        else:
            # Build a pseudo-score dict from the rule result
            cnn_scores = {c: 0.05 for c in HAZARD_CLASSES}
            cnn_scores[rule_cls] = rule_conf

        # Temporal smoothing
        smoothed = self._smoother.update(cnn_scores)
        self.last_confidences = smoothed

        best_cls = max(smoothed, key=smoothed.get)
        best_conf = smoothed[best_cls]

        return best_cls, best_conf, method
