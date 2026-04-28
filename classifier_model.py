from __future__ import annotations
"""
classifier_model.py — Tiny CNN architecture for 6-class hazard classification.

Architecture: 4 conv blocks (Conv → BN → ReLU → MaxPool) → AdaptiveAvgPool
→ two FC layers → 6 logits.

Designed to be small enough to run at real-time speed on Jetson Nano while
still being accurate enough to distinguish fog / rain / snow / lowlight / glare
/ clear from a single frame.
"""

import torch
import torch.nn as nn
from config import HAZARD_CLASSES

# =============================================================================
# MODEL DEFINITION
# =============================================================================

class HazardCNN(nn.Module):
    """Lightweight 4-block CNN for per-frame hazard classification.

    Input:  (B, 3, 224, 224) — normalised RGB tensor.
    Output: (B, num_classes) — raw logits (apply softmax for probabilities).
    """

    def __init__(self, num_classes: int = len(HAZARD_CLASSES)):
        """Initialise conv blocks and FC classifier head.

        Args:
            num_classes: Number of output hazard classes. Defaults to
                         len(HAZARD_CLASSES) from config.
        """
        super(HazardCNN, self).__init__()

        # --- Feature extractor ---
        # Each block halves spatial dimensions via MaxPool(2).
        # Channel progression: 3 → 32 → 64 → 128 → 256
        self.features = nn.Sequential(
            # Block 1: 224 × 224 → 112 × 112
            nn.Conv2d(3,   32,  kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: 112 × 112 → 56 × 56
            nn.Conv2d(32,  64,  kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3: 56 × 56 → 28 × 28
            nn.Conv2d(64,  128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 4: 28 × 28 → 14 × 14
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        # Collapse spatial dims to 4 × 4 regardless of input size
        self.pool = nn.AdaptiveAvgPool2d((4, 4))

        # --- Classifier head ---
        self.classifier = nn.Sequential(
            nn.Flatten(),                          # 256 × 4 × 4 = 4096
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(512, num_classes),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialise conv layers with Kaiming normal and FC layers with Xavier."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Normalised RGB tensor, shape (B, 3, 224, 224).

        Returns:
            Raw logits, shape (B, num_classes).
        """
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


# =============================================================================
# WEIGHT LOADING HELPER
# =============================================================================

def load_classifier(weights_path: str, device: torch.device) -> HazardCNN:
    """Instantiate HazardCNN and load trained weights.

    Args:
        weights_path: Path to the saved .pth state dict.
        device:       torch.device to place the model on.

    Returns:
        HazardCNN in eval mode with weights loaded.

    Raises:
        FileNotFoundError: If the weights file does not exist.
    """
    import os
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"Hazard classifier weights not found at: {weights_path}\n"
            "Run train_classifier.py first to generate the weights file."
        )

    model = HazardCNN().to(device)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model
