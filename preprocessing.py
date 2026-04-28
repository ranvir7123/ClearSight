from __future__ import annotations
"""
preprocessing.py — AOD-Net model definition and single-frame dehaze inference.

AOD-Net paper: "AOD-Net: All-in-One Dehazing Network" (Li et al., ICCV 2017)
Dehazing formula: J(x) = K(x) · I(x) − K(x) + 1
  where I(x) is the hazy input and J(x) is the clean output.
"""

import torch
import torch.nn as nn
import cv2
import numpy as np
from config import AODNET_WEIGHTS, AODNET_IMAGE_SIZE
from logger import get_logger

logger = get_logger()

# =============================================================================
# AOD-NET ARCHITECTURE
# =============================================================================

class AODNet(nn.Module):
    """AOD-Net: All-in-One Dehazing Network.

    Estimates a K map from the hazy image and uses it to recover the
    clean image via: J(x) = K(x) · I(x) − K(x) + 1.

    Layer channels follow the original paper exactly:
        conv1: 3 → 3,  kernel 1×1
        conv2: 3 → 3,  kernel 3×3
        conv3: 6 → 3,  kernel 5×5  (concat of conv1 + conv2)
        conv4: 6 → 3,  kernel 7×7  (concat of conv2 + conv3)
        conv5: 12 → 3, kernel 3×3  (concat of conv1 + conv2 + conv3 + conv4)
    """

    def __init__(self):
        """Initialise all convolutional layers and activation."""
        super(AODNet, self).__init__()

        self.relu = nn.ReLU(inplace=True)

        # K-estimation sub-network
        self.conv1 = nn.Conv2d(in_channels=3,  out_channels=3,  kernel_size=1,  padding=0)
        self.conv2 = nn.Conv2d(in_channels=3,  out_channels=3,  kernel_size=3,  padding=1)
        self.conv3 = nn.Conv2d(in_channels=6,  out_channels=3,  kernel_size=5,  padding=2)
        self.conv4 = nn.Conv2d(in_channels=6,  out_channels=3,  kernel_size=7,  padding=3)
        self.conv5 = nn.Conv2d(in_channels=12, out_channels=3,  kernel_size=3,  padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a hazy image tensor through AOD-Net and return the dehazed tensor.

        Args:
            x: Normalised hazy image tensor of shape (B, 3, H, W) in [0, 1].

        Returns:
            Dehazed image tensor of shape (B, 3, H, W), clamped to [0, 1].
        """
        # --- K estimation ---
        x1 = self.relu(self.conv1(x))
        x2 = self.relu(self.conv2(x1))
        x3 = self.relu(self.conv3(torch.cat([x1, x2], dim=1)))
        x4 = self.relu(self.conv4(torch.cat([x2, x3], dim=1)))
        k  = self.relu(self.conv5(torch.cat([x1, x2, x3, x4], dim=1)))

        # --- Dehazing formula: J(x) = K(x)·I(x) - K(x) + 1 ---
        output = k * x - k + 1
        return torch.clamp(output, 0.0, 1.0)


# =============================================================================
# WEIGHT LOADING
# =============================================================================

def load_aodnet(device: torch.device) -> AODNet:
    """Instantiate AOD-Net and load trained weights from config.AODNET_WEIGHTS.

    Args:
        device: torch.device to map the model onto (cpu or cuda).

    Returns:
        AODNet in eval mode with weights loaded.

    Raises:
        FileNotFoundError: If the weights file does not exist at the configured path.
    """
    import os
    if not os.path.exists(AODNET_WEIGHTS):
        raise FileNotFoundError(
            f"AOD-Net weights not found at: {AODNET_WEIGHTS}\n"
            "Run training.py first to generate the weights file."
        )

    model = AODNet().to(device)
    state_dict = torch.load(AODNET_WEIGHTS, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    logger.info(f"AOD-Net weights loaded from {AODNET_WEIGHTS}")
    return model


# =============================================================================
# SINGLE-FRAME DEHAZE INFERENCE
# =============================================================================

def dehaze_frame(model: AODNet, frame: np.ndarray, device: torch.device) -> np.ndarray:
    """Dehaze a single BGR frame using a loaded AOD-Net model.

    The frame is converted to RGB, normalised, passed through the model,
    then converted back to a uint8 BGR array ready for OpenCV display.

    Args:
        model:  AODNet instance in eval mode.
        frame:  Raw BGR frame from OpenCV (H, W, 3), dtype uint8.
        device: torch.device the model lives on.

    Returns:
        Dehazed BGR frame (H, W, 3), dtype uint8, same spatial size as input.
    """
    original_h, original_w = frame.shape[:2]
    target_h, target_w = AODNET_IMAGE_SIZE

    # Resize to the training resolution before inference
    resized = cv2.resize(frame, (target_w, target_h))

    # BGR → RGB, HWC → CHW, [0,255] → [0,1]
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float().div(255.0)
    tensor = tensor.unsqueeze(0).to(device)   # add batch dim

    with torch.no_grad():
        output = model(tensor)

    # CHW → HWC, [0,1] → [0,255], float → uint8
    out_np = output.squeeze(0).cpu().numpy().transpose(1, 2, 0)
    out_np = (out_np * 255).clip(0, 255).astype(np.uint8)

    # RGB → BGR for OpenCV
    out_bgr = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)

    # Restore original frame dimensions
    dehazed = cv2.resize(out_bgr, (original_w, original_h))
    return dehazed
