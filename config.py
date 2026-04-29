"""
config.py — Central configuration for the ClearSight pipeline.

All tunable parameters live here. No magic numbers anywhere else in the codebase.
"""

import os

# =============================================================================
# PATHS
# =============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model weights
AODNET_WEIGHTS      = os.path.join(BASE_DIR, "models", "aodnet_weights.pth")
FFA_WEIGHTS         = os.path.join(BASE_DIR, "models", "ffa_weights.pth")
CYCLEGAN_G_WEIGHTS  = os.path.join(BASE_DIR, "models", "cyclegan_g_h2c.pth")
CLASSIFIER_WEIGHTS  = os.path.join(BASE_DIR, "models", "classifier_weights.pth")
YOLO_WEIGHTS        = os.path.join(BASE_DIR, "models", "yolov8n.pt")

# Training data — AOD-Net (RESIDE ITS)
TRAIN_HAZY_DIR  = os.path.join(BASE_DIR, "ITS", "archive", "hazy")
TRAIN_CLEAN_DIR = os.path.join(BASE_DIR, "ITS", "archive", "clear")
TEST_HAZY_DIR   = os.path.join(BASE_DIR, "RTTS", "JPEGImages")
TEST_CLEAN_DIR  = os.path.join(BASE_DIR, "ITS", "archive", "clear")

# Training data — Hazard classifier (multi-source)
CLASSIFIER_DATA_DIR = os.path.join(BASE_DIR, "data", "classifier")

# Output directories
LOGS_DIR            = os.path.join(BASE_DIR, "logs")
OUTPUTS_DIR         = os.path.join(BASE_DIR, "outputs")
TRAINING_GRAPHS_DIR = os.path.join(BASE_DIR, "training_graphs")

# =============================================================================
# INPUT SOURCE
# =============================================================================

# "camera" → live webcam (CAMERA_INDEX)
# "video"  → file at VIDEO_PATH
# "folder" → loop images in INPUT_FOLDER (useful for benchmark / review)
# "rtsp"   → live RTSP stream from IP camera (RTSP_URL)
INPUT_SOURCE  = "folder"
CAMERA_INDEX  = 0
VIDEO_PATH    = os.path.join(BASE_DIR, "testing_folder","videoplayback.mp4")
INPUT_FOLDER  = os.path.join(BASE_DIR, "RTTS", "JPEGImages")
RTSP_URL      = "rtsp://192.168.1.100:554/stream"

# =============================================================================
# PIPELINE FLAGS
# =============================================================================

# Master toggle — False runs raw YOLO for baseline benchmarking
ENABLE_DEFOGGING = True

# When True, hazard classifier routes each frame to the right restoration method.
# When False, AOD-Net is used for all frames regardless of hazard type.
ENABLE_HAZARD_ROUTING = True

# =============================================================================
# HAZARD CLASSIFIER
# =============================================================================

# 6-class set (sandstorm excluded — no dataset available)
HAZARD_CLASSES = ["clear", "fog", "rain", "snow", "lowlight", "glare"]

# Image size fed to the CNN classifier
CLASSIFIER_IMAGE_SIZE = (224, 224)

# If CNN top-class confidence is below this, rule-based result wins instead
CLASSIFIER_CNN_THRESHOLD = 0.55

# If top-class confidence is below this, blend top-2 restoration outputs
BLEND_THRESHOLD = 0.30

# Number of past frames to smooth classifier decisions over (prevents badge jitter)
TEMPORAL_SMOOTHING_WINDOW = 5

# Colour coding for hazard badge (BGR)
HAZARD_COLORS = {
    "clear":    (100, 200, 100),
    "fog":      (220, 220, 200),
    "rain":     ( 80, 140, 220),
    "snow":     (230, 230, 255),
    "lowlight": ( 60,  60, 160),
    "glare":    ( 30, 200, 255),
}

# =============================================================================
# HAZARD CLASSIFIER TRAINING
# =============================================================================

CLASSIFIER_EPOCHS     = 30
CLASSIFIER_BATCH_SIZE = 32
CLASSIFIER_LR         = 0.001
CLASSIFIER_SAVE_EVERY = 5

# =============================================================================
# FFA-NET TRAINING
# =============================================================================

FFA_EPOCHS      = 40
FFA_BATCH_SIZE  = 4
FFA_LR          = 1e-4
FFA_NUM_GROUPS  = 3
FFA_NUM_BLOCKS  = 4
FFA_CHANNELS    = 64
FFA_IMAGE_SIZE  = (256, 256)
FFA_SAVE_EVERY  = 10

# =============================================================================
# CYCLEGAN TRAINING
# =============================================================================

CYCLEGAN_EPOCHS     = 30
CYCLEGAN_BATCH_SIZE = 2
CYCLEGAN_LR         = 2e-4
CYCLEGAN_IMAGE_SIZE = (256, 256)
CYCLEGAN_SAVE_EVERY = 5

# =============================================================================
# FOG RESTORATION MODEL SELECTION
# =============================================================================

# Which model to use for fog when routing is enabled.
# Options: "aodnet", "ffa", "cyclegan", "dcp", "ensemble"
# "ensemble" blends aodnet + ffa weighted by classifier confidence
FOG_RESTORATION_MODEL = "ffa"

# =============================================================================
# DARK CHANNEL PRIOR (DCP) — classical baseline
# =============================================================================

DCP_PATCH_SIZE = 15     # Local window for dark channel minimum filter
DCP_OMEGA      = 0.95   # Dehazing strength (< 1 preserves slight depth cue)
DCP_T_MIN      = 0.10   # Minimum transmission — prevents division by near-zero

# =============================================================================
# ENHANCEMENT FILTERS
# =============================================================================

# CLAHE — low-light enhancement
CLAHE_CLIP_LIMIT = 3.0
CLAHE_TILE_SIZE  = (8, 8)

# Rain removal — median + morphological filter
RAIN_MEDIAN_KERNEL = 3
RAIN_MORPH_KERNEL  = 3

# Snow removal — non-local means denoising
SNOW_NLM_H          = 10   # Filter strength (higher = more smoothing)
SNOW_NLM_TEMPLATE   = 7    # Template patch size
SNOW_NLM_SEARCH     = 21   # Search window size

# Low-light gamma correction applied after CLAHE
GAMMA_VALUE = 1.5

# Glare / overexposure — tone mapping gamma
TONE_MAP_GAMMA = 2.2

# =============================================================================
# AOD-NET TRAINING
# =============================================================================

AODNET_EPOCHS     = 50
AODNET_BATCH_SIZE = 8
AODNET_LR         = 0.001
AODNET_IMAGE_SIZE = (320, 320)   # (H, W) resize during training
AODNET_SAVE_EVERY = 10

# =============================================================================
# YOLO INFERENCE
# =============================================================================

YOLO_CONFIDENCE = 0.4    # Minimum confidence to display a detection
YOLO_IOU        = 0.45   # IoU threshold for NMS
YOLO_CLASSES    = None   # None → detect all COCO classes
YOLO_IMAGE_SIZE = 640    # Input resolution fed to YOLO

# =============================================================================
# DISPLAY
# =============================================================================

WINDOW_NAME    = "ClearSight"
DISPLAY_WIDTH  = 1280   # Total width of combined side-by-side frame
DISPLAY_HEIGHT = 480    # Height of each panel

# Overlay text
FONT_SCALE     = 0.55
FONT_COLOR     = (0, 255, 0)   # Green (BGR)
FONT_THICKNESS = 1

# Hazard badge (top banner)
BADGE_HEIGHT   = 60    # Pixels reserved for the hazard status banner

# =============================================================================
# DASHBOARD
# =============================================================================

DASHBOARD_ENABLED         = True
DASHBOARD_UPDATE_INTERVAL = 10   # Refresh dashboard every N frames

# =============================================================================
# OUTPUT VIDEO EXPORT
# =============================================================================

SAVE_OUTPUT_VIDEO        = True
OUTPUT_WITH_CLEARSIGHT   = os.path.join(OUTPUTS_DIR, "with_clearsight.mp4")
OUTPUT_WITHOUT_CLEARSIGHT = os.path.join(OUTPUTS_DIR, "without_clearsight.mp4")
OUTPUT_FPS               = 20

# =============================================================================
# STRESS TEST (benchmark.py --stress flag)
# =============================================================================

STRESS_TEST_STEPS   = 10                           # Intensity levels 0→1
STRESS_TEST_CLASSES = ["fog", "rain", "snow"]      # Hazards to synthesise

# =============================================================================
# BENCHMARK / LOGGING
# =============================================================================

BENCHMARK_LOG = os.path.join(LOGS_DIR, "benchmark.csv")
LOG_FILE      = os.path.join(LOGS_DIR, "clearsight.log")
