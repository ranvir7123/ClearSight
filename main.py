from __future__ import annotations
"""
main.py — ClearSight pipeline entry point.

Usage:
    python main.py                        # use settings from config.py
    python main.py --source video         # override input source
    python main.py --source camera
    python main.py --source folder
    python main.py --source rtsp
    python main.py --no-defogging         # disable restoration (baseline mode)
    python main.py --no-routing           # force AOD-Net for all frames
    python main.py --no-save              # do not write output videos
    python main.py --no-dashboard         # disable the dashboard window
"""

import os
import sys
import time
import argparse
import cv2
import glob
import torch
import numpy as np

from config import (
    INPUT_SOURCE, CAMERA_INDEX, VIDEO_PATH, INPUT_FOLDER, RTSP_URL,
    ENABLE_DEFOGGING, ENABLE_HAZARD_ROUTING,
    WINDOW_NAME, DISPLAY_WIDTH, DISPLAY_HEIGHT,
    SAVE_OUTPUT_VIDEO, OUTPUT_WITH_CLEARSIGHT, OUTPUT_WITHOUT_CLEARSIGHT,
    OUTPUT_FPS, DASHBOARD_ENABLED, DASHBOARD_UPDATE_INTERVAL,
    LOGS_DIR, OUTPUTS_DIR,
)
from preprocessing import load_aodnet
from hazard_classifier import HazardClassifier
from enhancement import apply_restoration
from inference import load_yolo, run_inference, average_confidence
from utils import FPSCounter, draw_detections, draw_stats_overlay, build_display_frame
from dashboard import Dashboard
from logger import get_logger, log_section, log_config

logger = get_logger()

# =============================================================================
# ARGUMENT PARSER
# =============================================================================

def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments, falling back to config.py defaults.

    Returns:
        Parsed argument namespace.
    """
    p = argparse.ArgumentParser(description="ClearSight — Adaptive Defogging Pipeline")
    p.add_argument("--source",       type=str, default=None,
                   choices=["camera", "video", "folder", "rtsp"],
                   help="Override INPUT_SOURCE from config.py.")
    p.add_argument("--no-defogging", action="store_true",
                   help="Disable all restoration (raw YOLO baseline).")
    p.add_argument("--no-routing",   action="store_true",
                   help="Skip hazard routing — apply AOD-Net to every frame.")
    p.add_argument("--no-save",      action="store_true",
                   help="Do not write output videos.")
    p.add_argument("--no-dashboard", action="store_true",
                   help="Disable the live dashboard window.")
    return p.parse_args()


# =============================================================================
# INPUT SOURCE HELPERS
# =============================================================================

def _open_capture(source: str) -> cv2.VideoCapture:
    """Open a VideoCapture for the given source type.

    Args:
        source: One of "camera", "video", "rtsp". ("folder" is handled separately.)

    Returns:
        Opened cv2.VideoCapture.

    Raises:
        RuntimeError: If the capture cannot be opened.
    """
    if source == "camera":
        cap = cv2.VideoCapture(CAMERA_INDEX)
    elif source == "rtsp":
        cap = cv2.VideoCapture(RTSP_URL)
    else:  # video
        cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open input source '{source}'. "
            "Check CAMERA_INDEX / VIDEO_PATH / RTSP_URL in config.py."
        )
    return cap


def _folder_frames(folder: str):
    """Generator that yields BGR frames from image files in a folder.

    Args:
        folder: Path to directory of images.

    Yields:
        BGR uint8 numpy arrays.
    """
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
    paths = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(folder, ext)))
    paths.sort()
    if not paths:
        raise RuntimeError(f"No images found in folder: {folder}")
    logger.info(f"Folder mode: {len(paths)} images in {folder}")
    for p in paths:
        frame = cv2.imread(p)
        if frame is not None:
            yield frame


# =============================================================================
# OUTPUT VIDEO WRITER
# =============================================================================

def _open_writer(path: str, width: int, height: int, fps: float) -> cv2.VideoWriter:
    """Open a VideoWriter for the given output path.

    Args:
        path:   Output file path (.mp4).
        width:  Frame width in pixels.
        height: Frame height in pixels.
        fps:    Playback FPS for the output file.

    Returns:
        Opened cv2.VideoWriter.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
    if not writer.isOpened():
        logger.warning(f"Could not open VideoWriter for {path}")
    return writer


# =============================================================================
# RESTORATION ROUTING
# =============================================================================

def _restore(
    frame: np.ndarray,
    hazard: str,
    enable_routing: bool,
    aodnet,
    device: torch.device,
    class_confidences: dict,
) -> tuple[np.ndarray, float]:
    """Apply the appropriate restoration to a single frame and time it.

    Args:
        frame:             BGR uint8 frame.
        hazard:            Classified hazard string.
        enable_routing:    If False, force AOD-Net regardless of hazard class.
        aodnet:            Loaded AODNet model.
        device:            torch.device.
        class_confidences: Per-class confidence dict from the classifier.

    Returns:
        Tuple of (restored_frame, elapsed_ms).
    """
    from preprocessing import dehaze_frame

    t0 = time.perf_counter()

    if not enable_routing:
        # Force AOD-Net for all frames (no-routing mode)
        restored = dehaze_frame(aodnet, frame, device)
    else:
        restored = apply_restoration(frame, hazard, aodnet, device, class_confidences)

    ms = (time.perf_counter() - t0) * 1000.0
    return restored, ms


# =============================================================================
# MAIN LOOP
# =============================================================================

def run(args: argparse.Namespace) -> None:
    """Load all models and run the ClearSight pipeline loop.

    Args:
        args: Parsed command-line arguments.
    """
    os.makedirs(LOGS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    # ---- Resolve runtime flags ----
    source         = args.source or INPUT_SOURCE
    enable_defog   = ENABLE_DEFOGGING and not args.no_defogging
    enable_routing = ENABLE_HAZARD_ROUTING and not args.no_routing
    save_video     = SAVE_OUTPUT_VIDEO and not args.no_save
    show_dashboard = DASHBOARD_ENABLED and not args.no_dashboard

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    log_config(logger, {
        "source":          source,
        "enable_defog":    enable_defog,
        "enable_routing":  enable_routing,
        "save_video":      save_video,
        "dashboard":       show_dashboard,
        "device":          str(device),
    })

    # ---- Load models ----
    log_section(logger, "Loading models")
    aodnet     = load_aodnet(device) if enable_defog else None
    yolo_model = load_yolo()
    classifier = HazardClassifier(device)

    # ---- Dashboard ----
    dash = Dashboard() if show_dashboard else None

    # ---- Output video writers ----
    # Frame size = side-by-side + badge + timeline strip (computed after first frame)
    writer_with    = None
    writer_without = None

    # ---- Input ----
    fps_counter   = FPSCounter()
    frame_gen     = _folder_frames(INPUT_FOLDER) if source == "folder" else None
    cap           = _open_capture(source) if source != "folder" else None

    prev_hazard       = None
    badge_flash_left  = 0
    hazard_history:   list[str] = []
    frame_idx         = 0

    log_section(logger, "Pipeline running — press Q to quit")

    try:
        while True:
            # ---- Read frame ----
            if source == "folder":
                try:
                    frame = next(frame_gen)
                except StopIteration:
                    logger.info("Folder exhausted — pipeline complete.")
                    break
            else:
                ret, frame = cap.read()
                if not ret:
                    if source == "video":
                        logger.info("Video ended.")
                        break
                    continue   # camera: keep trying

            # ---- Classify hazard ----
            if enable_defog and enable_routing:
                hazard, conf, method = classifier.classify(frame)
            else:
                hazard, conf, method = "fog", 1.0, "disabled"

            hazard_history.append(hazard)

            # Flash badge on hazard transition
            if hazard != prev_hazard:
                badge_flash_left = 12
                prev_hazard = hazard
            flash = badge_flash_left > 0
            if badge_flash_left > 0:
                badge_flash_left -= 1

            # ---- Restore frame ----
            t_aod_ms = 0.0
            if enable_defog and aodnet is not None:
                restored, t_aod_ms = _restore(
                    frame, hazard, enable_routing,
                    aodnet, device, classifier.last_confidences,
                )
            else:
                restored = frame.copy()

            # ---- YOLO on restored ----
            dets_restored, t_yolo_ms = run_inference(yolo_model, restored)

            # ---- YOLO on raw (for without_clearsight video) ----
            dets_raw, _ = run_inference(yolo_model, frame)

            # ---- FPS ----
            fps = fps_counter.tick()

            # ---- Build display frame ----
            display = build_display_frame(
                original=frame,
                restored=restored,
                detections=dets_restored,
                hazard=hazard,
                confidence=conf,
                method=method,
                fps=fps,
                aod_ms=t_aod_ms,
                yolo_ms=t_yolo_ms,
                hazard_history=hazard_history,
                flash=flash,
            )

            # ---- Init writers on first frame (now we know the output size) ----
            if save_video and writer_with is None:
                h, w = display.shape[:2]
                writer_with    = _open_writer(OUTPUT_WITH_CLEARSIGHT,    w, h, OUTPUT_FPS)
                # Raw-side video: same size as one panel
                ph = DISPLAY_HEIGHT
                pw = DISPLAY_WIDTH // 2
                writer_without = _open_writer(OUTPUT_WITHOUT_CLEARSIGHT, pw, ph, OUTPUT_FPS)
                logger.info(f"Writing output videos ({w}×{h})")

            # ---- Write output videos ----
            if save_video and writer_with and writer_with.isOpened():
                writer_with.write(display)
            if save_video and writer_without and writer_without.isOpened():
                raw_annotated = draw_detections(frame, dets_raw)
                raw_annotated = draw_stats_overlay(
                    raw_annotated, fps, 0.0, t_yolo_ms,
                    len(dets_raw), average_confidence(dets_raw),
                )
                from utils import resize_frame
                raw_annotated = resize_frame(raw_annotated, DISPLAY_WIDTH // 2, DISPLAY_HEIGHT)
                writer_without.write(raw_annotated)

            # ---- Update dashboard ----
            if dash:
                dash.update(dets_restored, hazard, conf)
                if frame_idx % DASHBOARD_UPDATE_INTERVAL == 0:
                    dash_frame = dash.render()
                    cv2.imshow("ClearSight Dashboard", dash_frame)

            # ---- Display ----
            cv2.imshow(WINDOW_NAME, display)

            frame_idx += 1

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                logger.info("User quit.")
                break

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")

    finally:
        if cap is not None:
            cap.release()
        if writer_with is not None:
            writer_with.release()
        if writer_without is not None:
            writer_without.release()
        cv2.destroyAllWindows()

        if save_video:
            logger.info(f"Videos saved:\n  {OUTPUT_WITH_CLEARSIGHT}"
                        f"\n  {OUTPUT_WITHOUT_CLEARSIGHT}")

        log_section(logger, f"Pipeline done — {frame_idx} frames processed")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    args = _parse_args()
    run(args)
