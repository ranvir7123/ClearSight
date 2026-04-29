from __future__ import annotations
"""
benchmark.py — Quantitative evaluation of the ClearSight pipeline.

Three modes (run directly or imported by main.py):

    python benchmark.py              — 3-way comparison: raw vs DCP vs AOD-Net
    python benchmark.py --stress     — Stress test at increasing hazard intensity
    python benchmark.py --psnr       — PSNR/SSIM on test set (needs clean refs)

Results are written to logs/benchmark.csv and plots to training_graphs/.
"""

import os
import glob
import csv
import argparse
import time
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from config import (
    TEST_HAZY_DIR, TEST_CLEAN_DIR,
    AODNET_WEIGHTS, YOLO_WEIGHTS,
    BENCHMARK_LOG, TRAINING_GRAPHS_DIR,
    STRESS_TEST_STEPS, STRESS_TEST_CLASSES,
    LOGS_DIR, HAZARD_CLASSES,
)
from preprocessing import load_aodnet, dehaze_frame
from dcp import dehaze_frame_dcp
from inference import load_yolo, run_inference, average_confidence, detections_by_class
from enhancement import synthesise_fog, synthesise_rain, synthesise_snow
from metrics import psnr, ssim, ciede2000, niqe, fade, evaluate_all
from logger import get_logger, log_section

logger = get_logger()

# =============================================================================
# PSNR / SSIM HELPERS — delegated to metrics.py
# =============================================================================

compute_psnr = psnr
compute_ssim  = ssim


# =============================================================================
# 3-WAY DETECTION COMPARISON
# =============================================================================

def run_detection_benchmark(
    hazy_dir: str,
    aodnet,
    yolo_model,
    device: torch.device,
    max_images: int = 200,
) -> dict:
    """Compare YOLO detection quality: raw vs DCP vs AOD-Net on real foggy images.

    For each image runs YOLO on three versions:
        - raw hazy input
        - DCP-dehazed
        - AOD-Net-dehazed

    Args:
        hazy_dir:   Directory of hazy test images (RTTS or similar).
        aodnet:     Loaded AODNet model.
        yolo_model: Loaded YOLO model.
        device:     torch.device.
        max_images: Cap on number of images to process (speed vs. accuracy).

    Returns:
        Dict with keys "raw", "dcp", "aodnet" each containing a sub-dict:
            det_counts (list[int]), avg_confs (list[float]),
            per_class (dict[str, int]).
    """
    exts = ("*.png", "*.jpg", "*.jpeg")
    paths = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(hazy_dir, ext)))
    paths = sorted(paths)[:max_images]

    if not paths:
        raise RuntimeError(f"No images found in {hazy_dir}")

    results = {
        "raw":    {"det_counts": [], "avg_confs": [], "per_class": {}},
        "dcp":    {"det_counts": [], "avg_confs": [], "per_class": {}},
        "aodnet": {"det_counts": [], "avg_confs": [], "per_class": {}},
    }

    for img_path in tqdm(paths, desc="Benchmarking"):
        frame = cv2.imread(img_path)
        if frame is None:
            continue

        dcp_frame = dehaze_frame_dcp(frame)
        aod_frame = dehaze_frame(aodnet, frame, device)

        for key, f in [("raw", frame), ("dcp", dcp_frame), ("aodnet", aod_frame)]:
            dets, _ = run_inference(yolo_model, f)
            results[key]["det_counts"].append(len(dets))
            results[key]["avg_confs"].append(average_confidence(dets))
            for label, group in detections_by_class(dets).items():
                results[key]["per_class"][label] = (
                    results[key]["per_class"].get(label, 0) + len(group)
                )

    return results


def _save_detection_results(results: dict) -> None:
    """Write the 3-way detection comparison to CSV and a bar chart.

    Args:
        results: Dict returned by run_detection_benchmark().
    """
    os.makedirs(LOGS_DIR, exist_ok=True)
    os.makedirs(TRAINING_GRAPHS_DIR, exist_ok=True)

    with open(BENCHMARK_LOG, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Method", "Avg Detections/Frame",
                         "Avg Confidence", "Total Detections"])
        for method, data in results.items():
            avg_det  = float(np.mean(data["det_counts"])) if data["det_counts"] else 0
            avg_conf = float(np.mean(data["avg_confs"])) if data["avg_confs"] else 0
            total    = sum(data["det_counts"])
            writer.writerow([method, f"{avg_det:.2f}", f"{avg_conf:.3f}", total])
            logger.info(
                f"[{method:6s}] avg_dets={avg_det:.2f}  "
                f"avg_conf={avg_conf:.3f}  total={total}"
            )

    # Bar chart
    methods      = list(results.keys())
    avg_dets     = [np.mean(results[m]["det_counts"]) for m in methods]
    avg_confs    = [np.mean(results[m]["avg_confs"])  for m in methods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    colors = ["#e74c3c", "#3498db", "#2ecc71"]

    ax1.bar(methods, avg_dets, color=colors)
    ax1.set_title("Avg Detections per Frame")
    ax1.set_ylabel("Detections")

    ax2.bar(methods, avg_confs, color=colors)
    ax2.set_title("Avg Detection Confidence")
    ax2.set_ylabel("Confidence")
    ax2.set_ylim(0, 1)

    plt.tight_layout()
    out = os.path.join(TRAINING_GRAPHS_DIR, "detection_benchmark.png")
    plt.savefig(out, dpi=130)
    plt.close()
    logger.info(f"Benchmark chart → {out}")

    # Per-class breakdown
    _save_per_class_breakdown(results)


def _save_per_class_breakdown(results: dict) -> None:
    """Save a grouped bar chart showing per-COCO-class detection improvement.

    Args:
        results: Dict returned by run_detection_benchmark().
    """
    all_classes = set()
    for data in results.values():
        all_classes.update(data["per_class"].keys())
    all_classes = sorted(all_classes)

    if not all_classes:
        return

    x     = np.arange(len(all_classes))
    width = 0.25
    methods = list(results.keys())
    colors  = ["#e74c3c", "#3498db", "#2ecc71"]

    fig, ax = plt.subplots(figsize=(max(10, len(all_classes) * 1.5), 5))
    for i, (method, color) in enumerate(zip(methods, colors)):
        counts = [results[method]["per_class"].get(cls, 0) for cls in all_classes]
        ax.bar(x + i * width, counts, width, label=method, color=color)

    ax.set_xticks(x + width)
    ax.set_xticklabels(all_classes, rotation=45, ha="right")
    ax.set_ylabel("Total Detections")
    ax.set_title("Per-Class Detection Breakdown: raw vs DCP vs AOD-Net")
    ax.legend()
    plt.tight_layout()
    out = os.path.join(TRAINING_GRAPHS_DIR, "per_class_breakdown.png")
    plt.savefig(out, dpi=130)
    plt.close()
    logger.info(f"Per-class chart → {out}")


# =============================================================================
# PSNR / SSIM BENCHMARK
# =============================================================================

def run_full_metrics_benchmark(
    hazy_dir: str,
    clean_dir: str,
    aodnet,
    device: torch.device,
    max_images: int = 100,
) -> None:
    """Compute all metrics for raw, DCP, AOD-Net, and FFA-Net (if available).

    Paired metrics (PSNR, SSIM, CIEDE2000) require clean references from ITS.
    No-reference metrics (NIQE, FADE) run on RTTS without clean refs.

    Args:
        hazy_dir:   Directory of hazy test images.
        clean_dir:  Directory of clean reference images (may not exist for RTTS).
        aodnet:     Loaded AODNet model.
        device:     torch.device.
        max_images: Number of images to evaluate.
    """
    from training import _pair_images

    has_refs = os.path.isdir(clean_dir)
    pairs = _pair_images(hazy_dir, clean_dir)[:max_images] if has_refs else []
    hazy_only = []
    if not has_refs or not pairs:
        exts = ("*.png", "*.jpg", "*.jpeg")
        for ext in exts:
            hazy_only.extend(glob.glob(os.path.join(hazy_dir, ext)))
        hazy_only = hazy_only[:max_images]

    ffa_model = None
    try:
        from ffa_net import load_ffa, dehaze_frame_ffa
        ffa_model = load_ffa(device)
        logger.info("FFA-Net included in metrics benchmark.")
    except FileNotFoundError:
        logger.info("FFA-Net weights not found — skipping FFA from metrics.")

    accum: dict[str, dict[str, list]] = {
        m: {"psnr": [], "ssim": [], "ciede2000": [], "niqe": [], "fade": []}
        for m in (["raw", "dcp", "aodnet"] + (["ffa"] if ffa_model else []))
    }

    sources = pairs if pairs else [(p, None) for p in hazy_only]
    for hazy_path, clean_path in tqdm(sources, desc="Full Metrics"):
        hazy = cv2.imread(hazy_path)
        if hazy is None:
            continue
        clean = cv2.imread(clean_path) if clean_path else None
        if clean is not None:
            clean = cv2.resize(clean, (hazy.shape[1], hazy.shape[0]))

        candidates = {
            "raw":    hazy,
            "dcp":    dehaze_frame_dcp(hazy),
            "aodnet": dehaze_frame(aodnet, hazy, device),
        }
        if ffa_model:
            candidates["ffa"] = dehaze_frame_ffa(ffa_model, hazy, device)

        for name, img in candidates.items():
            m = evaluate_all(img, clean)
            for k, v in m.items():
                accum[name][k].append(v)

    header = f"{'Method':<10} {'PSNR':>8} {'SSIM':>7} {'CIEDE':>8} {'NIQE':>8} {'FADE':>8}"
    logger.info("\n" + header)
    logger.info("-" * len(header))
    for method, data in accum.items():
        def avg(k): return f"{np.mean(v):.3f}" if (v := data[k]) else "  N/A "
        logger.info(
            f"{method:<10} {avg('psnr'):>8} {avg('ssim'):>7} "
            f"{avg('ciede2000'):>8} {avg('niqe'):>8} {avg('fade'):>8}"
        )

    _save_metrics_radar(accum)


def _save_metrics_radar(accum: dict) -> None:
    """Save a radar/spider chart comparing all methods across all metrics."""
    metric_keys = ["psnr", "ssim", "niqe", "fade"]
    methods = list(accum.keys())
    angles = np.linspace(0, 2 * np.pi, len(metric_keys), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]

    for (method, data), color in zip(accum.items(), colors):
        vals = []
        for k in metric_keys:
            v = data.get(k, [])
            vals.append(float(np.mean(v)) if v else 0.0)
        vals_norm = [v / max(abs(v), 1e-6) for v in vals]
        vals_norm += vals_norm[:1]
        ax.plot(angles, vals_norm, "o-", linewidth=1.5, color=color, label=method)
        ax.fill(angles, vals_norm, alpha=0.1, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_keys)
    ax.set_title("Multi-Metric Comparison", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    out = os.path.join(TRAINING_GRAPHS_DIR, "metrics_radar.png")
    plt.savefig(out, dpi=130)
    plt.close()
    logger.info(f"Radar chart → {out}")


run_psnr_benchmark = run_full_metrics_benchmark


# =============================================================================
# STRESS TEST
# =============================================================================

def run_stress_test(
    hazy_dir: str,
    aodnet,
    yolo_model,
    device: torch.device,
    n_images: int = 30,
) -> None:
    """Plot YOLO detection count vs. synthesised hazard intensity (0 → 1).

    For each hazard class in STRESS_TEST_CLASSES and each intensity step,
    synthesises the hazard on clean-looking frames, runs AOD-Net, then YOLO,
    and records detection count. Shows how robustness degrades without
    ClearSight and holds up with it.

    Args:
        hazy_dir:   Source images to apply synthetic hazard on top of.
        aodnet:     Loaded AODNet model.
        yolo_model: Loaded YOLO model.
        device:     torch.device.
        n_images:   Number of frames to average per intensity level.
    """
    exts = ("*.png", "*.jpg", "*.jpeg")
    paths = []
    for ext in exts:
        paths.extend(glob.glob(os.path.join(hazy_dir, ext)))
    paths = paths[:n_images]
    if not paths:
        logger.error(f"No images found for stress test in {hazy_dir}")
        return

    intensities = [i / STRESS_TEST_STEPS for i in range(STRESS_TEST_STEPS + 1)]
    synthesisers = {
        "fog":  synthesise_fog,
        "rain": synthesise_rain,
        "snow": synthesise_snow,
    }

    fig, axes = plt.subplots(1, len(STRESS_TEST_CLASSES),
                              figsize=(5 * len(STRESS_TEST_CLASSES), 4),
                              sharey=True)
    if len(STRESS_TEST_CLASSES) == 1:
        axes = [axes]

    for ax, hazard_cls in zip(axes, STRESS_TEST_CLASSES):
        synth = synthesisers.get(hazard_cls)
        if synth is None:
            continue

        raw_counts, cs_counts = [], []
        for intensity in tqdm(intensities, desc=f"Stress [{hazard_cls}]"):
            r_total, cs_total = 0, 0
            for p in paths:
                frame = cv2.imread(p)
                if frame is None:
                    continue
                degraded = synth(frame, intensity)

                # Raw YOLO on degraded
                dets_raw, _ = run_inference(yolo_model, degraded)
                r_total += len(dets_raw)

                # ClearSight: AOD-Net then YOLO
                restored = dehaze_frame(aodnet, degraded, device)
                dets_cs, _ = run_inference(yolo_model, restored)
                cs_total += len(dets_cs)

            raw_counts.append(r_total / len(paths))
            cs_counts.append(cs_total / len(paths))

        ax.plot(intensities, raw_counts, "r--o", label="Raw YOLO",  markersize=4)
        ax.plot(intensities, cs_counts,  "g-o",  label="ClearSight", markersize=4)
        ax.set_title(f"Stress: {hazard_cls}")
        ax.set_xlabel("Hazard Intensity")
        ax.set_ylabel("Avg Detections / Frame")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle("ClearSight Robustness Under Increasing Hazard Intensity")
    plt.tight_layout()
    out = os.path.join(TRAINING_GRAPHS_DIR, "stress_test.png")
    plt.savefig(out, dpi=130)
    plt.close()
    logger.info(f"Stress test chart → {out}")


# =============================================================================
# ENTRY POINT
# =============================================================================

def main() -> None:
    """Parse command-line flags and run the selected benchmark mode."""
    parser = argparse.ArgumentParser(description="ClearSight Benchmark")
    parser.add_argument("--stress", action="store_true",
                        help="Run stress test at increasing hazard intensity.")
    parser.add_argument("--psnr", action="store_true",
                        help="Run PSNR/SSIM evaluation on test set.")
    parser.add_argument("--max", type=int, default=200,
                        help="Max images to evaluate (default 200).")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log_section(logger, "Loading models")
    aodnet     = load_aodnet(device)
    yolo_model = load_yolo()

    if args.psnr:
        log_section(logger, "PSNR / SSIM Benchmark")
        run_psnr_benchmark(TEST_HAZY_DIR, TEST_CLEAN_DIR,
                           aodnet, device, args.max)

    elif args.stress:
        log_section(logger, "Stress Test")
        run_stress_test(TEST_HAZY_DIR, aodnet, yolo_model, device)

    else:
        log_section(logger, "3-Way Detection Benchmark")
        results = run_detection_benchmark(
            TEST_HAZY_DIR, aodnet, yolo_model, device, args.max
        )
        _save_detection_results(results)


if __name__ == "__main__":
    main()
