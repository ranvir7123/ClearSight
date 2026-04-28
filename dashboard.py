"""
dashboard.py — Live metrics dashboard rendered as an OpenCV-compatible frame.

Uses matplotlib's non-interactive Agg backend to draw four plots:
    1. Detection count per frame (rolling line chart)
    2. Average confidence per frame (rolling line chart)
    3. Hazard distribution pie chart
    4. Hazard timeline colour strip

The Dashboard.render() method returns a BGR numpy array that can be shown
in a second cv2.imshow() window alongside the main pipeline window.
"""

from __future__ import annotations
from typing import Optional
import numpy as np
import matplotlib
matplotlib.use("Agg")   # Must be set before importing pyplot
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Patch

from config import HAZARD_CLASSES, HAZARD_COLORS, DASHBOARD_UPDATE_INTERVAL

# =============================================================================
# COLOUR HELPERS
# =============================================================================

def _bgr_to_mpl(bgr: tuple[int, int, int]) -> tuple[float, float, float]:
    """Convert an OpenCV BGR tuple to a matplotlib RGB float tuple."""
    return (bgr[2] / 255.0, bgr[1] / 255.0, bgr[0] / 255.0)


_MPL_COLORS = {cls: _bgr_to_mpl(HAZARD_COLORS[cls]) for cls in HAZARD_CLASSES}

# =============================================================================
# DASHBOARD CLASS
# =============================================================================

class Dashboard:
    """Maintains rolling metric history and renders them to a BGR numpy frame.

    Usage (in main loop)::

        dash = Dashboard()
        # every frame:
        dash.update(detections, hazard, confidence)
        if frame_idx % DASHBOARD_UPDATE_INTERVAL == 0:
            frame = dash.render()
            cv2.imshow("Dashboard", frame)
    """

    def __init__(self, history_len: int = 200, fig_size: tuple = (10, 6)):
        """Initialise data buffers and matplotlib figure.

        Args:
            history_len: Number of past frames to keep in the rolling charts.
            fig_size:    Matplotlib figure size in inches (width, height).
        """
        self._history_len = history_len
        self._det_counts:  list[int]   = []
        self._avg_confs:   list[float] = []
        self._hazard_hist: list[str]   = []
        self._hazard_totals: dict[str, int] = {c: 0 for c in HAZARD_CLASSES}

        self._fig = plt.figure(figsize=fig_size, facecolor="#1e1e2e")
        self._canvas = FigureCanvasAgg(self._fig)
        self._last_frame: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    def update(
        self,
        detections: list,
        hazard: str,
        confidence: float,
    ) -> None:
        """Append new frame data to all metric buffers.

        Args:
            detections: List of Detection objects for the current frame.
            hazard:     Classified hazard string.
            confidence: Classifier confidence for the current frame.
        """
        avg_conf = float(np.mean([d.confidence for d in detections])) if detections else 0.0
        self._det_counts.append(len(detections))
        self._avg_confs.append(avg_conf)
        self._hazard_hist.append(hazard)
        self._hazard_totals[hazard] = self._hazard_totals.get(hazard, 0) + 1

        # Trim to rolling window
        if len(self._det_counts) > self._history_len:
            self._det_counts.pop(0)
            self._avg_confs.pop(0)

    # ------------------------------------------------------------------
    def render(self) -> np.ndarray:
        """Draw all charts and return the dashboard as a BGR numpy array.

        Returns:
            BGR uint8 array of shape (H, W, 3) ready for cv2.imshow().
        """
        self._fig.clear()

        # Grid: 2 rows × 2 cols
        gs = self._fig.add_gridspec(2, 2, hspace=0.45, wspace=0.35,
                                     left=0.08, right=0.97,
                                     top=0.92, bottom=0.08)
        ax1 = self._fig.add_subplot(gs[0, 0])
        ax2 = self._fig.add_subplot(gs[0, 1])
        ax3 = self._fig.add_subplot(gs[1, 0])
        ax4 = self._fig.add_subplot(gs[1, 1])

        self._fig.suptitle("ClearSight Live Dashboard",
                            color="white", fontsize=13, fontweight="bold")

        for ax in (ax1, ax2, ax3, ax4):
            ax.set_facecolor("#2a2a3e")
            ax.tick_params(colors="white", labelsize=7)
            for spine in ax.spines.values():
                spine.set_edgecolor("#555")

        # ---- Plot 1: Detection count ----
        counts = self._det_counts
        ax1.plot(counts, color="#2ecc71", linewidth=1.2)
        ax1.fill_between(range(len(counts)), counts, alpha=0.25, color="#2ecc71")
        ax1.set_title("Detections / Frame", color="white", fontsize=9)
        ax1.set_ylabel("Count", color="white", fontsize=7)
        ax1.set_ylim(bottom=0)
        if counts:
            ax1.axhline(np.mean(counts), color="yellow", linewidth=0.8,
                        linestyle="--", label=f"avg {np.mean(counts):.1f}")
            ax1.legend(fontsize=6, labelcolor="white",
                       facecolor="#2a2a3e", edgecolor="#555")

        # ---- Plot 2: Avg confidence ----
        confs = self._avg_confs
        ax2.plot(confs, color="#3498db", linewidth=1.2)
        ax2.fill_between(range(len(confs)), confs, alpha=0.25, color="#3498db")
        ax2.set_title("Avg Confidence / Frame", color="white", fontsize=9)
        ax2.set_ylabel("Confidence", color="white", fontsize=7)
        ax2.set_ylim(0, 1)
        if confs:
            ax2.axhline(np.mean(confs), color="yellow", linewidth=0.8,
                        linestyle="--", label=f"avg {np.mean(confs):.2f}")
            ax2.legend(fontsize=6, labelcolor="white",
                       facecolor="#2a2a3e", edgecolor="#555")

        # ---- Plot 3: Hazard distribution pie ----
        present = {c: v for c, v in self._hazard_totals.items() if v > 0}
        if present:
            labels   = list(present.keys())
            sizes    = list(present.values())
            colors   = [_MPL_COLORS[c] for c in labels]
            wedges, texts, autotexts = ax3.pie(
                sizes, labels=labels, colors=colors,
                autopct="%1.0f%%", startangle=90,
                textprops={"color": "white", "fontsize": 7},
            )
            for at in autotexts:
                at.set_fontsize(6)
        ax3.set_title("Hazard Distribution", color="white", fontsize=9)

        # ---- Plot 4: Hazard timeline strip ----
        hist = self._hazard_hist[-self._history_len:]
        if hist:
            cls_to_idx = {c: i for i, c in enumerate(HAZARD_CLASSES)}
            strip_data = [[cls_to_idx.get(h, 0) for h in hist]]
            # Build custom colormap from HAZARD_COLORS
            cmap_colors = [_MPL_COLORS[c] for c in HAZARD_CLASSES]
            from matplotlib.colors import ListedColormap
            cmap = ListedColormap(cmap_colors)
            ax4.imshow(strip_data, aspect="auto", cmap=cmap,
                       vmin=0, vmax=len(HAZARD_CLASSES) - 1,
                       interpolation="nearest")
            ax4.set_yticks([])
            ax4.set_xlabel("Frame →", color="white", fontsize=7)
            # Legend patches
            patches = [Patch(color=_MPL_COLORS[c], label=c)
                       for c in HAZARD_CLASSES if self._hazard_totals.get(c, 0) > 0]
            ax4.legend(handles=patches, fontsize=5, labelcolor="white",
                       facecolor="#2a2a3e", edgecolor="#555",
                       loc="upper right", ncol=2)
        ax4.set_title("Hazard Timeline", color="white", fontsize=9)

        # ---- Render to numpy BGR ----
        self._canvas.draw()
        buf  = np.asarray(self._canvas.buffer_rgba())        # H × W × 4 RGBA
        bgr  = buf[:, :, [2, 1, 0]].copy()                  # RGBA → BGR, drop alpha
        self._last_frame = bgr
        return bgr

    # ------------------------------------------------------------------
    def get_last_frame(self) -> Optional[np.ndarray]:
        """Return the most recently rendered dashboard frame without redrawing.

        Returns:
            Last BGR frame or None if render() has not been called yet.
        """
        return self._last_frame
