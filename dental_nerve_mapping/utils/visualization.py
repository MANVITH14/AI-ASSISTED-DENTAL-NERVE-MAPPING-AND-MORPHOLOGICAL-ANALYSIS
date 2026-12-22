import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from pathlib import Path
from scipy import spatial
from typing import Optional, List, Dict, Tuple

from ..analysis.morphological import NervePathMetrics, BundleMetrics


class DentalVisualizer:
    def __init__(self, figsize: Tuple[int, int] = (18, 12), dpi: int = 150):
        self.figsize = figsize
        self.dpi = dpi
        self.colors = {
            "lm_high": "#00FF00", "lm_low": "#FF4444",
            "nerve": "#00BFFF", "centerline": "#FFD700",
            "bg": "#1a1a2e", "text": "#FFFFFF",
        }

    def plot_overview(self, image: np.ndarray,
                       landmarks: Dict[str, np.ndarray],
                       landmark_confidence: Dict[str, float],
                       nerve_paths: List[np.ndarray],
                       nerve_types: List[str],
                       segmentation: Optional[np.ndarray] = None,
                       morphological_metrics: Optional[List[NervePathMetrics]] = None,
                       bundle_metrics: Optional[BundleMetrics] = None,
                       save_path: Optional[str] = None) -> Optional[np.ndarray]:
        fig, axes = plt.subplots(2, 3, figsize=self.figsize)
        fig.suptitle("Dental Nerve Mapping - Comprehensive Analysis",
                      fontsize=16, fontweight="bold", color="white")
        for ax in axes.flat:
            ax.set_facecolor(self.colors["bg"])
        fig.patch.set_facecolor(self.colors["bg"])

        self._plot_landmarks(axes[0, 0], image, landmarks,
                              landmark_confidence)
        self._plot_nerve_overlay(axes[0, 1], image, nerve_paths,
                                  nerve_types)
        self._plot_curvature_colormap(axes[0, 2], image, nerve_paths)
        self._plot_segmentation(axes[1, 0], image, segmentation)
        self._plot_tortuosity(axes[1, 1], morphological_metrics)
        self._plot_metrics_summary(axes[1, 2], morphological_metrics,
                                    bundle_metrics)

        plt.tight_layout()
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=self.dpi, bbox_inches="tight",
                        facecolor=fig.get_facecolor())
            plt.close()
            return None
        fig.canvas.draw()
        img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        plt.close()
        return img

    def _plot_landmarks(self, ax, image: np.ndarray,
                         landmarks: Dict,
                         confidence: Dict[str, float]):
        if len(image.shape) == 2:
            ax.imshow(image, cmap="gray")
        else:
            ax.imshow(image)
        ax.set_title("Anatomical Landmarks", color="white", fontsize=10)

        for name, coord in landmarks.items():
            conf = confidence.get(name, 0.0)
            c = self.colors["lm_high"] if conf > 0.7 else self.colors["lm_low"]
            ax.add_patch(Circle(coord, radius=3, color=c, fill=True, alpha=0.8))
            short = name.replace("_", "\n").replace("left", "L").replace("right", "R")
            ax.annotate(short, coord, xytext=(3, 3),
                         textcoords="offset points",
                         fontsize=4.5, color="white",
                         bbox=dict(boxstyle="round,pad=0.1",
                                    facecolor="black", alpha=0.5))
        ax.axis("off")

    def _plot_nerve_overlay(self, ax, image, nerve_paths, nerve_types):
        if len(image.shape) == 2:
            ax.imshow(image, cmap="gray", alpha=0.6)
        else:
            ax.imshow(image, alpha=0.6)
        ax.set_title("Nerve Pathways", color="white", fontsize=10)

        colors = plt.cm.tab10(np.linspace(0, 1, max(len(nerve_paths), 1)))
        for i, path in enumerate(nerve_paths):
            if len(path) < 2:
                continue
            c = colors[i % 10]
            ax.plot(path[:, 1], path[:, 0], color=c, linewidth=1.5, alpha=0.8)
            if i < len(nerve_types):
                mid = len(path) // 2
                ax.text(path[mid, 1], path[mid, 0], nerve_types[i][:15],
                        fontsize=5, color="white",
                        bbox=dict(boxstyle="round", facecolor="black", alpha=0.4))
        ax.axis("off")

    def _plot_curvature_colormap(self, ax, image, nerve_paths):
        if len(image.shape) == 2:
            ax.imshow(image, cmap="gray", alpha=0.4)
        else:
            ax.imshow(image, alpha=0.4)
        ax.set_title("Curvature Heat Map", color="white", fontsize=10)

        for path in nerve_paths:
            if len(path) < 5:
                continue
            path = np.array(path)
            curv = self._compute_curvature(path)
            norm = (curv - curv.min()) / (curv.max() - curv.min() + 1e-10)
            cmap = plt.cm.plasma
            for i in range(len(path) - 1):
                ax.plot([path[i, 1], path[i + 1, 1]],
                        [path[i, 0], path[i + 1, 0]],
                        color=cmap(norm[i]), linewidth=2, alpha=0.8)
        ax.axis("off")

    def _plot_segmentation(self, ax, image, segmentation):
        if segmentation is not None:
            ax.imshow(segmentation, cmap="hot", alpha=0.7)
            ax.set_title("Canal Segmentation", color="white", fontsize=10)
        else:
            if len(image.shape) == 2:
                ax.imshow(image, cmap="gray")
            else:
                ax.imshow(image)
            ax.set_title("Canal Segmentation (N/A)", color="gray", fontsize=10)
        ax.axis("off")

    def _plot_tortuosity(self, ax, metrics: Optional[List[NervePathMetrics]]):
        ax.set_title("Tortuosity Analysis", color="white", fontsize=10)
        if not metrics:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    color="white", transform=ax.transAxes)
            return
        torts = [m.tortuosity for m in metrics]
        labels = [f"{m.nerve_type[:10]}" for m in metrics]

        bars = ax.bar(range(len(torts)), torts,
                      color=["#FF6347" if t > 2.0 else "#00CED1"
                              for t in torts])
        ax.axhline(2.0, color="red", ls="--", alpha=0.5,
                    label="High tortuosity")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=6, color="white")
        ax.tick_params(colors="white")
        ax.legend(fontsize=6)

    def _plot_metrics_summary(self, ax,
                                metrics: Optional[List[NervePathMetrics]],
                                bundle: Optional[BundleMetrics]):
        ax.axis("off")
        ax.set_title("Summary", color="white", fontsize=10)

        lines = []
        if metrics:
            total_len = sum(m.length_mm for m in metrics)
            lines.append(f"Total Nerve Length: {total_len:.1f} mm")
            lines.append(f"Paths Detected: {len(metrics)}")
            lines.append(f"Mean Tortuosity: "
                          f"{np.mean([m.tortuosity for m in metrics]):.3f}")
            lines.append(f"Mean Confidence: "
                          f"{np.mean([m.confidence_score for m in metrics]):.2f}")

        if bundle and bundle.bilateral:
            b = bundle.bilateral
            lines.append(f"")
            lines.append(f"Bilateral Symmetry:")
            lines.append(f"  Score: {b.symmetry_score:.3f}")
            lines.append(f"  Length Asymmetry: {b.length_asymmetry_pct:.1f}%")
            lines.append(f"  Curvature Corr: {b.curvature_correlation:.3f}")

        if lines:
            ax.text(0.05, 0.95, "\n".join(lines),
                     transform=ax.transAxes, fontsize=8,
                     color="white", verticalalignment="top",
                     fontfamily="monospace",
                     bbox=dict(boxstyle="round", facecolor="black",
                                alpha=0.6))

    @staticmethod
    def _compute_curvature(path: np.ndarray, window: int = 5) -> np.ndarray:
        n = len(path)
        curv = np.zeros(n)
        if n < window + 1:
            return curv
        half = window // 2
        for i in range(half, n - half):
            pts = path[i - half:i + half + 1]
            v1 = pts[half] - pts[0]
            v2 = pts[-1] - pts[half]
            n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if n1 > 1e-8 and n2 > 1e-8:
                ca = np.dot(v1, v2) / (n1 * n2)
                curv[i] = np.arccos(np.clip(ca, -1.0, 1.0)) / ((n1 + n2) / 2 + 1e-10)
        return curv
