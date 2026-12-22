import json
import csv
import logging
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from io import BytesIO

logger = logging.getLogger(__name__)


@dataclass
class ClinicalReport:
    patient_id: str = "unknown"
    image_path: str = ""
    image_dimensions: tuple = (0, 0)
    landmarks: Dict[str, dict] = None
    nerve_paths: List[dict] = None
    morphological_metrics: List[dict] = None
    bilateral_symmetry: Optional[dict] = None
    morphological_summary: dict = None
    clinical_findings: List[str] = None
    processing_time_ms: float = 0.0
    confidence_scores: Dict[str, float] = None


class ReportGenerator:
    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_all(self, report: ClinicalReport, base_name: str = "report"):
        self._save_json(report, base_name)
        self._save_csv(report, base_name)
        self._save_pdf(report, base_name)
        logger.info(f"Reports saved to {self.output_dir}/{base_name}.*")

    def _save_json(self, report: ClinicalReport, base_name: str):
        data = self._to_dict(report)
        path = self.output_dir / f"{base_name}.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=self._json_default)
        logger.info(f"JSON: {path}")

    def _save_csv(self, report: ClinicalReport, base_name: str):
        path = self.output_dir / f"{base_name}_metrics.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "nerve_type", "length_mm", "tortuosity",
                "arc_chord_ratio", "mean_curvature", "max_curvature",
                "entry_angle_deg", "exit_angle_deg",
                "max_deviation_angle_deg", "fractal_dimension",
                "principal_direction", "confidence", "endpoint_distance_px"
            ])
            for m in (report.morphological_metrics or []):
                writer.writerow([
                    m.get("nerve_type", ""),
                    round(m.get("length_mm", 0), 3),
                    round(m.get("tortuosity", 0), 4),
                    round(m.get("arc_chord_ratio", 0), 4),
                    round(m.get("mean_curvature", 0), 6),
                    round(m.get("max_curvature", 0), 6),
                    round(m.get("entry_angle_deg", 0), 2),
                    round(m.get("exit_angle_deg", 0), 2),
                    round(m.get("max_deviation_angle", 0), 2),
                    round(m.get("fractal_dimension", 0), 4),
                    round(m.get("principal_direction", 0), 4),
                    round(m.get("confidence_score", 0), 4),
                    round(m.get("endpoint_distance", 0), 2),
                ])

            if report.bilateral_symmetry:
                writer.writerow([])
                writer.writerow(["--- BILATERAL SYMMETRY ---"])
                b = report.bilateral_symmetry
                writer.writerow(["length_asymmetry_pct",
                                  round(b.get("length_asymmetry_pct", 0), 2)])
                writer.writerow(["tortuosity_similarity",
                                  round(b.get("tortuosity_similarity", 0), 4)])
                writer.writerow(["curvature_correlation",
                                  round(b.get("curvature_correlation", 0), 4)])
                writer.writerow(["symmetry_score",
                                  round(b.get("symmetry_score", 0), 4)])

        logger.info(f"CSV: {path}")

    def _save_pdf(self, report: ClinicalReport, base_name: str):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from matplotlib.backends.backend_pdf import PdfPages

            path = self.output_dir / f"{base_name}.pdf"
            with PdfPages(str(path)) as pdf:
                self._render_cover_page(pdf, report)
                self._render_landmarks_page(pdf, report)
                self._render_metrics_page(pdf, report)
                self._render_summary_page(pdf, report)
            logger.info(f"PDF: {path}")
        except Exception as e:
            logger.warning(f"PDF generation failed (matplotlib may lack PDF backend): {e}")

    def _render_cover_page(self, pdf, report: ClinicalReport):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis("off")
        ax.set_facecolor("#1a1a2e")

        props = dict(boxstyle="round", facecolor="white", alpha=0.1)
        ax.text(0.5, 0.85, "Dental Nerve Mapping\n& Morphological Analysis",
                ha="center", fontsize=24, fontweight="bold", color="white",
                transform=ax.transAxes)
        ax.text(0.5, 0.65, f"Patient: {report.patient_id}",
                ha="center", fontsize=14, color="#ccc", transform=ax.transAxes)
        ax.text(0.5, 0.60, f"Image: {Path(report.image_path).name}",
                ha="center", fontsize=12, color="#aaa", transform=ax.transAxes)

        summary = report.morphological_summary or {}
        lines = [
            f"Nerve Paths Detected: {len(report.nerve_paths or [])}",
            f"Total Nerve Length: {summary.get('total_nerve_length_mm', 0):.1f} mm",
            f"Mean Tortuosity: {summary.get('mean_tortuosity', 0):.3f}",
            f"Mean Confidence: {summary.get('mean_confidence', 0):.2f}",
            f"Processing Time: {report.processing_time_ms:.0f} ms",
        ]
        for i, line in enumerate(lines):
            ax.text(0.5, 0.50 - i * 0.04, line, ha="center", fontsize=11,
                    color="#ddd", transform=ax.transAxes,
                    bbox=props)

        findings = report.clinical_findings or []
        if findings:
            ax.text(0.5, 0.30, "Clinical Findings:", ha="center",
                    fontsize=13, fontweight="bold", color="#FFD700",
                    transform=ax.transAxes)
            for i, f_text in enumerate(findings[:5]):
                ax.text(0.5, 0.26 - i * 0.035, f"\u2022 {f_text[:80]}",
                        ha="center", fontsize=9, color="#ff9999",
                        transform=ax.transAxes)

        pdf.savefig(fig, facecolor=fig.get_facecolor())
        plt.close()

    def _render_landmarks_page(self, pdf, report: ClinicalReport):
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 11))
        fig.suptitle("Detected Anatomical Landmarks & Nerve Paths",
                      fontsize=14, fontweight="bold")

        for ax in axes:
            ax.set_facecolor("#1a1a2e")
            ax.axis("off")

        if report.landmarks:
            ax = axes[0]
            ax.set_title("Landmark Coordinates", fontsize=11, color="white")
            lms = list(report.landmarks.items())
            n_lms = len(lms)
            for i, (name, info) in enumerate(lms[:20]):
                coord = info.get("coordinates", info) if isinstance(info, dict) else info
                conf = info.get("confidence", 1.0) if isinstance(info, dict) else 1.0
                ax.text(0.05, 0.95 - i * 0.045,
                        f"{i+1}. {name}: ({float(coord[0]):.1f}, {float(coord[1]):.1f})"
                        f" [conf: {conf:.2f}]",
                        fontsize=7, color="#ccc", transform=ax.transAxes)

        if report.nerve_paths:
            ax = axes[1]
            ax.set_title("Nerve Path Summary", fontsize=11, color="white")
            for i, np_info in enumerate(report.nerve_paths[:8]):
                ntype = np_info.get("nerve_type", "unknown")
                length = np_info.get("length_mm", 0)
                tort = np_info.get("tortuosity", 0)
                ax.text(0.05, 0.95 - i * 0.055,
                        f"{i+1}. {ntype}\n"
                        f"   Length: {length:.1f} mm\n"
                        f"   Tortuosity: {tort:.3f}",
                        fontsize=7, color="#aaddff", transform=ax.transAxes,
                        bbox=dict(boxstyle="round", facecolor="black", alpha=0.4))

        pdf.savefig(fig, facecolor="#1a1a2e")
        plt.close()

    def _render_metrics_page(self, pdf, report: ClinicalReport):
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(8.5, 11))
        fig.suptitle("Morphological Analysis Details",
                      fontsize=14, fontweight="bold")
        for ax in axes.flat:
            ax.set_facecolor("#1a1a2e")

        metrics_list = report.morphological_metrics or []

        if metrics_list:
            lengths = [m.get("length_mm", 0) for m in metrics_list]
            torts = [m.get("tortuosity", 0) for m in metrics_list]
            curvatures = [m.get("mean_curvature", 0) for m in metrics_list]

            axes[0, 0].bar(range(len(lengths)), lengths,
                           color="#00CED1")
            axes[0, 0].set_title("Nerve Lengths (mm)", color="white")
            axes[0, 0].tick_params(colors="white")

            axes[0, 1].bar(range(len(torts)), torts,
                           color="#FF6347" if any(t > 2 for t in torts)
                           else "#00CED1")
            axes[0, 1].axhline(2.0, color="red", ls="--", alpha=0.5)
            axes[0, 1].set_title("Tortuosity Index", color="white")
            axes[0, 1].tick_params(colors="white")

            axes[1, 0].bar(range(len(curvatures)), curvatures,
                           color="#9370DB")
            axes[1, 0].set_title("Mean Curvature", color="white")
            axes[1, 0].tick_params(colors="white")

            confs = [m.get("confidence_score", 0) for m in metrics_list]
            axes[1, 1].bar(range(len(confs)), confs, color="#FFD700")
            axes[1, 1].set_title("Path Confidence Score", color="white")
            axes[1, 1].set_ylim(0, 1)
            axes[1, 1].tick_params(colors="white")

        if report.bilateral_symmetry:
            b = report.bilateral_symmetry
            text = (f"Bilateral Symmetry:\n"
                    f"Length Asymmetry: {b.get('length_asymmetry_pct', 0):.1f}%\n"
                    f"Tortuosity Similarity: {b.get('tortuosity_similarity', 0):.3f}\n"
                    f"Curvature Correlation: {b.get('curvature_correlation', 0):.3f}\n"
                    f"Overall Symmetry Score: {b.get('symmetry_score', 0):.3f}")
            axes[1, 1].text(0.5, -0.3, text, transform=axes[1, 1].transAxes,
                             fontsize=8, color="#ccc", ha="center",
                             bbox=dict(boxstyle="round", facecolor="black",
                                        alpha=0.5))

        pdf.savefig(fig, facecolor="#1a1a2e")
        plt.close()

    def _render_summary_page(self, pdf, report: ClinicalReport):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis("off")
        ax.set_facecolor("#1a1a2e")

        ax.text(0.5, 0.95, "Morphological Summary",
                ha="center", fontsize=16, fontweight="bold", color="white",
                transform=ax.transAxes)

        summary = report.morphological_summary or {}
        metrics = report.morphological_metrics or []

        y = 0.88
        for key, val in summary.items():
            ax.text(0.5, y, f"{key}: {val}",
                    ha="center", fontsize=10, color="#ddd",
                    transform=ax.transAxes)
            y -= 0.035

        if metrics:
            ax.text(0.5, y - 0.02, "Detailed Path Metrics:",
                    ha="center", fontsize=11, fontweight="bold",
                    color="#FFD700", transform=ax.transAxes)
            y -= 0.06
            for m in metrics:
                text = (f"{m.get('nerve_type', 'path')}: "
                        f"L={m.get('length_mm', 0):.1f}mm, "
                        f"T={m.get('tortuosity', 0):.3f}, "
                        f"C={m.get('mean_curvature', 0):.5f}, "
                        f"Entry={m.get('entry_angle_deg', 0):.1f}\xb0, "
                        f"Conf={m.get('confidence_score', 0):.2f}")
                ax.text(0.1, y, text, fontsize=8, color="#aaddff",
                        transform=ax.transAxes)
                y -= 0.035

        findings = report.clinical_findings or []
        if findings:
            y = max(y - 0.05, 0.05)
            ax.text(0.5, y, "Clinical Findings & Recommendations:",
                    ha="center", fontsize=11, fontweight="bold",
                    color="#FF6347", transform=ax.transAxes)
            y -= 0.04
            for f_text in findings:
                ax.text(0.1, y, f"\u2022 {f_text}",
                        fontsize=8, color="#ff9999",
                        transform=ax.transAxes)
                y -= 0.03

        pdf.savefig(fig, facecolor="#1a1a2e")
        plt.close()

    def _to_dict(self, report: ClinicalReport) -> dict:
        return {
            "patient_id": report.patient_id,
            "image": report.image_path,
            "image_dimensions": list(report.image_dimensions),
            "processing_time_ms": report.processing_time_ms,
            "landmarks": {
                name: {
                    "coordinates": (info.get("coordinates", info)
                                    if isinstance(info, dict) else list(info)),
                    "confidence": info.get("confidence", 1.0)
                    if isinstance(info, dict) else 1.0,
                }
                for name, info in (report.landmarks or {}).items()
            },
            "nerve_paths": report.nerve_paths or [],
            "morphological_metrics": report.morphological_metrics or [],
            "bilateral_symmetry": (report.bilateral_symmetry
                                    if report.bilateral_symmetry else {}),
            "morphological_summary": report.morphological_summary or {},
            "clinical_findings": report.clinical_findings or [],
            "confidence_scores": report.confidence_scores or {},
        }

    @staticmethod
    def _json_default(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return str(obj)
