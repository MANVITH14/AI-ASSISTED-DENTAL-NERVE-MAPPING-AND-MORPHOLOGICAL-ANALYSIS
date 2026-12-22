import torch
import numpy as np
import cv2
import time
import logging
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Union
from dataclasses import dataclass, field

from ..data.preprocessing import DentalXRayPreprocessor
from ..models.landmark_detector import HRNetLandmarkDetector
from ..models.nerve_tracer import AttentionUNet
from ..analysis.centerline import (
    extract_centerline, smooth_path, resample_path,
    prune_branches, extract_roi, compute_centerline_metrics
)
from ..analysis.morphological import MorphologicalAnalyzer, NervePathMetrics, BundleMetrics
from ..analysis.report_generator import ReportGenerator, ClinicalReport
from ..utils.visualization import DentalVisualizer
from ..utils.device import auto_device

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    image_path: str
    image_shape: Tuple[int, int]
    landmarks: Dict[str, np.ndarray]
    landmark_confidence: Dict[str, float]
    landmark_heatmaps: Optional[np.ndarray] = None
    nerve_paths: List[np.ndarray] = field(default_factory=list)
    nerve_path_types: List[str] = field(default_factory=list)
    segmentation: Optional[np.ndarray] = None
    roi: Optional[Tuple[int, int, int, int]] = None
    morphological_metrics: List[NervePathMetrics] = field(default_factory=list)
    bundle_metrics: Optional[BundleMetrics] = None
    clinical_findings: List[str] = field(default_factory=list)
    processing_time_ms: float = 0.0


class DentalNerveMappingPipeline:
    def __init__(self,
                 landmark_model: Optional[HRNetLandmarkDetector] = None,
                 nerve_model: Optional[AttentionUNet] = None,
                 device: Optional[torch.device] = None,
                 target_size: Tuple[int, int] = (512, 512),
                 num_landmarks: int = 15,
                 landmark_names: List[str] = None,
                 pixel_spacing_mm: float = 0.1,
                 confidence_threshold: float = 0.5,
                 smooth_path_flag: bool = True,
                 smoothing_sigma: float = 2.0,
                 roi_margin: int = 30,
                 output_dir: str = "output"):
        self.device = device or auto_device()
        self.target_size = target_size
        self.num_landmarks = num_landmarks
        self.landmark_names = landmark_names or [
            "mental_foramen_left", "mental_foramen_right",
            "mandibular_canal_entry_left", "mandibular_canal_entry_right",
            "mandibular_canal_exit_left", "mandibular_canal_exit_right",
            "condyle_left", "condyle_right",
            "gonion_left", "gonion_right",
            "symphysis_menti",
            "coronoid_process_left", "coronoid_process_right",
            "maxillary_sinus_floor_left", "maxillary_sinus_floor_right",
        ]
        self.confidence_threshold = confidence_threshold
        self.smooth_path_flag = smooth_path_flag
        self.smoothing_sigma = smoothing_sigma
        self.roi_margin = roi_margin
        self.pixel_spacing_mm = pixel_spacing_mm
        self.output_dir = Path(output_dir)

        self.landmark_model = landmark_model
        self.nerve_model = nerve_model
        self.preprocessor = DentalXRayPreprocessor(target_size=target_size)
        self.analyzer = MorphologicalAnalyzer(
            pixel_spacing_mm=pixel_spacing_mm,
            symmetry_tolerance=0.15
        )
        self.visualizer = DentalVisualizer()
        self.report_generator = ReportGenerator(str(output_dir))

    def load_models(self, landmark_checkpoint: str,
                    nerve_checkpoint: str) -> None:
        self.landmark_model = HRNetLandmarkDetector(
            width=18, num_landmarks=self.num_landmarks
        )
        self.nerve_model = AttentionUNet(
            in_channels=3, out_channels=2,
            deep_supervision=False
        )

        if Path(landmark_checkpoint).exists():
            state = torch.load(landmark_checkpoint, map_location=self.device)
            self.landmark_model.load_state_dict(
                state.get("model_state_dict", state), strict=False
            )
            logger.info(f"Loaded landmark model from {landmark_checkpoint}")

        if nerve_checkpoint and Path(nerve_checkpoint).exists():
         state = torch.load(nerve_checkpoint, map_location=self.device)
        self.nerve_model.load_state_dict(
        state.get("model_state_dict", state), strict=False
    )
        logger.info(f"Loaded nerve model from {nerve_checkpoint}")

        self.landmark_model.to(self.device).eval()

        if nerve_checkpoint and Path(nerve_checkpoint).exists():
         self.nerve_model.to(self.device).eval()
        else:
          self.nerve_model = None

    def process_image(self, image_path: Union[str, Path]) -> PipelineResult:
        start = time.time()
        image_path = str(image_path)

        image = self._load_image(image_path)
        raw_h, raw_w = image.shape[:2]

        processed = self.preprocessor(image)

        landmarks_dict, confidence_dict, heatmaps = self._run_landmark_detection(
            processed, raw_w, raw_h
        )

        roi_img, roi_coords = extract_roi(
            image, landmarks_dict, margin=self.roi_margin
        )

        nerve_paths, segmentation = self._run_nerve_segmentation(
            processed, landmarks_dict, roi_coords
        )

        left_paths = []
        right_paths = []
        nerve_types = []
        for path in nerve_paths:
            if len(path) < 3:
                continue
            ntype = self._classify_nerve(path, landmarks_dict)
            nerve_types.append(ntype)
            if "left" in ntype:
                left_paths.append(path)
            elif "right" in ntype:
                right_paths.append(path)

        metrics_list = self.analyzer.analyze(
            nerve_paths, landmarks=landmarks_dict
        )

        bundle = self.analyzer.bundle(
            metrics_list, left_paths, right_paths, landmarks_dict
        )

        findings = self._generate_clinical_findings(metrics_list, bundle)

        elapsed = (time.time() - start) * 1000

        return PipelineResult(
            image_path=image_path,
            image_shape=(raw_h, raw_w),
            landmarks=landmarks_dict,
            landmark_confidence=confidence_dict,
            landmark_heatmaps=heatmaps,
            nerve_paths=nerve_paths,
            nerve_path_types=nerve_types,
            segmentation=segmentation,
            roi=roi_coords,
            morphological_metrics=metrics_list,
            bundle_metrics=bundle,
            clinical_findings=findings,
            processing_time_ms=elapsed,
        )

    def process_and_report(self, image_path: Union[str, Path],
                            patient_id: str = "unknown",
                            base_name: str = None) -> PipelineResult:
        result = self.process_image(image_path)
        print("=" * 60)
        print("LANDMARKS:")
        print(result.landmarks)

        print("\nCONFIDENCE:")
        print(result.landmark_confidence)
        print("=" * 60)
        base_name = base_name or Path(image_path).stem

        visualizer = DentalVisualizer()
        viz_path = self.output_dir / f"{base_name}_analysis.png"
        visualizer.plot_overview(
            image=self._load_image(image_path),
            landmarks=result.landmarks,
            landmark_confidence=result.landmark_confidence,
            nerve_paths=result.nerve_paths,
            nerve_types=result.nerve_path_types,
            segmentation=result.segmentation,
            morphological_metrics=result.morphological_metrics,
            bundle_metrics=result.bundle_metrics,
            save_path=str(viz_path),
        )
        logger.info(f"Visualization saved: {viz_path}")

        clinical_report = self._build_clinical_report(result, patient_id)
        self.report_generator.generate_all(clinical_report, base_name)

        return result

    def _load_image(self, path: str) -> np.ndarray:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Cannot load: {path}")
        return img

    def _run_landmark_detection(self, image: np.ndarray,
                                 orig_w: int, orig_h: int) -> tuple:
        if self.landmark_model is None:
            return {}, {}, None

        tensor = self._prepare_tensor(image).to(self.device)
        with torch.no_grad():
            out = self.landmark_model.predict_landmarks(
                tensor, confidence_threshold=self.confidence_threshold
            )

        landmarks_raw = out["landmarks"][0]
        confidence = out["confidence"][0]
        heatmaps = out["heatmaps"][0] if out["heatmaps"] is not None else None

        sx, sy = orig_w / self.target_size[0], orig_h / self.target_size[1]
        print("=" * 60)
        print("landmark_names:", self.landmark_names)
        print("landmarks_raw:", landmarks_raw)
        print("confidence:", confidence)
        print("Number of landmarks_raw:", len(landmarks_raw))
        print("=" * 60)
        landmarks_dict = {}
        conf_dict = {}
        for i, name in enumerate(self.landmark_names):
            if i < len(landmarks_raw) and landmarks_raw[i] is not None:
                x, y = landmarks_raw[i]
                landmarks_dict[name] = np.array([x * sx, y * sy])
                conf_dict[name] = float(confidence[i]) if i < len(confidence) else 0.0

        return landmarks_dict, conf_dict, heatmaps

    def _run_nerve_segmentation(self, image: np.ndarray,
                                  landmarks: Dict,
                                  roi: Tuple[int, int, int, int]) -> tuple:
        if self.nerve_model is None:
            return [], None

        tensor = self._prepare_tensor(image).to(self.device)
        with torch.no_grad():
            out = self.nerve_model.predict_segmentation(tensor)

        seg = out["nerve_probability"][0]

        paths = extract_centerline(seg, min_branch_length=10)
        paths = prune_branches(paths, min_length=10)

        if self.smooth_path_flag:
            paths = [smooth_path(p, sigma=self.smoothing_sigma) for p in paths]

        sx = orig_w = landmarks.get("image_width", image.shape[1])
        sy = orig_h = landmarks.get("image_height", image.shape[0])
        if roi:
            x0, y0, x1, y1 = roi
            scaling_x = (x1 - x0) / self.target_size[0] if x1 > x0 else 1
            scaling_y = (y1 - y0) / self.target_size[1] if y1 > y0 else 1
        else:
            scaling_x = image.shape[1] / self.target_size[0]
            scaling_y = image.shape[0] / self.target_size[1]

        for i in range(len(paths)):
            if len(paths[i]) > 0:
                path = paths[i].astype(float)
                path[:, 0] = path[:, 0] * scaling_y + (roi[1] if roi else 0)
                path[:, 1] = path[:, 1] * scaling_x + (roi[0] if roi else 0)
                paths[i] = path

        return paths, seg

    def _prepare_tensor(self, image: np.ndarray) -> torch.Tensor:
        h, w = self.target_size
        resized = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        normalized = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
        tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)
        tensor = tensor.repeat(1, 3, 1, 1)
        return tensor

    def _classify_nerve(self, path: np.ndarray,
                         landmarks: Dict[str, np.ndarray]) -> str:
        if not landmarks:
            return "unclassified"

        mid = path[len(path) // 2]
        dists = {}
        for name, pt in landmarks.items():
            dists[name] = np.linalg.norm(mid - pt.astype(float))

        if not dists:
            return "unclassified"

        closest = min(dists, key=dists.get)
        mapping = {
            "mental_foramen_left": "mental_nerve_left",
            "mental_foramen_right": "mental_nerve_right",
            "mandibular_canal_entry_left": "inferior_alveolar_nerve_left",
            "mandibular_canal_entry_right": "inferior_alveolar_nerve_right",
            "mandibular_canal_exit_left": "mandibular_canal_left",
            "mandibular_canal_exit_right": "mandibular_canal_right",
        }
        return mapping.get(closest, f"nerve_near_{closest}")

    def _generate_clinical_findings(self,
                                      metrics: List[NervePathMetrics],
                                      bundle: BundleMetrics) -> List[str]:
        findings = []

        for m in metrics:
            if m.tortuosity > 2.5:
                findings.append(
                    f"High tortuosity ({m.tortuosity:.2f}) in {m.nerve_type} "
                    f"- may indicate nerve displacement or pathosis"
                )
            if m.confidence_score < 0.4:
                findings.append(
                    f"Low confidence ({m.confidence_score:.2f}) in {m.nerve_type} "
                    f"- consider manual review"
                )
            if m.spatial_relationships.get("min_landmark_distance", 999) < 3.0:
                findings.append(
                    f"{m.nerve_type} within 3mm of critical landmark "
                    f"(min: {m.spatial_relationships['min_landmark_distance']:.1f}px) "
                    f"- surgical caution advised"
                )

        if bundle.bilateral:
            b = bundle.bilateral
            if b.length_asymmetry_pct > 20:
                findings.append(
                    f"Significant bilateral length asymmetry: "
                    f"{b.length_asymmetry_pct:.1f}%"
                )
            if b.symmetry_score < 0.5:
                findings.append(
                    f"Low bilateral symmetry score ({b.symmetry_score:.2f}) "
                    f"- suggests unilateral pathology"
                )

        if not findings:
            findings.append("No significant abnormalities detected")

        return findings

    def _build_clinical_report(self, result: PipelineResult,
                                 patient_id: str) -> ClinicalReport:
        metrics_dict = []
        for m in result.morphological_metrics:
            md = {
                "nerve_type": m.nerve_type,
                "length_mm": m.length_mm,
                "tortuosity": m.tortuosity,
                "arc_chord_ratio": m.arc_chord_ratio,
                "mean_curvature": m.mean_curvature,
                "max_curvature": m.max_curvature,
                "entry_angle_deg": m.entry_angle_deg,
                "exit_angle_deg": m.exit_angle_deg,
                "max_deviation_angle": m.max_deviation_angle,
                "fractal_dimension": m.fractal_dimension,
                "principal_direction": m.principal_direction,
                "endpoint_distance": m.endpoint_distance,
                "confidence_score": m.confidence_score,
            }
            metrics_dict.append(md)

        bilateral_dict = None
        if result.bundle_metrics and result.bundle_metrics.bilateral:
            b = result.bundle_metrics.bilateral
            bilateral_dict = {
                "length_asymmetry_pct": b.length_asymmetry_pct,
                "tortuosity_similarity": b.tortuosity_similarity,
                "curvature_correlation": b.curvature_correlation,
                "symmetry_score": b.symmetry_score,
                "mirrored_landmark_distances": b.mirrored_landmark_distances,
            }

        nerve_paths_list = []
        for i, (path, ntype) in enumerate(
            zip(result.nerve_paths, result.nerve_path_types)
        ):
            nerve_paths_list.append({
                "index": i,
                "nerve_type": ntype,
                "num_points": len(path),
                "path_coords": path.tolist() if hasattr(path, "tolist") else path,
            })

        summary = {
            "total_nerve_paths": len(result.nerve_paths),
            "total_nerve_length_mm":
                result.bundle_metrics.total_nerve_length_mm
                if result.bundle_metrics else 0,
            "mean_tortuosity":
                result.bundle_metrics.mean_tortuosity
                if result.bundle_metrics else 0,
            "mean_confidence":
                result.bundle_metrics.mean_confidence
                if result.bundle_metrics else 0,
        }

        return ClinicalReport(
            patient_id=patient_id,
            image_path=result.image_path,
            image_dimensions=result.image_shape,
            landmarks={
                name: {"coordinates": coord.tolist()
                       if hasattr(coord, "tolist") else coord,
                       "confidence": result.landmark_confidence.get(name, 0)}
                for name, coord in result.landmarks.items()
            },
            nerve_paths=nerve_paths_list,
            morphological_metrics=metrics_dict,
            bilateral_symmetry=bilateral_dict,
            morphological_summary=summary,
            clinical_findings=result.clinical_findings,
            processing_time_ms=result.processing_time_ms,
            confidence_scores=result.landmark_confidence,
        )
