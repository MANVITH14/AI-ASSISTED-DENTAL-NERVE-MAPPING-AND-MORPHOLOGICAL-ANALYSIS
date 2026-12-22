import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
from scipy import spatial, interpolate, ndimage
from enum import Enum


@dataclass
class NervePathMetrics:
    path_id: int
    nerve_type: str
    length_pixels: float
    length_mm: float
    tortuosity: float
    arc_chord_ratio: float
    mean_curvature: float
    max_curvature: float
    std_curvature: float
    max_curvature_point: Tuple[int, int]
    mean_bending_angle: float
    std_bending_angle: float
    endpoint_distance: float
    fractal_dimension: float
    entry_angle_deg: float
    exit_angle_deg: float
    max_deviation_angle: float
    curvature_profile: np.ndarray
    curvature_points: np.ndarray
    bending_angles: np.ndarray
    spatial_relationships: Dict[str, float]
    principal_direction: float
    confidence_score: float


@dataclass
class BilateralSymmetryMetrics:
    left_path: np.ndarray
    right_path: np.ndarray
    length_asymmetry_pct: float
    tortuosity_similarity: float
    curvature_correlation: float
    symmetry_score: float
    mirrored_landmark_distances: Dict[str, float]


@dataclass
class BundleMetrics:
    paths: List[NervePathMetrics]
    bilateral: Optional[BilateralSymmetryMetrics]
    total_nerve_length_mm: float
    mean_tortuosity: float
    mean_confidence: float


class MorphologicalAnalyzer:
    def __init__(self, pixel_spacing_mm: float = 0.1,
                 curvature_window: int = 5,
                 fractal_dim_samples: int = 100,
                 symmetry_tolerance: float = 0.15):
        self.pixel_spacing_mm = pixel_spacing_mm
        self.curvature_window = curvature_window
        self.fractal_dim_samples = fractal_dim_samples
        self.symmetry_tolerance = symmetry_tolerance

    def analyze(self, nerve_paths: List[np.ndarray],
                landmarks: Optional[Dict[str, np.ndarray]] = None,
                nerve_type: str = "inferior_alveolar") -> List[NervePathMetrics]:
        results = []
        for idx, path in enumerate(nerve_paths):
            if len(path) < 3:
                continue
            path = self._smooth_path(path, sigma=1.5)
            metrics = self._compute_single_path_metrics(idx, path,
                                                         nerve_type, landmarks)
            results.append(metrics)
        return results

    def _compute_single_path_metrics(self, idx: int, path: np.ndarray,
                                      nerve_type: str,
                                      landmarks: Optional[Dict]) -> NervePathMetrics:
        length_px = self._path_length(path)
        length_mm = length_px * self.pixel_spacing_mm

        chord = np.linalg.norm(path[-1] - path[0])
        tortuosity = length_px / (chord + 1e-10)
        arc_chord = tortuosity

        curv_profile = self._compute_curvature(path)
        mean_curv = float(np.mean(curv_profile))
        max_curv = float(np.max(curv_profile))
        std_curv = float(np.std(curv_profile))
        max_idx = int(np.argmax(curv_profile))
        max_pt = (int(path[max_idx, 0]), int(path[max_idx, 1]))

        bending = self._compute_bending_angles(path)
        mean_bend = float(np.mean(bending)) if len(bending) > 0 else 0.0
        std_bend = float(np.std(bending)) if len(bending) > 0 else 0.0

        entry_angle = self._compute_entry_angle(path)
        exit_angle = self._compute_exit_angle(path)
        max_dev_angle = self._compute_max_deviation_angle(path)

        fractal_dim = self._compute_fractal_dimension(path)
        principal_dir = self._compute_principal_direction(path)

        spatial_relations = {}
        if landmarks:
            spatial_relations = self._compute_spatial_relationships(path, landmarks)

        conf = self._compute_path_confidence(path, landmarks)

        return NervePathMetrics(
            path_id=idx,
            nerve_type=nerve_type,
            length_pixels=length_px,
            length_mm=length_mm,
            tortuosity=tortuosity,
            arc_chord_ratio=arc_chord,
            mean_curvature=mean_curv,
            max_curvature=max_curv,
            std_curvature=std_curv,
            max_curvature_point=max_pt,
            mean_bending_angle=mean_bend,
            std_bending_angle=std_bend,
            endpoint_distance=chord,
            fractal_dimension=fractal_dim,
            entry_angle_deg=entry_angle,
            exit_angle_deg=exit_angle,
            max_deviation_angle=max_dev_angle,
            curvature_profile=curv_profile,
            curvature_points=path,
            bending_angles=bending,
            spatial_relationships=spatial_relations,
            principal_direction=principal_dir,
            confidence_score=conf,
        )

    def analyze_bilateral(self, left_paths: List[np.ndarray],
                           right_paths: List[np.ndarray],
                           landmarks: Dict[str, np.ndarray]) -> Optional[BilateralSymmetryMetrics]:
        if not left_paths or not right_paths:
            return None

        left = left_paths[0] if len(left_paths) > 0 else None
        right = right_paths[0] if len(right_paths) > 0 else None
        if left is None or right is None or len(left) < 5 or len(right) < 5:
            return None

        l_len = self._path_length(left)
        r_len = self._path_length(right)
        asym = abs(l_len - r_len) / (max(l_len, r_len) + 1e-10) * 100

        l_tort = l_len / (np.linalg.norm(left[-1] - left[0]) + 1e-10)
        r_tort = r_len / (np.linalg.norm(right[-1] - right[0]) + 1e-10)
        tort_sim = 1 - abs(l_tort - r_tort) / (max(l_tort, r_tort) + 1e-10)

        l_curv = self._compute_curvature(left)
        r_curv = self._compute_curvature(right)
        min_len = min(len(l_curv), len(r_curv))
        if min_len > 3:
            curv_corr = float(np.corrcoef(l_curv[:min_len], r_curv[:min_len])[0, 1])
        else:
            curv_corr = 0.0

        sym_score = (1 - asym / 100) * 0.4 + tort_sim * 0.3 + abs(curv_corr) * 0.3
        sym_score = max(0, min(1, sym_score))

        mirrored_dists = {}
        if landmarks:
            left_names = {k: v for k, v in landmarks.items() if "_left" in k}
            right_names = {k: v for k, v in landmarks.items() if "_right" in k}

            for l_name, l_pt in left_names.items():
                r_name = l_name.replace("_left", "_right")
                if r_name in right_names:
                    r_pt = right_names[r_name]
                    tree = spatial.cKDTree(left)
                    d1, _ = tree.query(r_pt.astype(float))
                    tree = spatial.cKDTree(right)
                    d2, _ = tree.query(l_pt.astype(float))
                    mirrored_dists[l_name] = float((d1 + d2) / 2)

        return BilateralSymmetryMetrics(
            left_path=left,
            right_path=right,
            length_asymmetry_pct=asym,
            tortuosity_similarity=tort_sim,
            curvature_correlation=curv_corr,
            symmetry_score=sym_score,
            mirrored_landmark_distances=mirrored_dists,
        )

    def bundle(self, metrics_list: List[NervePathMetrics],
                left_paths: List[np.ndarray] = None,
                right_paths: List[np.ndarray] = None,
                landmarks: Dict[str, np.ndarray] = None) -> BundleMetrics:
        bilateral = None
        if left_paths and right_paths:
            bilateral = self.analyze_bilateral(left_paths, right_paths, landmarks)

        total_length = sum(m.length_mm for m in metrics_list)
        mean_tort = np.mean([m.tortuosity for m in metrics_list]) if metrics_list else 0.0
        mean_conf = np.mean([m.confidence_score for m in metrics_list]) if metrics_list else 0.0

        return BundleMetrics(
            paths=metrics_list,
            bilateral=bilateral,
            total_nerve_length_mm=total_length,
            mean_tortuosity=float(mean_tort),
            mean_confidence=float(mean_conf),
        )

    def compute_analyze_tortuosity(self, path: np.ndarray) -> dict:
        length = self._path_length(path)
        chord = np.linalg.norm(path[-1] - path[0])
        arc_chord = length / (chord + 1e-10)

        angles = self._compute_bending_angles(path)
        sum_angles = float(np.sum(angles)) if len(angles) > 0 else 0.0
        dist_factor = 1.0 + sum_angles / (len(angles) + 1e-10) if len(angles) > 0 else 1.0

        curv = self._compute_curvature(path)
        inflections = 0
        for i in range(1, len(curv) - 1):
            if curv[i - 1] > 0 and curv[i + 1] > 0 and \
               curv[i] < min(curv[i - 1], curv[i + 1]):
                inflections += 1

        tort_index = arc_chord * (1 + sum_angles / (chord + 1e-10))

        return {
            "arc_chord_ratio": arc_chord,
            "distance_factor": dist_factor,
            "sum_of_angles_rad": sum_angles,
            "inflection_count": inflections,
            "tortuosity_index": tort_index,
        }

    def _smooth_path(self, path: np.ndarray, sigma: float = 1.5) -> np.ndarray:
        if len(path) < 4:
            return path
        p = path.copy().astype(float)
        p[:, 0] = ndimage.gaussian_filter1d(p[:, 0], sigma)
        p[:, 1] = ndimage.gaussian_filter1d(p[:, 1], sigma)
        return p

    def _path_length(self, path: np.ndarray) -> float:
        d = np.diff(path, axis=0)
        return float(np.sum(np.sqrt(np.sum(d ** 2, axis=1))))

    def _compute_curvature(self, path: np.ndarray) -> np.ndarray:
        n = len(path)
        curv = np.zeros(n)
        if n < 5:
            return curv
        half = self.curvature_window // 2
        for i in range(half, n - half):
            pts = path[i - half:i + half + 1]
            v1 = pts[half] - pts[0]
            v2 = pts[-1] - pts[half]
            n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if n1 > 1e-8 and n2 > 1e-8:
                ca = np.dot(v1, v2) / (n1 * n2)
                curv[i] = np.arccos(np.clip(ca, -1.0, 1.0)) / ((n1 + n2) / 2 + 1e-10)
        return curv

    def _compute_bending_angles(self, path: np.ndarray) -> np.ndarray:
        if len(path) < 3:
            return np.array([])
        v = np.diff(path, axis=0)
        angles = []
        for i in range(len(v) - 1):
            n1, n2 = np.linalg.norm(v[i]), np.linalg.norm(v[i + 1])
            if n1 > 1e-8 and n2 > 1e-8:
                ca = np.dot(v[i], v[i + 1]) / (n1 * n2)
                angles.append(np.arccos(np.clip(ca, -1.0, 1.0)))
        return np.array(angles)

    def _compute_entry_angle(self, path: np.ndarray, n: int = 5) -> float:
        if len(path) < n + 1:
            return 0.0
        v = path[n] - path[0]
        return float(np.degrees(np.arctan2(abs(v[1]), abs(v[0]) + 1e-10)))

    def _compute_exit_angle(self, path: np.ndarray, n: int = 5) -> float:
        if len(path) < n + 1:
            return 0.0
        v = path[-1] - path[-1 - n]
        return float(np.degrees(np.arctan2(abs(v[1]), abs(v[0]) + 1e-10)))

    def _compute_max_deviation_angle(self, path: np.ndarray) -> float:
        if len(path) < 3:
            return 0.0
        baseline = path[-1] - path[0]
        bn = np.linalg.norm(baseline)
        if bn < 1e-8:
            return 0.0
        max_angle = 0.0
        for pt in path[1:-1]:
            v = pt - path[0]
            cross = baseline[0] * v[1] - baseline[1] * v[0]
            dot = float(np.dot(baseline, v))
            angle = abs(
                np.degrees(
                    np.arctan2(abs(cross), dot + 1e-10)
                )
            )
            if angle > max_angle:
                max_angle = angle
        return max_angle

    def _compute_fractal_dimension(self, path: np.ndarray) -> float:
        if len(path) < 5:
            return 1.0
        x_min, x_max = path[:, 0].min(), path[:, 0].max()
        y_min, y_max = path[:, 1].min(), path[:, 1].max()
        max_box = max(x_max - x_min, y_max - y_min)
        if max_box < 2:
            return 1.0
        scales = np.logspace(0, np.log10(max_box / 2),
                              min(self.fractal_dim_samples, 50))
        counts = []
        for scale in scales:
            s = max(scale, 1)
            xs = np.arange(x_min, x_max + s, s)
            ys = np.arange(y_min, y_max + s, s)
            if len(xs) < 2 or len(ys) < 2:
                continue
            H, _, _ = np.histogram2d(path[:, 0], path[:, 1],
                                      bins=[len(xs) - 1, len(ys) - 1])
            nz = np.sum(H > 0)
            if nz > 0:
                counts.append(nz)
        if len(counts) < 3:
            return 1.0
        scales = scales[:len(counts)]
        coeffs = np.polyfit(np.log(scales), np.log(counts), 1)
        return float(-coeffs[0])

    def _compute_principal_direction(self, path: np.ndarray) -> float:
        """
        Compute the principal direction of the nerve path using PCA.

        Returns
        -------
        float
            Principal direction angle in radians.
        """

        if len(path) < 2:
            return 0.0

        cov = np.cov(path.T)

        # Covariance matrix is symmetric.
        evals, evecs = np.linalg.eigh(cov)

        ax = np.real(
            evecs[:, np.argmax(evals)]
        ).astype(np.float64)

        return float(
            np.arctan2(
                ax[1],
                ax[0],
            )
        )

    def _compute_spatial_relationships(self, path: np.ndarray,
                                         landmarks: Dict) -> Dict[str, float]:
        rel = {}
        tree = spatial.cKDTree(path)
        for name, lm in landmarks.items():
            pt = lm[:2].astype(float) if hasattr(lm, "__len__") else lm
            d, _ = tree.query(pt)
            rel[f"distance_to_{name}"] = float(d)
        if rel:
            vals = list(rel.values())
            rel["min_landmark_distance"] = min(vals)
            rel["max_landmark_distance"] = max(vals)
            rel["mean_landmark_distance"] = float(np.mean(vals))
        return rel

    def _compute_path_confidence(self, path: np.ndarray,
                                   landmarks: Optional[Dict]) -> float:
        score = 1.0
        if len(path) < 5:
            score *= 0.3
        elif len(path) < 10:
            score *= 0.6
        score *= min(1.0, len(path) / 50)
        if landmarks:
            tree = spatial.cKDTree(path)
            for name, lm in landmarks.items():
                pt = lm[:2].astype(float)
                d, _ = tree.query(pt)
                if d < 10:
                    score *= 1.0
                elif d < 30:
                    score *= 0.9
                else:
                    score *= 0.8
        curv = self._compute_curvature(path)
        if len(curv) > 0:
            sudden = np.sum(np.abs(np.diff(curv)) > 0.5)
            score *= max(0.5, 1 - sudden * 0.05)
        return round(max(0.0, min(1.0, score)), 4)
