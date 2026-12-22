import numpy as np
from scipy import ndimage, interpolate
from skimage.morphology import skeletonize, remove_small_objects
from sklearn.cluster import DBSCAN
from typing import List, Tuple, Optional


def extract_centerline(segmentation: np.ndarray,
                        min_branch_length: int = 10) -> List[np.ndarray]:
    binary = (segmentation > 0.5).astype(np.uint8)
    skeleton = skeletonize(binary)
    skeleton = remove_small_objects(skeleton.astype(bool),
                                     min_size=min_branch_length)
    coords = np.column_stack(np.where(skeleton > 0))
    if len(coords) < min_branch_length:
        return []

    if len(coords) > 3:
        clustering = DBSCAN(eps=5, min_samples=3).fit(coords)
        labels = clustering.labels_
    else:
        labels = np.zeros(len(coords), dtype=int)

    paths = []
    for label in set(labels):
        if label == -1:
            continue
        cluster = coords[labels == label]
        if len(cluster) < min_branch_length:
            continue
        path = _sort_path_points(cluster)
        paths.append(path)

    return paths


def _sort_path_points(points: np.ndarray) -> np.ndarray:
    if len(points) < 2:
        return points
    from scipy.spatial.distance import pdist, squareform
    try:
        dist = squareform(pdist(points))
    except ValueError:
        return points
    n = len(points)
    visited = [False] * n
    start = np.argmin(points[:, 0] + points[:, 1])
    path = [start]
    visited[start] = True
    for _ in range(n - 1):
        last = path[-1]
        best = None
        best_d = float("inf")
        for i in range(n):
            if not visited[i] and dist[last, i] < best_d:
                best_d = dist[last, i]
                best = i
        if best is None:
            break
        path.append(best)
        visited[best] = True
    return points[path]


def smooth_path(path: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    if len(path) < 4:
        return path
    smoothed = path.copy().astype(float)
    smoothed[:, 0] = ndimage.gaussian_filter1d(smoothed[:, 0], sigma)
    smoothed[:, 1] = ndimage.gaussian_filter1d(smoothed[:, 1], sigma)
    return smoothed


def resample_path(path: np.ndarray, num_points: int = 200) -> np.ndarray:
    if len(path) < 2:
        return path
    cum_dist = np.zeros(len(path))
    for i in range(1, len(path)):
        cum_dist[i] = cum_dist[i - 1] + np.linalg.norm(path[i] - path[i - 1])
    if cum_dist[-1] < 1e-8:
        return path
    t = np.linspace(0, cum_dist[-1], num_points)
    x = np.interp(t, cum_dist, path[:, 0])
    y = np.interp(t, cum_dist, path[:, 1])
    return np.column_stack([x, y])


def prune_branches(paths: List[np.ndarray],
                    min_length: int = 10) -> List[np.ndarray]:
    return [p for p in paths if len(p) >= min_length]


def fit_spline(path: np.ndarray,
               smoothing: float = 0.0) -> Optional[interpolate.UnivariateSpline]:
    if len(path) < 4:
        return None
    t = np.linspace(0, 1, len(path))
    try:
        sx = interpolate.UnivariateSpline(t, path[:, 0], s=smoothing)
        sy = interpolate.UnivariateSpline(t, path[:, 1], s=smoothing)
        return sx, sy
    except Exception:
        return None


def extract_roi(image: np.ndarray,
                 landmarks: dict,
                 margin: int = 30) -> Tuple[np.ndarray, tuple]:
    landmark_points = []
    for name, pt in landmarks.items():
        if "canal" in name.lower() or "foramen" in name.lower():
            landmark_points.append(pt)

    if not landmark_points:
        return image, (0, 0, image.shape[1], image.shape[0])

    pts = np.array(landmark_points)
    x_min = max(0, int(pts[:, 0].min()) - margin)
    x_max = min(image.shape[1], int(pts[:, 0].max()) + margin)
    y_min = max(0, int(pts[:, 1].min()) - margin)
    y_max = min(image.shape[0], int(pts[:, 1].max()) + margin)

    return image[y_min:y_max, x_min:x_max], (x_min, y_min, x_max, y_max)


def compute_path_length_mm(path: np.ndarray,
                             pixel_spacing: float = 0.1) -> float:
    diffs = np.diff(path, axis=0)
    length_px = float(np.sum(np.sqrt(np.sum(diffs ** 2, axis=1))))
    return length_px * pixel_spacing


def local_curvature(path: np.ndarray,
                     window: int = 5) -> np.ndarray:
    n = len(path)
    curvature = np.zeros(n)
    if n < window + 2:
        return curvature
    half = window // 2
    for i in range(half, n - half):
        pts = path[i - half:i + half + 1]
        v1 = pts[half] - pts[0]
        v2 = pts[-1] - pts[half]
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 > 1e-8 and n2 > 1e-8:
            cos_a = np.dot(v1, v2) / (n1 * n2)
            cos_a = np.clip(cos_a, -1.0, 1.0)
            curvature[i] = np.arccos(cos_a) / ((n1 + n2) / 2 + 1e-10)
    return curvature


def compute_centerline_metrics(path: np.ndarray,
                                pixel_spacing: float = 0.1) -> dict:
    if len(path) < 3:
        return {}

    length_mm = compute_path_length_mm(path, pixel_spacing)
    chord = np.linalg.norm(path[-1] - path[0])
    tortuosity = (length_mm / pixel_spacing) / (chord + 1e-10)

    curv = local_curvature(path)
    mean_curv = float(np.mean(curv))
    max_curv = float(np.max(curv))

    entry_angle = _compute_entry_angle(path)
    exit_angle = _compute_exit_angle(path)

    return {
        "length_mm": length_mm,
        "tortuosity": tortuosity,
        "mean_curvature": mean_curv,
        "max_curvature": max_curv,
        "max_curvature_idx": int(np.argmax(curv)),
        "entry_angle_deg": entry_angle,
        "exit_angle_deg": exit_angle,
    }


def _compute_entry_angle(path: np.ndarray, n: int = 5) -> float:
    if len(path) < n + 1:
        return 0.0
    v = path[n] - path[0]
    return float(np.degrees(np.arctan2(abs(v[1]), abs(v[0]) + 1e-10)))


def _compute_exit_angle(path: np.ndarray, n: int = 5) -> float:
    if len(path) < n + 1:
        return 0.0
    v = path[-1] - path[-1 - n]
    return float(np.degrees(np.arctan2(abs(v[1]), abs(v[0]) + 1e-10)))
