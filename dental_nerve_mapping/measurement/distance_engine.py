import cv2
import numpy as np
from pathlib import Path


def _minimum_pair(points_a, points_b):
    """
    Compute the minimum Euclidean distance between two point sets.

    Parameters
    ----------
    points_a : np.ndarray
        (N, 2) array of (row, col) pixels.
    points_b : np.ndarray
        (M, 2) array of (row, col) pixels.

    Returns
    -------
    (minimum, point_a, point_b)
        A tuple ``(float, (row, col), (row, col))`` giving the minimum
        distance and the closest point from each set.
    """
    minimum = float("inf")
    best_a = None
    best_b = None

    for pa in points_a:
        d = np.linalg.norm(points_b - pa, axis=1)
        idx = int(np.argmin(d))
        if d[idx] < minimum:
            minimum = float(d[idx])
            best_a = tuple(int(v) for v in pa)
            best_b = tuple(int(v) for v in points_b[idx])

    return minimum, best_a, best_b


def measure_distance(
    canal_mask: np.ndarray,
    tooth_mask: np.ndarray,
    centerline: np.ndarray | None = None,
    output_path: str | None = None,
):
    """
    Compute the minimum distances between the impacted tooth mask and:

    * the mandibular **canal mask** (PRIMARY metric), and
    * the mandibular **centerline** (SECONDARY metric, when provided).

    Parameters
    ----------
    canal_mask : np.ndarray
        Binary mask of the mandibular canal (non-zero = canal).
    tooth_mask : np.ndarray
        Binary mask of the impacted tooth (non-zero = tooth).
    centerline : np.ndarray | None
        Optional binary mask of the canal centerline. When supplied the
        tooth-to-centerline distance is computed as a secondary metric.
    output_path : str | None
        Optional path where the distance visualization PNG is written.

    Returns
    -------
    dict
        A dictionary with the following keys:

        * ``distance_pixels`` — primary tooth-to-canal-mask distance.
        * ``closest_canal`` — nearest canal-mask pixel ``(row, col)``.
        * ``closest_tooth`` — nearest tooth-mask pixel ``(row, col)``.
        * ``tooth_centerline_distance_pixels`` — secondary distance to the
          centerline (``None`` if no centerline supplied).
        * ``closest_centerline`` — nearest centerline pixel ``(row, col)``
          (``None`` if no centerline supplied).
        * ``closest_tooth_centerline`` — nearest tooth pixel for the
          centerline comparison ``(row, col)``.
        * ``visualization`` — RGB ``np.uint8`` canvas with the tooth mask,
          canal centerline and the primary distance segment.
    """
    canal_points = np.column_stack(np.where(canal_mask > 0))
    tooth_points = np.column_stack(np.where(tooth_mask > 0))

    if len(canal_points) == 0:
        raise ValueError("Canal mask contains no pixels.")

    if len(tooth_points) == 0:
        raise ValueError("Tooth mask contains no pixels.")

    # ------------------------- Primary: tooth <-> canal mask -------------
    primary_distance, best_tooth, best_canal = _minimum_pair(
        tooth_points,
        canal_points,
    )

    # ------------------------- Secondary: tooth <-> centerline -----------
    secondary_distance = None
    best_centerline = None
    best_tooth_centerline = None

    if centerline is not None:
        centerline_points = np.column_stack(np.where(centerline > 0))
        if len(centerline_points) > 0:
            secondary_distance, best_tooth_centerline, best_centerline = (
                _minimum_pair(
                    tooth_points,
                    centerline_points,
                )
            )

    # ------------------------- Visualization ------------------------------
    canvas = np.zeros(
        (canal_mask.shape[0], canal_mask.shape[1], 3),
        dtype=np.uint8,
    )

    canvas[canal_mask > 0] = (255, 255, 255)
    canvas[tooth_mask > 0] = (0, 255, 0)

    if centerline is not None:
        canvas[centerline > 0] = (255, 255, 0)

    # Primary distance segment: nearest tooth -> nearest canal-mask point.
    cv2.line(
        canvas,
        (best_tooth[1], best_tooth[0]),
        (best_canal[1], best_canal[0]),
        (0, 0, 255),
        2,
    )

    # Nearest tooth point.
    cv2.circle(
        canvas,
        (best_tooth[1], best_tooth[0]),
        4,
        (0, 165, 255),
        -1,
    )

    # Nearest canal-mask point.
    cv2.circle(
        canvas,
        (best_canal[1], best_canal[0]),
        4,
        (255, 0, 255),
        -1,
    )

    if output_path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output), canvas)

    return {
        "distance_pixels": float(primary_distance),
        "closest_canal": tuple(best_canal),
        "closest_tooth": tuple(best_tooth),
        "tooth_centerline_distance_pixels": (
            float(secondary_distance)
            if secondary_distance is not None
            else None
        ),
        "closest_centerline": (
            tuple(best_centerline)
            if best_centerline is not None
            else None
        ),
        "closest_tooth_centerline": (
            tuple(best_tooth_centerline)
            if best_tooth_centerline is not None
            else None
        ),
        "visualization": canvas,
    }

