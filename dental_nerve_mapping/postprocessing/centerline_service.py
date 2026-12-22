"""
centerline_service.py

Production wrapper for centerline generation.
Uses the verified skeletonization algorithm.
"""

from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize


def generate_centerline(
    mask: np.ndarray,
    output_path: str | None = None,
):
    """
    Generate centerline from binary mask.

    Parameters
    ----------
    mask : np.ndarray

    output_path : optional png

    Returns
    -------
    np.ndarray
    """

    binary = mask > 0

    centerline = skeletonize(binary)

    centerline = (centerline.astype(np.uint8) * 255)

    if output_path:

        output = Path(output_path)

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        cv2.imwrite(
            str(output),
            centerline,
        )

    return centerline