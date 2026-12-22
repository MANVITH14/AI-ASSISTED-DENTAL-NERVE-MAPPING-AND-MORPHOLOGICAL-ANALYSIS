"""
centerline_generator.py

Production centerline generator.
"""

import cv2
import numpy as np
from skimage.morphology import skeletonize


def generate_centerline(
    mask: np.ndarray,
    output_path: str | None = None,
):
    """
    Generate a 1-pixel-wide centerline from a binary mask.

    Parameters
    ----------
    mask : np.ndarray
        Binary mask.

    output_path : str | None
        Optional PNG output.

    Returns
    -------
    np.ndarray
        Centerline image.
    """

    binary = mask > 0

    centerline = skeletonize(binary)

    centerline = (
        centerline.astype(np.uint8)
        * 255
    )

    if output_path:

        cv2.imwrite(
            output_path,
            centerline,
        )

    return centerline