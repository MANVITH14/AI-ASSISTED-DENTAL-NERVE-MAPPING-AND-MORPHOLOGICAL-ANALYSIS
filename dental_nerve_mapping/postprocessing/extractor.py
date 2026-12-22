"""
extractor.py

Generic segmentation mask extractor.

Author: Dental Nerve Mapping Pipeline
"""

from pathlib import Path
import cv2
import numpy as np


def extract_mask(
    result,
    image_path: str,
    class_id: int,
    output_path: str | None = None,
):
    """
    Extracts a binary mask for a single YOLO class.

    Parameters
    ----------
    result : ultralytics.engine.results.Results
        Prediction result returned by Predictor.predict()

    image_path : str
        Original image path

    class_id : int
        Desired class ID

    output_path : str | None
        Optional output PNG

    Returns
    -------
    numpy.ndarray
        Binary mask (uint8)
    """

    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(image_path)

    height, width = image.shape[:2]

    binary = np.zeros((height, width), dtype=np.uint8)

    if result.masks is None:
        return binary

    for cls, mask in zip(result.boxes.cls, result.masks.data):

        if int(cls) != class_id:
            continue

        mask = mask.cpu().numpy()

        mask = cv2.resize(
            mask,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

        binary[mask > 0.5] = 255

    if output_path:

        Path(output_path).parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        cv2.imwrite(output_path, binary)

    return binary