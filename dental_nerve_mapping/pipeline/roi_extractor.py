import cv2
import numpy as np
from pathlib import Path
from typing import Tuple


class ROIExtractor:
    """
    Extracts the mandibular Region of Interest (ROI)
    from a panoramic dental X-ray.

    This class is designed so that the ROI detection
    method can be improved later without changing the
    rest of the inference pipeline.
    """

    def __init__(self, output_size: Tuple[int, int] = (512, 512)):
        self.output_size = output_size

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Basic preprocessing.
        """

        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        image = cv2.equalizeHist(image)

        image = cv2.GaussianBlur(image, (5, 5), 0)

        return image

    def detect_mandible(self, image: np.ndarray):
        """
        Placeholder function.

        Currently returns the lower 45% of the image.

        Later this function will use AI or anatomical
        detection instead of a fixed crop.
        """

        h, w = image.shape

        y1 = int(h * 0.55)
        y2 = h

        x1 = 0
        x2 = w

        return x1, y1, x2, y2

    def crop_roi(self, image: np.ndarray) -> np.ndarray:

        x1, y1, x2, y2 = self.detect_mandible(image)

        roi = image[y1:y2, x1:x2]

        roi = cv2.resize(
            roi,
            self.output_size,
            interpolation=cv2.INTER_AREA,
        )

        return roi

    def save_roi(self, roi: np.ndarray, output_path: str):

        Path(output_path).parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        cv2.imwrite(output_path, roi)