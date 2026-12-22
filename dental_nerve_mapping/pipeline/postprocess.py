import cv2
import numpy as np


class NervePostProcessor:

    def __init__(self,
                 threshold=0.15,
                 min_area=150):

        self.threshold = threshold
        self.min_area = min_area

    def probability_to_mask(self, probability):

        mask = (probability > self.threshold).astype(np.uint8)

        return mask

    def remove_small_objects(self, mask):

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)

        cleaned = np.zeros_like(mask)

        for i in range(1, num_labels):

            area = stats[i, cv2.CC_STAT_AREA]

            if area >= self.min_area:

                cleaned[labels == i] = 1

        return cleaned

    def morphological_cleanup(self, mask):

        kernel = np.ones((5, 5), np.uint8)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        return mask

    def process(self, probability):

        mask = self.probability_to_mask(probability)

        mask = self.remove_small_objects(mask)

        mask = self.morphological_cleanup(mask)

        return mask