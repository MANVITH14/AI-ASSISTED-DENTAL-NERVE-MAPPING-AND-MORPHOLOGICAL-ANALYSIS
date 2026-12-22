"""
pipeline_debug.py

Reproduces the EXACT production pipeline (DentalAnalyzer.analyze)
to observe where the tooth mask becomes empty.

Does NOT modify any project files.
"""

import cv2
import numpy as np

from dental_nerve_mapping.inference.predictor import Predictor
from dental_nerve_mapping.postprocessing.extractor import extract_mask
from dental_nerve_mapping.postprocessing.mask_builder import build_combined_mask

MODEL = "models/best.pt"
IMAGE = (
    "data/new_dataset/YOLO/YOLO/test/images/"
    "cropped_ANOKH-VIRDI_2023-10-20154743_1_png.rf.9e018d37496c04bec471a864c4518401.jpg"
)

predictor = Predictor(MODEL)
prediction = predictor.predict(IMAGE)

print("=== Direct extract_mask class 11 ===")
m = extract_mask(prediction, IMAGE, class_id=11)
print("pixels:", cv2.countNonZero(m))

print("=== build_combined_mask (exact production call) ===")
combined = build_combined_mask(
    prediction,
    IMAGE,
    class_ids=[11, 15, 30, 10, 8],
    output_path="output/pipeline/tooth_mask.png",
)
print("combined pixels:", cv2.countNonZero(combined))
