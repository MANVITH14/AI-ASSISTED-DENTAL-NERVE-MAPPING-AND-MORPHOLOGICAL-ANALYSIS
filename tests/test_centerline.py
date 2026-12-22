from dental_nerve_mapping.inference.predictor import Predictor
from dental_nerve_mapping.postprocessing.extractor import extract_mask
from dental_nerve_mapping.postprocessing.centerline_generator import generate_centerline

import cv2

MODEL = "models/best.pt"

IMAGE = (
    "data/new_dataset/YOLO/YOLO/test/images/"
    "cropped_ANOKH-VIRDI_2023-10-20154743_1_png.rf.9e018d37496c04bec471a864c4518401.jpg"
)

predictor = Predictor(MODEL)

result = predictor.predict(IMAGE)

mask = extract_mask(
    result,
    IMAGE,
    class_id=5,
)

centerline = generate_centerline(
    mask,
    output_path="output/testing/centerline.png",
)

print("=" * 60)
print("Mask Pixels      :", cv2.countNonZero(mask))
print("Centerline Pixels:", cv2.countNonZero(centerline))
print("=" * 60)