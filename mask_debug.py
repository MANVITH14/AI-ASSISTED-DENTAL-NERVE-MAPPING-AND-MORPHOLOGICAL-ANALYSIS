"""
mask_debug.py

Standalone diagnostic for the mask extraction pipeline.
Uses the SAME modules the production pipeline uses
(dental_nerve_mapping.inference.predictor.Predictor and
dental_nerve_mapping.postprocessing.extractor.extract_mask).

Does NOT modify any project files.
"""

import cv2
import numpy as np

from dental_nerve_mapping.inference.predictor import Predictor
from dental_nerve_mapping.postprocessing.extractor import extract_mask

MODEL = "models/best.pt"
IMAGE = (
    "data/new_dataset/YOLO/YOLO/test/images/"
    "cropped_ANOKH-VIRDI_2023-10-20154743_1_png.rf.9e018d37496c04bec471a864c4518401.jpg"
)

predictor = Predictor(MODEL)
result = predictor.predict(IMAGE)

print("=" * 60)
print("STEP A: raw result inspection")
print("=" * 60)

print("boxes.cls:", result.boxes.cls.tolist())
print("masks is None:", result.masks is None)
if result.masks is not None:
    print("masks.data.shape:", result.masks.data.shape)
    print("masks.data dtype:", result.masks.data.dtype)
    print("masks.data min/max:",
          float(result.masks.data.min()), float(result.masks.data.max()))
    print("masks.orig_shape:", result.masks.orig_shape)
    print("result.orig_shape:", result.orig_shape)

print()
print("=" * 60)
print("STEP B: extract_mask(class_id=11) via production function")
print("=" * 60)

mask = extract_mask(result, IMAGE, class_id=11)
print("Class 11 pixels:", cv2.countNonZero(mask), "shape:", mask.shape)

print()
print("=" * 60)
print("STEP C: manual loop (same as extractor.py)")
print("=" * 60)

image = cv2.imread(IMAGE)
height, width = image.shape[:2]
print("image size:", width, height)

if result.masks is not None:
    for i, (cls, m) in enumerate(zip(result.boxes.cls, result.masks.data)):
        if int(cls) != 11:
            continue
        arr = m.cpu().numpy()
        print(f"idx={i} cls={int(cls)} raw mask shape={arr.shape} "
              f"min={arr.min():.3f} max={arr.max():.3f}")
        resized = cv2.resize(arr, (width, height), interpolation=cv2.INTER_NEAREST)
        print(f"  after resize shape={resized.shape} "
              f"min={resized.min():.3f} max={resized.max():.3f}")
        print(f"  pixels>0.5 = {(resized > 0.5).sum()}")
        print(f"  pixels>0.0 = {(resized > 0.0).sum()}")
else:
    print("No masks available.")
