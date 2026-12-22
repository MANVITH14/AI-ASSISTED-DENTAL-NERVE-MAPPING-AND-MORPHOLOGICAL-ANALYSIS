"""
analyzer_run.py

Runs the EXACT production entry point (DentalAnalyzer.analyze)
end-to-end to reproduce the reported "Class 11 -> 0 pixels" output.

Does NOT modify any project files.
"""

import cv2

from dental_nerve_mapping.pipeline.analyzer import DentalAnalyzer

MODEL = "models/best.pt"
IMAGE = (
    "data/new_dataset/YOLO/YOLO/test/images/"
    "cropped_ANOKH-VIRDI_2023-10-20154743_1_png.rf.9e018d37496c04bec471a864c4518401.jpg"
)

analyzer = DentalAnalyzer(MODEL)
result = analyzer.analyze(IMAGE, output_dir="output/pipeline")

print("=" * 60)
print("Analyzer result")
print("=" * 60)
print("success:", result.success)
print("message:", result.message)
print("measurement_available:", result.measurement_available)
print("canal pixels:", cv2.countNonZero(result.canal_mask))
print("tooth pixels:", cv2.countNonZero(result.tooth_mask))
print("centerline pixels:", cv2.countNonZero(result.centerline))
