"""
confidence_test.py

Standalone diagnostic script to verify whether the empty Tooth Mask
is caused by the YOLO confidence threshold.

Loads the same model (models/best.pt) and the same panoramic X-ray used
by the project, then runs inference at multiple confidence thresholds and
reports how many tooth-class detections (11, 15, 30, 10, 8) survive.

Usage:
    python confidence_test.py
"""

from ultralytics import YOLO

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------

MODEL_PATH = "models/best.pt"

# The exact panoramic X-ray used by the project (analyzer / webapp / tests).
IMAGE_PATH = (
    "data/new_dataset/YOLO/YOLO/test/images/"
    "cropped_ANOKH-VIRDI_2023-10-20154743_1_png.rf.9e018d37496c04bec471a864c4518401.jpg"
)

# Confidence thresholds to sweep.
THRESHOLDS = [0.25, 0.20, 0.15, 0.10, 0.05]

# Tooth classes used by build_combined_mask in analyzer.py.
TOOTH_CLASSES = [11, 15, 30, 10, 8]

# ----------------------------------------------------------------------
# Load model
# ----------------------------------------------------------------------

model = YOLO(MODEL_PATH)

# ----------------------------------------------------------------------
# Sweep confidence thresholds
# ----------------------------------------------------------------------

for conf in THRESHOLDS:

    print("=" * 60)
    print(f"Confidence: {conf}")
    print("=" * 60)

    results = model.predict(
        source=IMAGE_PATH,
        conf=conf,
        save=False,
        verbose=False,
        retina_masks=True,
    )

    result = results[0]

    # Detected classes and their confidence scores.
    detected_classes = [int(c) for c in result.boxes.cls]
    confidence_scores = [round(float(s), 4) for s in result.boxes.conf]

    print("Detected classes:", detected_classes)
    print("Confidence scores:", confidence_scores)

    # Number of segmentation masks.
    n_masks = (
        len(result.masks.data) if (result.masks is not None) else 0
    )
    print("Number of masks:", n_masks)

    # Count how many detections belong to a tooth class.
    tooth_detections = [
        c for c in detected_classes if c in TOOTH_CLASSES
    ]
    print(
        "Number of tooth-class detections:",
        len(tooth_detections),
        tooth_detections,
    )

    if tooth_detections:
        print("SUCCESS")
    else:
        print("NO TOOTH DETECTIONS")

    print()

print("=" * 60)
print("Diagnostic complete.")
print("=" * 60)
