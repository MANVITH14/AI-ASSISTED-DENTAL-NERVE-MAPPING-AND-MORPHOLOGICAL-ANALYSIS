from ultralytics import YOLO
from pathlib import Path
import cv2
import numpy as np

MODEL_PATH = "models/best.pt"

IMAGE_PATH = (
    "data/new_dataset/YOLO/YOLO/test/images/"
    "cropped_ANOKH-VIRDI_2023-10-20154743_1_png.rf.9e018d37496c04bec471a864c4518401.jpg"
)

OUTPUT_DIR = Path("output/masks")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Class 11 = impacted tooth
IMPACTED_TOOTH_CLASS = 11

model = YOLO(MODEL_PATH)

results = model.predict(
    source=IMAGE_PATH,
    conf=0.10,
    save=False,
    retina_masks=True
)

result = results[0]

image = cv2.imread(IMAGE_PATH)

height, width = image.shape[:2]

binary_mask = np.zeros((height, width), dtype=np.uint8)

if result.masks is None:
    raise RuntimeError("No masks detected")

for cls_id, mask in zip(result.boxes.cls, result.masks.data):

    if int(cls_id) == IMPACTED_TOOTH_CLASS:

        mask = mask.cpu().numpy()

        mask = cv2.resize(
            mask,
            (width, height),
            interpolation=cv2.INTER_NEAREST
        )

        binary_mask[mask > 0.5] = 255

output = OUTPUT_DIR / "impacted_tooth_mask.png"

cv2.imwrite(str(output), binary_mask)

print("Saved:", output)