import cv2
from pathlib import Path

from dental_nerve_mapping.pipeline.roi_extractor import ROIExtractor

# -------------------------------------------------
# CHANGE THIS IMAGE NAME IF REQUIRED
# -------------------------------------------------

IMAGE_PATH = "data/raw/157.jpg"

# -------------------------------------------------

extractor = ROIExtractor(output_size=(512, 512))

image = cv2.imread(IMAGE_PATH, cv2.IMREAD_GRAYSCALE)

if image is None:
    raise FileNotFoundError(f"Cannot load image: {IMAGE_PATH}")

roi = extractor.crop_roi(image)

output_dir = Path("output/roi_test")
output_dir.mkdir(parents=True, exist_ok=True)

cv2.imwrite(str(output_dir / "original.png"), image)
cv2.imwrite(str(output_dir / "roi.png"), roi)

print("=" * 50)
print("ROI Extraction Successful")
print("=" * 50)
print("Original Shape :", image.shape)
print("ROI Shape      :", roi.shape)
print("Saved Files")
print(output_dir / "original.png")
print(output_dir / "roi.png")