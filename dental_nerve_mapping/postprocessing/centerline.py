import cv2
import numpy as np
from pathlib import Path
from skimage.morphology import skeletonize

# -----------------------------
# Paths
# -----------------------------

MASK_PATH = "output/masks/mandibular_canal_mask.png"

OUTPUT_DIR = Path("output/centerline")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Read mask
# -----------------------------

mask = cv2.imread(MASK_PATH, cv2.IMREAD_GRAYSCALE)

if mask is None:
    raise FileNotFoundError(MASK_PATH)

# Convert to binary
binary = mask > 0

# Skeletonize
centerline = skeletonize(binary)

# Convert back to uint8
centerline = (centerline * 255).astype(np.uint8)

# Save
output_file = OUTPUT_DIR / "mandibular_centerline.png"

cv2.imwrite(str(output_file), centerline)

print("=" * 60)
print("Centerline created successfully!")
print(output_file)
print("=" * 60)