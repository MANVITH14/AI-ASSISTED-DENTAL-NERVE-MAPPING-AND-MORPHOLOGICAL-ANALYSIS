import cv2
import numpy as np
from pathlib import Path

# ----------------------------------------
# Load mask
# ----------------------------------------

mask = cv2.imread(
    "output/masks/mandibular_canal_mask.png",
    cv2.IMREAD_GRAYSCALE,
)

centerline = cv2.imread(
    "output/centerline/mandibular_centerline.png",
    cv2.IMREAD_GRAYSCALE,
)

if mask is None:
    raise FileNotFoundError("Mask not found.")

if centerline is None:
    raise FileNotFoundError("Centerline not found.")

# ----------------------------------------
# Area
# ----------------------------------------

area = np.count_nonzero(mask)

# ----------------------------------------
# Centerline Length
# ----------------------------------------

points = np.column_stack(np.where(centerline > 0))

length = len(points)

# ----------------------------------------
# Contours
# ----------------------------------------

contours, _ = cv2.findContours(
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_NONE,
)

perimeter = 0

for c in contours:
    perimeter += cv2.arcLength(c, True)

# ----------------------------------------
# Bounding Box
# ----------------------------------------

x, y, w, h = cv2.boundingRect(mask)

# ----------------------------------------
# Width Estimation
# ----------------------------------------

width_estimate = area / max(length, 1)

# ----------------------------------------
# Save Results
# ----------------------------------------

print("=" * 60)
print("MANDIBULAR CANAL ANALYSIS")
print("=" * 60)

print(f"Area                : {area}")
print(f"Centerline Length   : {length}")
print(f"Perimeter           : {perimeter:.2f}")
print(f"Bounding Width      : {w}")
print(f"Bounding Height     : {h}")
print(f"Average Width       : {width_estimate:.2f}")

print("=" * 60)

output = Path("output/morphology")
output.mkdir(parents=True, exist_ok=True)

with open(output / "canal_analysis.txt", "w") as f:

    f.write("MANDIBULAR CANAL ANALYSIS\n")
    f.write("=========================\n")

    f.write(f"Area: {area}\n")
    f.write(f"Centerline Length: {length}\n")
    f.write(f"Perimeter: {perimeter:.2f}\n")
    f.write(f"Bounding Width: {w}\n")
    f.write(f"Bounding Height: {h}\n")
    f.write(f"Average Width: {width_estimate:.2f}\n")

print("\nSaved:")
print(output / "canal_analysis.txt")