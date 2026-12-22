import cv2
import numpy as np
from pathlib import Path

# -----------------------------------
# Load canal mask
# -----------------------------------

mask = cv2.imread(
    "output/masks/mandibular_canal_mask.png",
    cv2.IMREAD_GRAYSCALE
)

if mask is None:
    raise FileNotFoundError("Mask not found.")

# -----------------------------------
# Distance Transform
# -----------------------------------

distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)

# -----------------------------------
# Load centerline
# -----------------------------------

centerline = cv2.imread(
    "output/centerline/mandibular_centerline.png",
    cv2.IMREAD_GRAYSCALE
)

points = np.column_stack(np.where(centerline > 0))

widths = []

for y, x in points:

    radius = distance[y, x]

    width = radius * 2

    widths.append(width)

widths = np.array(widths)

print("=" * 60)
print("TRUE WIDTH ANALYSIS")
print("=" * 60)

print(f"Measurements : {len(widths)}")
print(f"Average Width: {widths.mean():.2f}")
print(f"Minimum Width: {widths.min():.2f}")
print(f"Maximum Width: {widths.max():.2f}")
print(f"Std Dev      : {widths.std():.2f}")

print("=" * 60)

# -----------------------------------
# Visualization
# -----------------------------------

canvas = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

max_width = widths.max()

for (y, x), w in zip(points, widths):

    ratio = w / max_width

    blue = int(255 * (1 - ratio))
    red = int(255 * ratio)

    canvas[y, x] = (blue, 0, red)

output = Path("output/morphology")
output.mkdir(parents=True, exist_ok=True)

cv2.imwrite(
    str(output / "true_width_map.png"),
    canvas,
)

with open(output / "true_width_report.txt", "w") as f:

    f.write("TRUE WIDTH ANALYSIS\n")
    f.write("=====================\n")
    f.write(f"Measurements : {len(widths)}\n")
    f.write(f"Average Width: {widths.mean():.2f}\n")
    f.write(f"Minimum Width: {widths.min():.2f}\n")
    f.write(f"Maximum Width: {widths.max():.2f}\n")
    f.write(f"Std Dev      : {widths.std():.2f}\n")

print("\nSaved:")
print(output / "true_width_map.png")
print(output / "true_width_report.txt")