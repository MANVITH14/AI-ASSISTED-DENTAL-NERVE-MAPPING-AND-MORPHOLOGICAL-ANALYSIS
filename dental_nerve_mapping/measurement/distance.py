import cv2
import numpy as np
from pathlib import Path

# -----------------------------
# Load masks
# -----------------------------

canal = cv2.imread(
    "output/centerline/mandibular_centerline.png",
    cv2.IMREAD_GRAYSCALE,
)

tooth = cv2.imread(
    "output/masks/impacted_tooth_mask.png",
    cv2.IMREAD_GRAYSCALE,
)

if canal is None or tooth is None:
    raise FileNotFoundError("Required mask not found.")

# -----------------------------
# Get all white pixels
# -----------------------------

canal_points = np.column_stack(np.where(canal > 0))
tooth_points = np.column_stack(np.where(tooth > 0))

print(f"Canal Points : {len(canal_points)}")
print(f"Tooth Points : {len(tooth_points)}")

# -----------------------------
# Compute shortest distance
# -----------------------------

min_distance = float("inf")
best_canal = None
best_tooth = None

for tp in tooth_points:
    distances = np.linalg.norm(canal_points - tp, axis=1)

    idx = np.argmin(distances)

    if distances[idx] < min_distance:
        min_distance = distances[idx]
        best_tooth = tp
        best_canal = canal_points[idx]

print("=" * 60)
print(f"Minimum Distance : {min_distance:.2f} pixels")
print("=" * 60)

# -----------------------------
# Visualization
# -----------------------------

canvas = np.zeros((canal.shape[0], canal.shape[1], 3), dtype=np.uint8)

canvas[canal > 0] = (255, 255, 255)
canvas[tooth > 0] = (0, 255, 0)

cv2.line(
    canvas,
    (best_tooth[1], best_tooth[0]),
    (best_canal[1], best_canal[0]),
    (0, 0, 255),
    2,
)

cv2.circle(canvas, (best_tooth[1], best_tooth[0]), 4, (255, 0, 0), -1)
cv2.circle(canvas, (best_canal[1], best_canal[0]), 4, (0, 255, 255), -1)

output_dir = Path("output/measurement")
output_dir.mkdir(parents=True, exist_ok=True)

cv2.imwrite(
    str(output_dir / "minimum_distance.png"),
    canvas,
)

print("Visualization saved.")