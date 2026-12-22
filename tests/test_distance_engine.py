from dental_nerve_mapping.pipeline.analyzer import DentalAnalyzer
from dental_nerve_mapping.measurement.distance_engine import measure_distance

MODEL = "models/best.pt"

IMAGE = (
    "data/new_dataset/YOLO/YOLO/test/images/"
    "cropped_ANOKH-VIRDI_2023-10-20154743_1_png.rf.9e018d37496c04bec471a864c4518401.jpg"
)

pipeline = DentalAnalyzer(MODEL)

results = pipeline.analyze(IMAGE)

distance = measure_distance(
    results["centerline"],
    results["tooth_mask"],
    output_path="output/testing/distance.png",
)

print("=" * 60)
print("Distance Engine Test")
print("=" * 60)
print(f"Minimum Distance : {distance['distance_pixels']:.2f} pixels")
print(f"Closest Canal    : {distance['closest_canal']}")
print(f"Closest Tooth    : {distance['closest_tooth']}")
print("=" * 60)