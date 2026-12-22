from ultralytics import YOLO
from pathlib import Path

# Load trained model
model = YOLO("models/best.pt")

# Find first image in test set
test_folder = Path("data/new_dataset/YOLO/YOLO/test/images")

images = list(test_folder.glob("*.jpg"))

if not images:
    raise FileNotFoundError("No test images found!")

image_path = str(images[0])

print("=" * 60)
print("Testing on:")
print(image_path)
print("=" * 60)

results = model.predict(
    source=image_path,
    save=True,
    conf=0.25
)

print("\nPrediction Finished!")