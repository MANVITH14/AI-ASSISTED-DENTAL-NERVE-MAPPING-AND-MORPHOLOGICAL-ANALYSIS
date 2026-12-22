from ultralytics import YOLO

# Load trained model
model = YOLO("models/best.pt")

# Test image
image_path = "data/raw/train_0.png"

# Run prediction
results = model.predict(
    source=image_path,
    conf=0.25,
    save=True
)

print("Prediction completed!")