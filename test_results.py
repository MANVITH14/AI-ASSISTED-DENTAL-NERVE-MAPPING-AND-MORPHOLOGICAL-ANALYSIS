from ultralytics import YOLO

# Load trained model
model = YOLO("models/best.pt")

# Predict
results = model.predict(
    source="data/raw/train_0.png",
    conf=0.25,
    save=False
)

r = results[0]

print("=" * 60)
print("Detected Objects")
print("=" * 60)

for box in r.boxes:
    cls = int(box.cls)
    conf = float(box.conf)
    coords = box.xyxy.cpu().numpy()[0]

    print(f"Class      : {model.names[cls]}")
    print(f"Confidence : {conf:.3f}")
    print(f"BoundingBox: {coords}")
    print("-" * 60)