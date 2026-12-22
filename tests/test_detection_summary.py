from ultralytics import YOLO

from dental_nerve_mapping.analysis.detection_summary import build_detection_summary

MODEL = "models/best.pt"

IMAGE = r"webapp\uploads\35f8f79574a5421aadcf78981f7590aa.jpg"

model = YOLO(MODEL)

prediction = model.predict(
    source=IMAGE,
    verbose=False,
)[0]

summary = build_detection_summary(prediction)

print("=" * 60)

print("Detection Summary")

print("=" * 60)

for name, count in summary.items():

    if count > 0:

        print(f"{name:25} : {count}")

print("=" * 60)
