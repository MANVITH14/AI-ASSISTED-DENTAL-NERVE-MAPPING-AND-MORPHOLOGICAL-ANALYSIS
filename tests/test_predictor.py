from dental_nerve_mapping.inference.predictor import Predictor

MODEL = "models/best.pt"

IMAGE = (
    "data/new_dataset/YOLO/YOLO/test/images/"
    "cropped_ANOKH-VIRDI_2023-10-20154743_1_png.rf.9e018d37496c04bec471a864c4518401.jpg"
)

predictor = Predictor(MODEL)

result = predictor.predict(IMAGE)

print("=" * 60)
print("Prediction Successful")
print("Detected Objects:", len(result.boxes))
print("=" * 60)