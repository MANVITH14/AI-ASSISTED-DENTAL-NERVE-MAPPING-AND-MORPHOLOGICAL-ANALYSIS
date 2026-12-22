from dental_nerve_mapping.inference.predictor import Predictor
from dental_nerve_mapping.postprocessing.extractor import extract_mask
import cv2

MODEL = "models/best.pt"

IMAGE = (
    "data/new_dataset/YOLO/YOLO/test/images/"
    "cropped_ANOKH-VIRDI_2023-10-20154743_1_png.rf.9e018d37496c04bec471a864c4518401.jpg"
)

predictor = Predictor(MODEL)

result = predictor.predict(IMAGE)

canal = extract_mask(
    result,
    IMAGE,
    class_id=5,
    output_path="output/testing/canal.png",
)

tooth = extract_mask(
    result,
    IMAGE,
    class_id=11,
    output_path="output/testing/tooth.png",
)

print("=" * 60)
print("Canal Pixels :", cv2.countNonZero(canal))
print("Tooth Pixels :", cv2.countNonZero(tooth))
print("=" * 60)