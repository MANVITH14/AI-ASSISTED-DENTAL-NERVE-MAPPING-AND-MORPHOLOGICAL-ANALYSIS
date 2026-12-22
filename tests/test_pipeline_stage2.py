from dental_nerve_mapping.pipeline.analyzer import DentalAnalyzer

MODEL = "models/best.pt"

IMAGE = r"data\new_dataset\YOLO\YOLO\test\images\cropped_ANOKH-VIRDI_2023-10-20154743_1_png.rf.9e018d37496c04bec471a864c4518401.jpg"

pipeline = DentalAnalyzer(MODEL)

results = pipeline.analyze(IMAGE)

print("=" * 60)
print("Pipeline Stage 2 Successful")
print("=" * 60)

print("Success            :", results.success)
print("Message            :", results.message)

if results.success:

    print("Prediction Objects :", len(results.prediction.boxes))

    print("Canal Pixels       :", (results.canal_mask > 0).sum())

    print("Tooth Pixels       :", (results.tooth_mask > 0).sum())

    print("Centerline Pixels  :", (results.centerline > 0).sum())

    print("Minimum Distance   :", f"{results.distance['distance_pixels']:.2f}")

else:

    print("Pipeline Failed")
