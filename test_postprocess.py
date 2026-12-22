import cv2

from dental_nerve_mapping.pipeline.postprocess import NervePostProcessor

# Load probability image
image = cv2.imread(
    "output/probability.png",
    cv2.IMREAD_GRAYSCALE
)

if image is None:
    raise Exception("Could not load probability.png")

probability = image.astype("float32") / 255.0

processor = NervePostProcessor(
    threshold=0.15,
    min_area=50
)

mask = processor.process(probability)

cv2.imwrite(
    "output/postprocessed.png",
    mask * 255
)

print("=" * 50)
print("Post-processing Successful")
print("Saved: output/postprocessed.png")
print("=" * 50)