import cv2
import torch
import numpy as np

from dental_nerve_mapping.models.smp_unet import SMPUNet


# ----------------------------------------------------
# Load model
# ----------------------------------------------------

device = torch.device("cpu")

model = SMPUNet()

checkpoint = torch.load(
    "checkpoints/best_model.pth",
    map_location=device,
)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("Model Loaded Successfully")


# ----------------------------------------------------
# Load image
# ----------------------------------------------------

image = cv2.imread(
    "data/raw/train_0.png",
    cv2.IMREAD_GRAYSCALE,
)

if image is None:
    raise Exception("Image not found")


image = cv2.resize(image, (512, 512))

image = image.astype(np.float32) / 255.0

image = np.stack([image, image, image], axis=0)

image = torch.tensor(image).unsqueeze(0)


# ----------------------------------------------------
# Prediction
# ----------------------------------------------------

with torch.no_grad():

    output = model.predict_segmentation(image)

probability = output["nerve_probability"][0]

print("Minimum :", probability.min())
print("Maximum :", probability.max())
print("Mean    :", probability.mean())

mask = (probability > 0.15).astype(np.uint8) * 255

import cv2

heatmap = cv2.normalize(
    probability,
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype(np.uint8)

cv2.imwrite(
    "output/probability.png",
    heatmap,
)

print("Probability map saved.")


# ----------------------------------------------------
# Save Result
# ----------------------------------------------------

cv2.imwrite(
    "output/prediction.png",
    mask,
)

print("Prediction saved to output/prediction.png")