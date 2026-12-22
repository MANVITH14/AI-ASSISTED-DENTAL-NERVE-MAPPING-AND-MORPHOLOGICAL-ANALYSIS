import json
import cv2

with open("data/annotations/train.json", "r") as f:
    data = json.load(f)

sample = data[0]

img = cv2.imread("data/raw/" + sample["image"])

for lm in sample["landmarks"]:
    x = int(lm["x"])
    y = int(lm["y"])

    cv2.circle(img, (x, y), 12, (0, 0, 255), -1)
    cv2.putText(
        img,
        lm["name"],
        (x + 15, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 0),
        2,
    )

cv2.imwrite("quadrant_visualization.png", img)

print("Saved quadrant_visualization.png")