from pathlib import Path
import random

labels = list(Path("data/new_dataset/YOLO/YOLO/train/labels").glob("*.txt"))

canal = []

for f in labels:
    lines = f.read_text().splitlines()
    if any(line.startswith("5 ") for line in lines):
        canal.append(f.stem)

print("Total canal images:", len(canal))

random.seed(42)

for name in random.sample(canal, min(10, len(canal))):
    print(name)
