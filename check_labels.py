from pathlib import Path

label_file = Path("data/new_dataset/YOLO/YOLO/train/labels/train_0.txt")

if not label_file.exists():
    print("Label file not found:", label_file)
else:
    print("=" * 60)
    print("Ground Truth Labels")
    print("=" * 60)

    with open(label_file) as f:
        for line in f:
            print(line.strip())