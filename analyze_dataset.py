from pathlib import Path

# Path to YOLO labels
labels_dir = Path("data/new_dataset/YOLO/YOLO/test/labels")

# Class IDs
MANDIBULAR_CANAL = 5
IMPACTED_TOOTH = 11

both = []
only_canal = []
only_tooth = []

for label_file in labels_dir.glob("*.txt"):

    classes = set()

    with open(label_file, "r") as f:
        for line in f:
            if line.strip():
                cls = int(float(line.split()[0]))
                classes.add(cls)

    has_canal = MANDIBULAR_CANAL in classes
    has_tooth = IMPACTED_TOOTH in classes

    if has_canal and has_tooth:
        both.append(label_file.stem)
    elif has_canal:
        only_canal.append(label_file.stem)
    elif has_tooth:
        only_tooth.append(label_file.stem)

print("=" * 70)
print("DATASET ANALYSIS")
print("=" * 70)

print(f"Images with Mandibular Canal only : {len(only_canal)}")
print(f"Images with Impacted Tooth only   : {len(only_tooth)}")
print(f"Images with BOTH                 : {len(both)}")

print("\nSample images containing BOTH:\n")

for name in both[:20]:
    print(name)