from pathlib import Path

root = Path("data")

print("=" * 70)
print("Searching for train_0.png")
print("=" * 70)

for f in root.rglob("train_0.png"):
    print(f)

print("\n" + "=" * 70)
print("Searching for train_0.txt")
print("=" * 70)

for f in root.rglob("train_0.txt"):
    print(f)