"""
compare_images.py

Standalone diagnostic script (does NOT modify any project files).

Verifies whether the Flask application analyzes the exact same image
as analyzer_run.py by comparing:

  - the fixed image referenced in analyzer_run.py
  - the most recently uploaded image in webapp/uploads/

For both images it reports:
  - absolute path
  - filename
  - width
  - height
  - number of channels
  - file size (bytes)
  - SHA256 hash

It also performs a pixel-level comparison using OpenCV.
"""

import hashlib
import re
from pathlib import Path

import cv2


BASE_DIR = Path(__file__).resolve().parent


def locate_analyzer_image() -> Path:
    """
    Automatically locate the fixed image path used in analyzer_run.py
    by parsing its IMAGE constant (a string literal).
    """
    analyzer_script = BASE_DIR / "analyzer_run.py"
    text = analyzer_script.read_text(encoding="utf-8")

    # Match: IMAGE = "some/path.jpg"
    match = re.search(
        r'^\s*IMAGE\s*=\s*["\']([^"\']+)["\']',
        text,
        flags=re.MULTILINE,
    )

    if not match:
        raise RuntimeError("Could not locate IMAGE constant in analyzer_run.py")

    raw = match.group(1)

    # Resolve relative to the project base directory.
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = BASE_DIR / candidate

    candidate = candidate.resolve()

    if not candidate.exists():
        raise FileNotFoundError(f"Analyzer image not found: {candidate}")

    return candidate


def locate_latest_upload() -> Path:
    """
    Locate the most recently modified image inside webapp/uploads/.
    """
    upload_dir = BASE_DIR / "webapp" / "uploads"

    if not upload_dir.is_dir():
        raise FileNotFoundError(f"Upload directory not found: {upload_dir}")

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

    candidates = [
        p for p in upload_dir.iterdir()
        if p.is_file() and p.suffix.lower() in image_extensions
    ]

    if not candidates:
        raise FileNotFoundError("No image files found in webapp/uploads/")

    latest = max(candidates, key=lambda p: p.stat().st_mtime)

    return latest.resolve()


def sha256_of_file(path: Path) -> str:
    """Return hex SHA256 digest of a file's bytes."""
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def describe_image(path: Path) -> dict:
    """Collect metadata for an image path."""
    img = cv2.imread(str(path))

    if img is None:
        raise RuntimeError(f"OpenCV could not read image: {path}")

    return {
        "absolute_path": str(path),
        "filename": path.name,
        "width": img.shape[1],
        "height": img.shape[0],
        "channels": img.shape[2],
        "file_size_bytes": path.stat().st_size,
        "sha256": sha256_of_file(path),
    }


def main() -> None:
    analyzer_image = locate_analyzer_image()
    flask_image = locate_latest_upload()

    analyzer_info = describe_image(analyzer_image)
    flask_info = describe_image(flask_image)

    print("ANALYZER IMAGE")
    print("-" * 40)
    for key, value in analyzer_info.items():
        print(f"{key}: {value}")

    print()
    print("FLASK IMAGE")
    print("-" * 40)
    for key, value in flask_info.items():
        print(f"{key}: {value}")

    print()
    print("-" * 40)

    if analyzer_info["sha256"] == flask_info["sha256"]:
        print("IDENTICAL IMAGE")
    else:
        print("DIFFERENT IMAGE")

    # Pixel-level comparison using OpenCV.
    analyzer_pixels = cv2.imread(str(analyzer_image))
    flask_pixels = cv2.imread(str(flask_image))

    if (
        analyzer_pixels is not None
        and flask_pixels is not None
        and analyzer_pixels.shape == flask_pixels.shape
        and (analyzer_pixels == flask_pixels).all()
    ):
        print("PIXELS IDENTICAL")
    else:
        print("PIXELS DIFFERENT")


if __name__ == "__main__":
    main()
