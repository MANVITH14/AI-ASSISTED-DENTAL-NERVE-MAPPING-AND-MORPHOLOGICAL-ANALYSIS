from pathlib import Path

import cv2


def validate_image(image_path: str):

    path = Path(image_path)

    if not path.exists():
        return False, "Image file not found."

    image = cv2.imread(str(path))

    if image is None:
        return False, "Unable to read image."

    h, w = image.shape[:2]

    if h < 256 or w < 256:
        return False, "Image resolution is too small."

    return True, "Image validation successful."
