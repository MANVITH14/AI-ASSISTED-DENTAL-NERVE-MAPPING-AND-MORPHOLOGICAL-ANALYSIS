import cv2
import numpy as np

from dental_nerve_mapping.postprocessing.extractor import extract_mask


def build_combined_mask(
    prediction,
    image_path,
    class_ids,
    output_path=None,
):

    combined = None

    for cid in class_ids:

        mask = extract_mask(
            prediction,
            image_path,
            class_id=cid,
        )

        pixels = cv2.countNonZero(mask)

        print(f"Class {cid} -> {pixels} pixels")

        if combined is None:
            combined = mask.copy()
        else:
            combined = cv2.bitwise_or(combined, mask)

    if combined is None:
        combined = np.zeros((512,512),dtype=np.uint8)

    print("Combined Mask ->", cv2.countNonZero(combined), "pixels")

    if output_path:
        cv2.imwrite(output_path, combined)

    return combined
