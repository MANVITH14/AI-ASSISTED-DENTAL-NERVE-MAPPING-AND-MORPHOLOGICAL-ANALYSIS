from dental_nerve_mapping.validation.validator import validate_image

IMAGE = r"data\new_dataset\YOLO\YOLO\test\images\cropped_ANOKH-VIRDI_2023-10-20154743_1_png.rf.9e018d37496c04bec471a864c4518401.jpg"

ok, message = validate_image(IMAGE)

print("=" * 60)
print("Validation:", ok)
print("Message   :", message)
print("=" * 60)
