from collections import Counter


def build_detection_summary(prediction):

    class_names = prediction.names

    class_ids = prediction.boxes.cls.tolist()

    counts = Counter(int(x) for x in class_ids)

    summary = {}

    for class_id, name in class_names.items():

        summary[name] = counts.get(class_id, 0)

    return summary
