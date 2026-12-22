"""
confidence_sweep.py

Standalone validation-set diagnostic experiment for Mandibular Canal segmentation
(YOLO Class ID = 5) using models/best.pt across multiple confidence thresholds on
data/new_dataset/YOLO/YOLO/valid/.

IMPORTANT SAFETY NOTICE:
- Standalone diagnostic script only.
- Does NOT modify any production pipeline code, models, or webapp logic.
- Does NOT modify models/best.pt, analyzer.py, predictor.py, evaluate.py, etc.
- Uses exact production inference behavior except for sweeping confidence threshold.
- Uses retina_masks = True.
- Ground truth is based strictly on YOLO polygon labels (Class ID = 5).
- COCO annotations are NOT used.
- Test dataset is NOT used.

Output Artifact:
- output/evaluation/confidence_sweep_validation.json
"""

import os
import sys
import glob
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any

import cv2
import numpy as np
import ultralytics
import ultralytics.nn.modules.head as H


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder to handle NumPy scalar and array types."""
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def apply_environment_patch(model: Any) -> None:
    """
    Applies a non-invasive runtime patch to the PyTorch model head if the installed
    Ultralytics package environment requires Segment.detect attribute binding.
    """
    try:
        if hasattr(model, 'model') and hasattr(model.model, 'model') and len(model.model.model) > 0:
            last_module = model.model.model[-1]
            if isinstance(last_module, H.Segment) and not hasattr(last_module, 'detect'):
                last_module.detect = H.Detect.forward
    except Exception as exc:
        print(f"[Warning] Environment patch check encountered: {exc}", file=sys.stderr)


def parse_yolo_polygons(
    label_path: str, target_class_id: int, image_w: int, image_h: int
) -> Tuple[List[np.ndarray], int]:
    """
    Parses a YOLO segmentation label file (.txt) and extracts normalized polygon
    coordinates for target_class_id, converting them into absolute pixel coordinate
    arrays (N x 2 int32).
    """
    polygons: List[np.ndarray] = []
    total_target_objects = 0

    if not os.path.exists(label_path):
        return polygons, 0

    with open(label_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            parts = line.strip().split()
            if not parts:
                continue

            try:
                class_id = int(parts[0])
            except ValueError:
                continue

            if class_id == target_class_id:
                coords = parts[1:]
                if len(coords) < 6 or len(coords) % 2 != 0:
                    continue

                try:
                    coords_float = np.array([float(x) for x in coords], dtype=np.float32)
                    xs = coords_float[0::2] * image_w
                    ys = coords_float[1::2] * image_h
                    pts = np.column_stack((xs, ys)).astype(np.int32)
                    polygons.append(pts)
                    total_target_objects += 1
                except Exception:
                    pass

    return polygons, total_target_objects


def create_ground_truth_mask(
    polygons: List[np.ndarray], image_h: int, image_w: int
) -> np.ndarray:
    """
    Rasterizes ground-truth pixel polygons into a single binary mask (uint8 0/255)
    at original image dimensions (image_h, image_w). Multiple polygons are combined
    using bitwise OR.
    """
    mask = np.zeros((image_h, image_w), dtype=np.uint8)
    for poly in polygons:
        if len(poly) >= 3:
            cv2.fillPoly(mask, [poly], 255)
    return mask


def get_canal_predictions_raw(
    model: Any,
    image_path: str,
    target_class_id: int,
    min_conf: float,
    retina_masks: bool,
    image_h: int,
    image_w: int,
) -> List[Tuple[np.ndarray, float]]:
    """
    Runs YOLO inference ONCE per image at min_conf (0.10).
    Returns a list of tuples: (resized_binary_mask_uint8, confidence_score).
    """
    pred_instances: List[Tuple[np.ndarray, float]] = []

    try:
        results = model.predict(
            source=image_path,
            conf=min_conf,
            retina_masks=retina_masks,
            save=False,
            verbose=False,
        )

        if not results or len(results) == 0:
            return pred_instances

        res = results[0]
        if res.masks is None or res.boxes is None:
            return pred_instances

        boxes = res.boxes
        masks = res.masks

        for c, mask_t, cf in zip(boxes.cls, masks.data, boxes.conf):
            cid = int(c)
            if cid == target_class_id:
                conf_val = float(cf)
                mask_np = mask_t.cpu().numpy()
                mask_resized = cv2.resize(
                    mask_np, (image_w, image_h), interpolation=cv2.INTER_NEAREST
                )
                bin_mask = (mask_resized > 0.5).astype(np.uint8) * 255
                pred_instances.append((bin_mask, conf_val))

    except Exception as exc:
        print(f"[Error] Exception during inference on {image_path}: {exc}", file=sys.stderr)

    return pred_instances


def combine_masks_above_threshold(
    pred_instances: List[Tuple[np.ndarray, float]],
    conf_threshold: float,
    image_h: int,
    image_w: int,
) -> Tuple[np.ndarray, int, List[float]]:
    """
    Combines instance masks whose confidence score >= conf_threshold.
    """
    combined_mask = np.zeros((image_h, image_w), dtype=np.uint8)
    count = 0
    scores = []

    for mask_bin, score in pred_instances:
        if score >= conf_threshold:
            count += 1
            scores.append(round(float(score), 4))
            combined_mask = cv2.bitwise_or(combined_mask, mask_bin)

    return combined_mask, count, scores


def compute_segmentation_metrics(
    gt_mask: np.ndarray, pred_mask: np.ndarray
) -> Dict[str, Any]:
    """
    Computes pixel-level confusion metrics for a single image.
    """
    gt_binary = (gt_mask > 0).astype(np.uint8)
    pred_binary = (pred_mask > 0).astype(np.uint8)

    gt_pixels = int(np.sum(gt_binary))
    pred_pixels = int(np.sum(pred_binary))
    intersection = int(np.sum(gt_binary & pred_binary))
    union = int(np.sum(gt_binary | pred_binary))

    if union == 0:
        iou = 1.0 if (gt_pixels == 0 and pred_pixels == 0) else 0.0
    else:
        iou = intersection / union

    denom_dice = gt_pixels + pred_pixels
    if denom_dice == 0:
        dice = 1.0 if (gt_pixels == 0 and pred_pixels == 0) else 0.0
    else:
        dice = 2.0 * intersection / denom_dice

    if pred_pixels == 0:
        precision = 1.0 if gt_pixels == 0 else 0.0
    else:
        precision = intersection / pred_pixels

    if gt_pixels == 0:
        recall = 1.0 if pred_pixels == 0 else 0.0
    else:
        recall = intersection / gt_pixels

    denom_f1 = precision + recall
    if denom_f1 == 0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / denom_f1

    return {
        "gt_pixels": int(gt_pixels),
        "pred_pixels": int(pred_pixels),
        "intersection": int(intersection),
        "union": int(union),
        "iou": round(float(iou), 6),
        "dice": round(float(dice), 6),
        "precision": round(float(precision), 6),
        "recall": round(float(recall), 6),
        "f1": round(float(f1), 6),
    }


def run_confidence_sweep():
    model_path = "models/best.pt"
    valid_images_dir = "data/new_dataset/YOLO/YOLO/valid/images"
    valid_labels_dir = "data/new_dataset/YOLO/YOLO/valid/labels"
    output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "output", "evaluation"))
    os.makedirs(output_dir, exist_ok=True)

    target_class_id = 5
    target_class_name = "Mandibular Canal"
    retina_masks = True
    thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    min_conf = min(thresholds)

    print("=" * 70)
    print("MANDIBULAR CANAL SEGMENTATION - VALIDATION CONFIDENCE SWEEP")
    print("=" * 70)
    print(f"Model:          {model_path}")
    print(f"Dataset Images: {valid_images_dir}")
    print(f"Dataset Labels: {valid_labels_dir}")
    print(f"Target Class:   {target_class_id} - {target_class_name}")
    print(f"Retina Masks:   {retina_masks}")
    print(f"Thresholds:     {thresholds}")
    print("=" * 70)

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = ultralytics.YOLO(model_path)
    apply_environment_patch(model)

    image_extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    image_paths: List[str] = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(valid_images_dir, ext)))
    image_paths = sorted(image_paths)

    total_scanned_images = len(image_paths)
    print(f"\nDiscovered {total_scanned_images} validation images.")

    all_image_info: List[Tuple[str, str, int, int, List[np.ndarray], int, bool]] = []
    gt_image_count = 0
    total_gt_polygons = 0

    print("Scanning label files for Mandibular Canal ground truth...")
    for img_path in image_paths:
        filename = os.path.basename(img_path)
        basename_no_ext = os.path.splitext(filename)[0]
        label_path = os.path.join(valid_labels_dir, f"{basename_no_ext}.txt")

        img = cv2.imread(img_path)
        if img is None:
            continue

        h, w = img.shape[:2]
        gt_polygons, num_gt_objs = parse_yolo_polygons(
            label_path, target_class_id, image_w=w, image_h=h
        )

        has_gt = len(gt_polygons) > 0
        if has_gt:
            gt_image_count += 1
            total_gt_polygons += num_gt_objs

        all_image_info.append((img_path, label_path, w, h, gt_polygons, num_gt_objs, has_gt))

    print(f"Found {gt_image_count} validation images containing Class 5 ground truth ({total_gt_polygons} total polygon objects).")

    threshold_accumulators = {}
    for conf in thresholds:
        threshold_accumulators[conf] = {
            "images_with_pred": 0,
            "images_tp": 0,
            "images_zero_overlap": 0,
            "images_fn": 0,
            "images_fp": 0,
            "total_gt_pixels": 0,
            "total_pred_pixels": 0,
            "total_intersection_pixels": 0,
            "total_union_pixels": 0,
            "per_gt_image_results": [],
        }

    print("\nRunning single-pass model inference across validation set...")
    progress_step = max(1, total_scanned_images // 10)

    for idx, (img_path, label_path, w, h, gt_polygons, num_gt_objs, has_gt) in enumerate(all_image_info, 1):
        if idx % progress_step == 0 or idx == total_scanned_images:
            print(f"  Processed {idx}/{total_scanned_images} images...", flush=True)

        gt_mask = create_ground_truth_mask(gt_polygons, h, w)

        pred_instances = get_canal_predictions_raw(
            model, img_path, target_class_id, min_conf, retina_masks, h, w
        )

        for conf in thresholds:
            acc = threshold_accumulators[conf]

            pred_mask, count, scores = combine_masks_above_threshold(
                pred_instances, conf, h, w
            )
            has_pred = cv2.countNonZero(pred_mask) > 0

            metrics = compute_segmentation_metrics(gt_mask, pred_mask)

            acc["total_gt_pixels"] += metrics["gt_pixels"]
            acc["total_pred_pixels"] += metrics["pred_pixels"]
            acc["total_intersection_pixels"] += metrics["intersection"]
            acc["total_union_pixels"] += metrics["union"]

            if has_pred:
                acc["images_with_pred"] += 1

            if has_gt:
                if has_pred and metrics["intersection"] > 0:
                    acc["images_tp"] += 1
                    status = "SUCCESS"
                elif has_pred and metrics["intersection"] == 0:
                    acc["images_zero_overlap"] += 1
                    acc["images_fn"] += 1
                    status = "ZERO_OVERLAP"
                else:
                    acc["images_fn"] += 1
                    status = "MISSED"

                acc["per_gt_image_results"].append({
                    "image": os.path.basename(img_path),
                    "iou": metrics["iou"],
                    "dice": metrics["dice"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "gt_pixels": metrics["gt_pixels"],
                    "pred_pixels": metrics["pred_pixels"],
                    "intersection": metrics["intersection"],
                    "status": status,
                })
            else:
                if has_pred:
                    acc["images_fp"] += 1

    sweep_results = []
    for conf in thresholds:
        acc = threshold_accumulators[conf]
        per_gt = acc["per_gt_image_results"]

        if len(per_gt) > 0:
            mean_iou = float(np.mean([r["iou"] for r in per_gt]))
            mean_dice = float(np.mean([r["dice"] for r in per_gt]))
        else:
            mean_iou = 0.0
            mean_dice = 0.0

        t_pred = int(acc["total_pred_pixels"])
        t_gt = int(acc["total_gt_pixels"])
        t_inter = int(acc["total_intersection_pixels"])
        t_union = int(acc["total_union_pixels"])

        if t_pred > 0:
            agg_precision = t_inter / t_pred
        else:
            agg_precision = 1.0 if t_gt == 0 else 0.0

        if t_gt > 0:
            agg_recall = t_inter / t_gt
        else:
            agg_recall = 1.0 if t_pred == 0 else 0.0

        denom_f1 = agg_precision + agg_recall
        if denom_f1 > 0:
            agg_f1 = 2.0 * agg_precision * agg_recall / denom_f1
        else:
            agg_f1 = 0.0

        res_entry = {
            "threshold": round(float(conf), 2),
            "mean_iou": round(float(mean_iou), 6),
            "mean_dice": round(float(mean_dice), 6),
            "aggregate_precision": round(float(agg_precision), 6),
            "aggregate_recall": round(float(agg_recall), 6),
            "aggregate_f1": round(float(agg_f1), 6),
            "validation_images_scanned": total_scanned_images,
            "images_containing_canal_gt": gt_image_count,
            "images_with_canal_prediction": int(acc["images_with_pred"]),
            "successful_predictions_tp": int(acc["images_tp"]),
            "zero_overlap_predictions": int(acc["images_zero_overlap"]),
            "missed_predictions_fn": int(acc["images_fn"]),
            "false_alarms_fp": int(acc["images_fp"]),
            "total_gt_pixels": t_gt,
            "total_pred_pixels": t_pred,
            "total_intersection_pixels": t_inter,
            "total_union_pixels": t_union,
            "per_gt_image_results": per_gt,
        }
        sweep_results.append(res_entry)

    sorted_by_f1 = sorted(sweep_results, key=lambda x: x["aggregate_f1"], reverse=True)
    best_candidate = sorted_by_f1[0]
    best_f1 = best_candidate["aggregate_f1"]

    tied_candidates = [r for r in sweep_results if abs(r["aggregate_f1"] - best_f1) <= 0.001]

    if len(tied_candidates) > 1:
        tied_candidates.sort(key=lambda x: (x["aggregate_recall"], -x["threshold"]), reverse=True)
        best_threshold_entry = tied_candidates[0]
        selection_reason = (
            f"Selected conf = {best_threshold_entry['threshold']:.2f} because it achieved max validation aggregate F1 "
            f"({best_threshold_entry['aggregate_f1']:.6f}) and provided higher recall ({best_threshold_entry['aggregate_recall']:.6f}) "
            f"among effectively tied thresholds."
        )
    else:
        best_threshold_entry = best_candidate
        selection_reason = (
            f"Selected conf = {best_threshold_entry['threshold']:.2f} because it achieved the highest validation aggregate F1 score "
            f"({best_threshold_entry['aggregate_f1']:.6f})."
        )

    # Print Summary Table
    print("\n" + "=" * 80)
    print("VALIDATION CONFIDENCE SWEEP RESULTS")
    print("=" * 80)
    print(f"{'Threshold':<10} | {'Mean IoU':<10} | {'Mean Dice':<10} | {'Precision':<10} | {'Recall':<10} | {'F1':<10}")
    print("-" * 80)
    for r in sweep_results:
        print(
            f"{r['threshold']:<10.2f} | {r['mean_iou']:<10.6f} | {r['mean_dice']:<10.6f} | "
            f"{r['aggregate_precision']:<10.6f} | {r['aggregate_recall']:<10.6f} | {r['aggregate_f1']:<10.6f}"
        )
    print("=" * 80)

    print("\n" + "=" * 80)
    print("RECOMMENDED VALIDATION THRESHOLD")
    print("=" * 80)
    print(f"Recommended Threshold:  {best_threshold_entry['threshold']:.2f}")
    print(f"Mean Per-Image IoU:     {best_threshold_entry['mean_iou']:.6f}")
    print(f"Mean Per-Image Dice:    {best_threshold_entry['mean_dice']:.6f}")
    print(f"Aggregate Precision:    {best_threshold_entry['aggregate_precision']:.6f}")
    print(f"Aggregate Recall:       {best_threshold_entry['aggregate_recall']:.6f}")
    print(f"Aggregate F1:           {best_threshold_entry['aggregate_f1']:.6f}")
    print(f"Selection Criterion:    {selection_reason}")
    print("=" * 80)

    output_json = {
        "model": model_path,
        "dataset": "data/new_dataset/YOLO/YOLO/valid/",
        "class_id": target_class_id,
        "class_name": target_class_name,
        "retina_masks": retina_masks,
        "thresholds_tested": thresholds,
        "recommended_threshold": float(best_threshold_entry["threshold"]),
        "selection_criterion": selection_reason,
        "recommended_threshold_metrics": {
            "threshold": float(best_threshold_entry["threshold"]),
            "mean_iou": float(best_threshold_entry["mean_iou"]),
            "mean_dice": float(best_threshold_entry["mean_dice"]),
            "aggregate_precision": float(best_threshold_entry["aggregate_precision"]),
            "aggregate_recall": float(best_threshold_entry["aggregate_recall"]),
            "aggregate_f1": float(best_threshold_entry["aggregate_f1"]),
        },
        "validation_statistics": {
            "validation_images_scanned": total_scanned_images,
            "images_containing_canal_gt": gt_image_count,
            "total_gt_polygons": total_gt_polygons,
        },
        "results_by_threshold": sweep_results,
    }

    json_result_path = os.path.join(output_dir, "confidence_sweep_validation.json")
    with open(json_result_path, "w", encoding="utf-8") as f:
        json.dump(output_json, f, indent=2, cls=NumpyEncoder)
        f.flush()
        os.fsync(f.fileno())

    print(f"\nSaved JSON validation sweep report to: {json_result_path}\n")
    return output_json


if __name__ == "__main__":
    run_confidence_sweep()
