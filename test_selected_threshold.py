"""
test_selected_threshold.py

Standalone final held-out test evaluation script for Mandibular Canal segmentation
(YOLO Class ID = 5) using models/best.pt on the complete test dataset:
data/new_dataset/YOLO/YOLO/test/

CONFIGURATION:
- Selected Confidence Threshold: 0.40 (LOCKED from validation sweep)
- Inference Mode: retina_masks = True
- Ground Truth: YOLO polygon annotations (.txt) at native image resolutions
- Output Artifact: output/evaluation/mandibular_canal_selected_threshold_040.json
- Baseline Comparison: output/evaluation/mandibular_canal_evaluation.json (conf = 0.25)

SAFETY & PROTOCOL NOTICE:
- Standalone diagnostic script only.
- Does NOT modify models/best.pt, production code, configs, or webapp.
- Does NOT modify or overwrite baseline test evaluation output.
- Does NOT tune or re-sweep thresholds.
"""

import os
import sys
import glob
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple, Any

import cv2
import numpy as np
import ultralytics
import ultralytics.nn.modules.head as H


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder to handle NumPy scalar and array types."""
    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def apply_environment_patch(model: Any) -> None:
    """
    Applies non-invasive runtime patch to PyTorch model head for Ultralytics
    compatibility if Segment.detect attribute binding is required.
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
    Parses YOLO segmentation label file (.txt) and converts normalized polygon
    coordinates into absolute pixel coordinate arrays (N x 2 int32).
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
                    xs = np.clip(coords_float[0::2] * image_w, 0, image_w - 1)
                    ys = np.clip(coords_float[1::2] * image_h, 0, image_h - 1)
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
    Rasterizes ground-truth polygons into a binary mask (uint8 0/255)
    at actual image dimensions (image_h, image_w). Multiple polygons are combined via logical OR.
    """
    mask = np.zeros((image_h, image_w), dtype=np.uint8)
    for poly in polygons:
        if len(poly) >= 3:
            cv2.fillPoly(mask, [poly], 255)
    return mask


def predict_canal_mask(
    model: Any,
    image_path: str,
    target_class_id: int,
    conf_threshold: float,
    retina_masks: bool,
    image_h: int,
    image_w: int,
) -> Tuple[np.ndarray, int, List[float]]:
    """
    Runs YOLO segmentation inference for target_class_id at conf_threshold.
    Returns combined binary prediction mask (uint8 0/255), instance count, and confidence scores.
    """
    combined_mask = np.zeros((image_h, image_w), dtype=np.uint8)
    detected_count = 0
    confidence_scores: List[float] = []

    try:
        results = model.predict(
            source=image_path,
            conf=conf_threshold,
            retina_masks=retina_masks,
            save=False,
            verbose=False,
        )

        if not results or len(results) == 0:
            return combined_mask, 0, confidence_scores

        res = results[0]
        if res.masks is None or res.boxes is None:
            return combined_mask, 0, confidence_scores

        boxes = res.boxes
        masks = res.masks

        for c, mask_t, cf in zip(boxes.cls, masks.data, boxes.conf):
            cid = int(c)
            if cid == target_class_id:
                detected_count += 1
                confidence_scores.append(round(float(cf), 4))
                mask_np = mask_t.cpu().numpy()
                mask_resized = cv2.resize(
                    mask_np, (image_w, image_h), interpolation=cv2.INTER_NEAREST
                )
                bin_mask = (mask_resized > 0.5).astype(np.uint8) * 255
                combined_mask = cv2.bitwise_or(combined_mask, bin_mask)

    except Exception as exc:
        print(f"[Error] Inference exception on {image_path}: {exc}", file=sys.stderr)

    return combined_mask, detected_count, confidence_scores


def compute_segmentation_metrics(
    gt_mask: np.ndarray, pred_mask: np.ndarray
) -> Dict[str, Any]:
    """
    Computes exact pixel-level metrics for a single sample:
    GT pixels, Pred pixels, Intersection, Union, IoU, Dice, Precision, Recall, F1.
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
        "gt_pixels": gt_pixels,
        "pred_pixels": pred_pixels,
        "intersection": intersection,
        "union": union,
        "iou": round(float(iou), 6),
        "dice": round(float(dice), 6),
        "precision": round(float(precision), 6),
        "recall": round(float(recall), 6),
        "f1": round(float(f1), 6),
    }


def run_test_evaluation() -> Dict[str, Any]:
    """
    Executes the held-out test evaluation at locked threshold 0.40.
    """
    start_time = time.time()
    model_path = "models/best.pt"
    test_images_dir = "data/new_dataset/YOLO/YOLO/test/images"
    test_labels_dir = "data/new_dataset/YOLO/YOLO/test/labels"
    output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "output", "evaluation"))
    os.makedirs(output_dir, exist_ok=True)

    baseline_json_path = os.path.join(output_dir, "mandibular_canal_evaluation.json")
    output_json_path = os.path.join(output_dir, "mandibular_canal_selected_threshold_040.json")

    target_class_id = 5
    target_class_name = "Mandibular Canal"
    conf_threshold = 0.40
    retina_masks = True

    print("=" * 75)
    print("MANDIBULAR CANAL SEGMENTATION - HELD-OUT TEST EVALUATION (conf = 0.40)")
    print("=" * 75)
    print(f"Model:                {model_path}")
    print(f"Test Images:          {test_images_dir}")
    print(f"Test Labels:          {test_labels_dir}")
    print(f"Target Class:         {target_class_id} - {target_class_name}")
    print(f"Confidence Threshold: {conf_threshold} (LOCKED from Validation Sweep)")
    print(f"Retina Masks:         {retina_masks}")
    print("=" * 75)

    # 1. Load Model
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    model = ultralytics.YOLO(model_path)
    apply_environment_patch(model)

    # 2. Discover Test Images and Labels
    image_extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    image_paths: List[str] = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(test_images_dir, ext)))
    image_paths = sorted(image_paths)

    label_paths = sorted(glob.glob(os.path.join(test_labels_dir, "*.txt")))
    total_test_images = len(image_paths)
    total_test_labels = len(label_paths)

    img_basenames = {os.path.splitext(os.path.basename(p))[0] for p in image_paths}
    lbl_basenames = {os.path.splitext(os.path.basename(p))[0] for p in label_paths}

    missing_labels = len(img_basenames - lbl_basenames)
    orphaned_labels = len(lbl_basenames - img_basenames)

    # 3. Dynamic scan across all test files
    all_test_samples: List[Tuple[str, str, int, int, List[np.ndarray], int, bool]] = []
    gt_images_count = 0
    total_gt_polygons = 0
    resolutions_seen = set()
    skipped_samples = []

    print("\nScanning test dataset integrity and ground truth annotations...")
    for img_path in image_paths:
        bname = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(test_labels_dir, f"{bname}.txt")

        img = cv2.imread(img_path)
        if img is None:
            skipped_samples.append({"file": img_path, "reason": "Failed to read image"})
            continue

        h, w = img.shape[:2]
        resolutions_seen.add((w, h))

        gt_polygons, num_gt_objs = parse_yolo_polygons(
            lbl_path, target_class_id, image_w=w, image_h=h
        )

        has_gt = len(gt_polygons) > 0
        if has_gt:
            gt_images_count += 1
            total_gt_polygons += num_gt_objs

        all_test_samples.append((img_path, lbl_path, w, h, gt_polygons, num_gt_objs, has_gt))

    print(f"Total test images:                           {total_test_images}")
    print(f"Total test label files:                      {total_test_labels}")
    print(f"Missing image-label pairs:                   {missing_labels + orphaned_labels}")
    print(f"Images containing Class 5 ground truth:      {gt_images_count}")
    print(f"Total Class 5 ground truth polygons:         {total_gt_polygons}")
    print(f"Native resolutions present:                  {sorted(list(resolutions_seen))}")

    # 4. Inference across complete test dataset
    print(f"\nRunning model inference on all {total_test_images} test images at conf=0.40...")
    images_with_pred = 0
    images_without_pred = 0
    images_gt_detected = 0
    images_gt_missed = 0
    images_zero_overlap = 0
    images_fp_non_gt = 0

    total_gt_pixels = 0
    total_pred_pixels = 0
    total_intersection_pixels = 0
    total_union_pixels = 0

    per_image_results: List[Dict[str, Any]] = []

    progress_step = max(1, total_test_images // 10)

    for idx, (img_path, lbl_path, w, h, gt_polygons, num_gt_objs, has_gt) in enumerate(all_test_samples, 1):
        if idx % progress_step == 0 or idx == total_test_images:
            print(f"  Evaluated {idx}/{total_test_images} images...", flush=True)

        filename = os.path.basename(img_path)

        pred_mask, num_pred_objs, conf_scores = predict_canal_mask(
            model, img_path, target_class_id, conf_threshold, retina_masks, h, w
        )

        has_pred = num_pred_objs > 0 or cv2.countNonZero(pred_mask) > 0
        if has_pred:
            images_with_pred += 1
        else:
            images_without_pred += 1

        gt_mask = create_ground_truth_mask(gt_polygons, h, w)
        metrics = compute_segmentation_metrics(gt_mask, pred_mask)

        # Track pixel totals across the evaluation set
        total_gt_pixels += metrics["gt_pixels"]
        total_pred_pixels += metrics["pred_pixels"]
        total_intersection_pixels += metrics["intersection"]
        total_union_pixels += metrics["union"]

        if has_gt:
            if has_pred and metrics["intersection"] > 0:
                images_gt_detected += 1
                status = "SUCCESS"
            elif has_pred and metrics["intersection"] == 0:
                images_zero_overlap += 1
                images_gt_missed += 1
                status = "ZERO_OVERLAP"
            else:
                images_gt_missed += 1
                status = "MISSED (FN)"

            per_image_results.append({
                "image": filename,
                "dimensions": f"{w}x{h}",
                "has_gt": True,
                "has_pred": has_pred,
                "status": status,
                "gt_polygons_count": num_gt_objs,
                "pred_instances_count": num_pred_objs,
                "conf_scores": conf_scores,
                "gt_pixels": metrics["gt_pixels"],
                "pred_pixels": metrics["pred_pixels"],
                "intersection": metrics["intersection"],
                "union": metrics["union"],
                "iou": metrics["iou"],
                "dice": metrics["dice"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
            })
        else:
            if has_pred:
                images_fp_non_gt += 1

    # 5. Compute Metrics on GT Evaluation Set (N = 21)
    if len(per_image_results) > 0:
        mean_iou = float(np.mean([r["iou"] for r in per_image_results]))
        mean_dice = float(np.mean([r["dice"] for r in per_image_results]))
    else:
        mean_iou = 0.0
        mean_dice = 0.0

    if total_pred_pixels > 0:
        agg_precision = total_intersection_pixels / total_pred_pixels
    else:
        agg_precision = 1.0 if total_gt_pixels == 0 else 0.0

    if total_gt_pixels > 0:
        agg_recall = total_intersection_pixels / total_gt_pixels
    else:
        agg_recall = 1.0 if total_pred_pixels == 0 else 0.0

    denom_f1 = agg_precision + agg_recall
    if denom_f1 > 0:
        agg_f1 = 2.0 * agg_precision * agg_recall / denom_f1
    else:
        agg_f1 = 0.0

    if total_union_pixels > 0:
        agg_iou = total_intersection_pixels / total_union_pixels
    else:
        agg_iou = 1.0 if (total_gt_pixels == 0 and total_pred_pixels == 0) else 0.0

    # 6. Load Baseline for Comparison
    baseline_data = None
    if os.path.exists(baseline_json_path):
        try:
            with open(baseline_json_path, "r", encoding="utf-8") as f:
                baseline_data = json.load(f)
        except Exception as exc:
            print(f"[Warning] Could not load baseline JSON: {exc}")

    # 7. Print Detailed Report to Console
    print("\n" + "=" * 75)
    print("A. DATASET INTEGRITY")
    print("=" * 75)
    print(f"Total test images:                           {total_test_images}")
    print(f"Total test label files:                      {total_test_labels}")
    print(f"Missing / invalid label pairs:               {missing_labels + orphaned_labels}")
    print(f"GT images containing Class 5:                {gt_images_count}")
    print(f"Total Class 5 GT polygons:                   {total_gt_polygons}")
    print(f"Image resolutions present:                   {sorted(list(resolutions_seen))}")

    print("\n" + "=" * 75)
    print("B. PREDICTION STATISTICS (Complete Test Set, N = 1,580)")
    print("=" * 75)
    print(f"Images with predictions:                     {images_with_pred}")
    print(f"Images without predictions:                  {images_without_pred}")
    print(f"GT images successfully detected (Overlap>0): {images_gt_detected}")
    print(f"GT images missed (FN):                       {images_gt_missed}")
    print(f"Images with prediction on non-GT slices (FP):{images_fp_non_gt}")
    print(f"Invalid / skipped samples:                   {len(skipped_samples)}")

    print("\n" + "=" * 75)
    print("C. PIXEL-LEVEL METRICS (Ground-Truth Test Set, N = 21)")
    print("=" * 75)
    print(f"Total ground truth canal pixels:             {total_gt_pixels:,}")
    print(f"Total predicted canal pixels:                {total_pred_pixels:,}")
    print(f"Total intersection pixels:                   {total_intersection_pixels:,}")
    print(f"Total union pixels:                          {total_union_pixels:,}")
    print(f"Aggregate Pixel Precision:                   {agg_precision:.6f}")
    print(f"Aggregate Pixel Recall:                      {agg_recall:.6f}")
    print(f"Aggregate Pixel F1:                          {agg_f1:.6f}")
    print(f"Aggregate Pixel IoU:                         {agg_iou:.6f}")
    print(f"Mean Per-Image IoU:                          {mean_iou:.6f}")
    print(f"Mean Per-Image Dice:                         {mean_dice:.6f}")

    print("\n" + "=" * 115)
    print("D. PER-IMAGE RESULTS (Test Ground-Truth Samples, N = 21)")
    print("=" * 115)
    print(f"{'Image':<45} | {'GT Pix':<9} | {'Pred Pix':<9} | {'Overlap':<8} | {'IoU':<7} | {'Dice':<7} | {'Prec':<7} | {'Rec':<7} | {'Status':<12}")
    print("-" * 115)
    for r in per_image_results:
        img_short = r['image'][:43] + ".." if len(r['image']) > 45 else r['image']
        print(
            f"{img_short:<45} | {r['gt_pixels']:<9,d} | {r['pred_pixels']:<9,d} | {r['intersection']:<8,d} | "
            f"{r['iou']:<7.4f} | {r['dice']:<7.4f} | {r['precision']:<7.4f} | {r['recall']:<7.4f} | {r['status']:<12}"
        )
    print("=" * 115)

    # 8. Comparison Table
    print("\n" + "=" * 80)
    print("E. COMPARISON WITH EXISTING BASELINE (conf = 0.25 vs conf = 0.40)")
    print("=" * 80)
    if baseline_data:
        b_agg = baseline_data.get("aggregate_metrics", {})
        b_stats = baseline_data.get("dataset_statistics", {})
        b_prec = b_agg.get("aggregate_precision", 0.0)
        b_rec = b_agg.get("aggregate_recall", 0.0)
        b_f1 = b_agg.get("aggregate_f1", 0.0)
        b_miou = b_agg.get("mean_per_image_iou", 0.0)
        b_mdice = b_agg.get("mean_per_image_dice", 0.0)
        b_missed = b_stats.get("missed_predictions_fn", 0)
        b_tp = b_stats.get("successful_predictions_tp", 0)

        diff_prec = agg_precision - b_prec
        diff_rec = agg_recall - b_rec
        diff_f1 = agg_f1 - b_f1
        diff_miou = mean_iou - b_miou
        diff_mdice = mean_dice - b_mdice
        diff_missed = images_gt_missed - b_missed

        print(f"{'Metric':<30} | {'Baseline (0.25)':<16} | {'Selected (0.40)':<16} | {'Delta':<12}")
        print("-" * 80)
        print(f"{'Aggregate Precision':<30} | {b_prec:<16.6f} | {agg_precision:<16.6f} | {diff_prec:+12.6f}")
        print(f"{'Aggregate Recall':<30} | {b_rec:<16.6f} | {agg_recall:<16.6f} | {diff_rec:+12.6f}")
        print(f"{'Aggregate F1':<30} | {b_f1:<16.6f} | {agg_f1:<16.6f} | {diff_f1:+12.6f}")
        print(f"{'Mean Per-Image IoU':<30} | {b_miou:<16.6f} | {mean_iou:<16.6f} | {diff_miou:+12.6f}")
        print(f"{'Mean Per-Image Dice':<30} | {b_mdice:<16.6f} | {mean_dice:<16.6f} | {diff_mdice:+12.6f}")
        print(f"{'GT Images Detected (TP)':<30} | {b_tp:<16d} | {images_gt_detected:<16d} | {images_gt_detected - b_tp:+12d}")
        print(f"{'GT Images Missed (FN)':<30} | {b_missed:<16d} | {images_gt_missed:<16d} | {diff_missed:+12d}")
        print("=" * 80)

    # 9. Construct JSON Payload
    elapsed = round(time.time() - start_time, 2)
    output_json = {
        "metadata": {
            "experiment": "Mandibular Canal Held-Out Test Evaluation",
            "model_path": model_path,
            "dataset_path": test_images_dir,
            "confidence_threshold": conf_threshold,
            "threshold_source": "Locked Best Validation Threshold",
            "retina_masks": retina_masks,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "execution_time_seconds": elapsed,
            "python_version": sys.version,
            "ultralytics_version": ultralytics.__version__,
        },
        "dataset_integrity": {
            "total_test_images_scanned": total_test_images,
            "total_test_label_files": total_test_labels,
            "missing_or_orphaned_pairs": missing_labels + orphaned_labels,
            "images_containing_canal_gt": gt_images_count,
            "total_gt_polygons": total_gt_polygons,
            "resolutions_present": [f"{w}x{h}" for (w, h) in sorted(list(resolutions_seen))],
            "skipped_samples": skipped_samples,
        },
        "prediction_statistics": {
            "images_with_predictions": images_with_pred,
            "images_without_predictions": images_without_pred,
            "gt_images_detected_overlap_gt_zero": images_gt_detected,
            "gt_images_missed_fn": images_gt_missed,
            "gt_images_zero_overlap": images_zero_overlap,
            "non_gt_images_with_prediction_fp": images_fp_non_gt,
        },
        "pixel_summary": {
            "total_gt_pixels": total_gt_pixels,
            "total_pred_pixels": total_pred_pixels,
            "total_intersection_pixels": total_intersection_pixels,
            "total_union_pixels": total_union_pixels,
        },
        "aggregate_metrics": {
            "aggregate_precision": round(agg_precision, 6),
            "aggregate_recall": round(agg_recall, 6),
            "aggregate_f1": round(agg_f1, 6),
            "aggregate_iou": round(agg_iou, 6),
            "mean_per_image_iou": round(mean_iou, 6),
            "mean_per_image_dice": round(mean_dice, 6),
        },
        "per_image_results": per_image_results,
        "baseline_comparison": {
            "baseline_threshold": 0.25,
            "selected_threshold": 0.40,
            "delta_aggregate_precision": round(diff_prec, 6) if baseline_data else None,
            "delta_aggregate_recall": round(diff_rec, 6) if baseline_data else None,
            "delta_aggregate_f1": round(diff_f1, 6) if baseline_data else None,
            "delta_mean_per_image_iou": round(diff_miou, 6) if baseline_data else None,
            "delta_mean_per_image_dice": round(diff_mdice, 6) if baseline_data else None,
            "delta_missed_gt_images": diff_missed if baseline_data else None,
        },
    }

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(output_json, f, indent=2, cls=NumpyEncoder)
        f.flush()
        os.fsync(f.fileno())

    print(f"\nSaved test evaluation JSON report to:\n{output_json_path}\n")
    return output_json


if __name__ == "__main__":
    run_test_evaluation()
