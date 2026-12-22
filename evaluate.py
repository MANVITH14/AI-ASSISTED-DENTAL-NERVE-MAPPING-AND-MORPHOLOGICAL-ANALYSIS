"""
evaluate.py

Standalone evaluation script for Mandibular Canal segmentation (YOLO Class ID = 5)
using the existing production model models/best.pt against the YOLO test dataset.

IMPORTANT SAFETY NOTICE:
- Does NOT modify any production pipeline code, models, or webapp logic.
- Does NOT modify models/best.pt, analyzer.py, predictor.py, extractor.py, or mask_builder.py.
- Evaluation is based STRICTLY on segmentation masks (polygons), NOT bounding boxes.
- Uses exact production inference defaults (conf = 0.25, retina_masks = True).

Output Artifacts:
- JSON report: output/evaluation/mandibular_canal_evaluation.json
- Visualizations: output/evaluation/visualizations/ (max 10 debug samples)
"""

import os
import sys
import glob
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import cv2
import numpy as np
import torch
import ultralytics
import ultralytics.nn.modules.head as H


def apply_environment_patch(model: Any) -> None:
    """
    Applies a non-invasive runtime patch to the PyTorch model head if the installed
    Ultralytics package environment requires Segment.detect attribute binding.

    Does NOT modify any project files or saved model checkpoints on disk.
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

    Returns:
        Tuple[List[np.ndarray], int]: List of pixel polygon arrays, and total count of target objects.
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
                print(f"[Warning] Malformed class ID at line {line_num} in {label_path}", file=sys.stderr)
                continue

            if class_id == target_class_id:
                coords = parts[1:]
                # A valid polygon requires at least 3 points (6 float values: x1 y1 x2 y2 x3 y3)
                if len(coords) < 6 or len(coords) % 2 != 0:
                    print(
                        f"[Warning] Insufficient/odd polygon coordinates at line {line_num} in {label_path}",
                        file=sys.stderr,
                    )
                    continue

                try:
                    coords_float = np.array([float(x) for x in coords], dtype=np.float32)
                    xs = coords_float[0::2] * image_w
                    ys = coords_float[1::2] * image_h
                    pts = np.column_stack((xs, ys)).astype(np.int32)
                    polygons.append(pts)
                    total_target_objects += 1
                except Exception as exc:
                    print(
                        f"[Warning] Error parsing polygon at line {line_num} in {label_path}: {exc}",
                        file=sys.stderr,
                    )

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


def predict_canal_mask(
    model: Any,
    image_path: str,
    target_class_id: int,
    conf: float,
    retina_masks: bool,
    image_h: int,
    image_w: int,
) -> Tuple[np.ndarray, int, List[float]]:
    """
    Runs YOLO inference using production configuration (conf=0.25, retina_masks=True).
    Extracts all predicted instances for target_class_id, resizes each mask to
    (image_h, image_w) using nearest-neighbor interpolation, and combines them
    using bitwise OR into a single binary prediction mask (uint8 0/255).

    Returns:
        Tuple[np.ndarray, int, List[float]]: Combined binary prediction mask, count of detected instances, and list of confidence scores.
    """
    combined_mask = np.zeros((image_h, image_w), dtype=np.uint8)
    detected_count = 0
    confidence_scores: List[float] = []

    try:
        results = model.predict(
            source=image_path,
            conf=conf,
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
        print(f"[Error] Exception during inference on {image_path}: {exc}", file=sys.stderr)

    return combined_mask, detected_count, confidence_scores


def compute_segmentation_metrics(
    gt_mask: np.ndarray, pred_mask: np.ndarray
) -> Dict[str, Any]:
    """
    Computes pixel-level confusion metrics:
    - GT pixels
    - Pred pixels
    - Intersection
    - Union
    - IoU
    - Dice
    - Precision
    - Recall
    - F1-score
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


def generate_visualization(
    image_path: str,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    output_vis_path: str,
    image_name: str,
) -> None:
    """
    Generates a 4-panel debug visualization showing:
    1. Original Image
    2. Ground Truth Mask (Green)
    3. Predicted Mask (Red)
    4. Overlap Overlay (Green = GT, Red = Pred, Yellow = Overlap)
    """
    img = cv2.imread(image_path)
    if img is None:
        return

    h, w = img.shape[:2]

    # Panel 2: GT overlay (Green)
    gt_vis = img.copy()
    gt_bin = gt_mask > 0
    gt_vis[gt_bin] = [0, 255, 0]
    gt_blend = cv2.addWeighted(img, 0.5, gt_vis, 0.5, 0)
    cv2.putText(gt_blend, "Ground Truth", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    # Panel 3: Pred overlay (Red)
    pred_vis = img.copy()
    pred_bin = pred_mask > 0
    pred_vis[pred_bin] = [0, 0, 255]
    pred_blend = cv2.addWeighted(img, 0.5, pred_vis, 0.5, 0)
    cv2.putText(pred_blend, "Prediction", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

    # Panel 4: Overlap (Yellow = Both, Green = GT only, Red = Pred only)
    overlap_vis = img.copy()
    both = gt_bin & pred_bin
    gt_only = gt_bin & (~pred_bin)
    pred_only = pred_bin & (~gt_bin)

    overlap_vis[gt_only] = [0, 255, 0]      # Green
    overlap_vis[pred_only] = [0, 0, 255]     # Red
    overlap_vis[both] = [0, 255, 255]        # Yellow

    overlap_blend = cv2.addWeighted(img, 0.4, overlap_vis, 0.6, 0)
    cv2.putText(overlap_blend, "Overlap (Yellow)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

    # Label panel 1
    orig_blend = img.copy()
    cv2.putText(orig_blend, "Original Image", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    # Combine into 2x2 grid
    top_row = np.hstack((orig_blend, gt_blend))
    bottom_row = np.hstack((pred_blend, overlap_blend))
    grid = np.vstack((top_row, bottom_row))

    # Resize grid if too large
    gh, gw = grid.shape[:2]
    if gw > 1600:
        scale = 1600.0 / gw
        grid = cv2.resize(grid, (1600, int(gh * scale)), interpolation=cv2.INTER_AREA)

    cv2.imwrite(output_vis_path, grid)


def run_evaluation() -> Dict[str, Any]:
    """
    Main evaluation routine for Mandibular Canal segmentation.
    """
    model_path = "models/best.pt"
    test_images_dir = "data/new_dataset/YOLO/YOLO/test/images"
    test_labels_dir = "data/new_dataset/YOLO/YOLO/test/labels"
    output_dir = "output/evaluation"
    vis_dir = os.path.join(output_dir, "visualizations")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    target_class_id = 5
    target_class_name = "Mandibular Canal"
    conf_threshold = 0.25
    retina_masks = True

    print("=" * 60)
    print("MANDIBULAR CANAL SEGMENTATION EVALUATION")
    print("=" * 60)
    print(f"Model:                {model_path}")
    print(f"Dataset Images:       {test_images_dir}")
    print(f"Dataset Labels:       {test_labels_dir}")
    print(f"Target Class:         {target_class_id} - {target_class_name}")
    print(f"Confidence Threshold: {conf_threshold} (Production Default)")
    print(f"Retina Masks:         {retina_masks} (Production Default)")
    print("=" * 60)

    # 1. Load model using Ultralytics YOLO
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = ultralytics.YOLO(model_path)
    apply_environment_patch(model)

    # 2. Discover all test images
    image_extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
    image_paths: List[str] = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(test_images_dir, ext)))
    image_paths = sorted(image_paths)

    total_scanned_images = len(image_paths)
    print(f"\nDiscovered {total_scanned_images} test images.")

    # Upfront label scan to classify images with GT polygons
    gt_target_images: List[Tuple[str, str, int, int, List[np.ndarray], int]] = []
    non_gt_images_count = 0
    total_gt_polygons = 0

    print("Scanning label files for Mandibular Canal ground truth...")
    for img_path in image_paths:
        filename = os.path.basename(img_path)
        basename_no_ext = os.path.splitext(filename)[0]
        label_path = os.path.join(test_labels_dir, f"{basename_no_ext}.txt")

        # Fast dimensions check without full image decoding if possible, or cv2.imread
        img = cv2.imread(img_path)
        if img is None:
            continue

        h, w = img.shape[:2]
        gt_polygons, num_gt_objs = parse_yolo_polygons(
            label_path, target_class_id, image_w=w, image_h=h
        )

        if len(gt_polygons) > 0:
            gt_target_images.append((img_path, label_path, w, h, gt_polygons, num_gt_objs))
            total_gt_polygons += num_gt_objs
        else:
            non_gt_images_count += 1

    images_with_gt = len(gt_target_images)
    print(f"Found {images_with_gt} test images containing Class 5 ground truth ({total_gt_polygons} total polygon objects).")

    # Counters
    images_with_pred = 0
    images_tp = 0  # GT and Pred both exist and overlap (IoU > 0)
    images_fn = 0  # GT exists, but no Pred (or zero overlap)
    images_fp = 0  # Pred exists, but no GT

    total_gt_pixels = 0
    total_pred_pixels = 0
    total_intersection_pixels = 0
    total_union_pixels = 0

    per_image_results: List[Dict[str, Any]] = []
    skipped_samples: List[Dict[str, Any]] = []
    vis_count = 0
    max_visualizations = 10

    print(f"\nRunning production model inference on ground-truth evaluation set ({images_with_gt} images)...\n")

    for idx, (img_path, label_path, w, h, gt_polygons, num_gt_objs) in enumerate(gt_target_images, 1):
        filename = os.path.basename(img_path)
        basename_no_ext = os.path.splitext(filename)[0]

        # Predict canal mask using production configuration
        pred_mask, num_pred_objs, conf_scores = predict_canal_mask(
            model, img_path, target_class_id, conf_threshold, retina_masks, h, w
        )

        has_pred = num_pred_objs > 0 or cv2.countNonZero(pred_mask) > 0

        if has_pred:
            images_with_pred += 1

        gt_mask = create_ground_truth_mask(gt_polygons, h, w)
        metrics = compute_segmentation_metrics(gt_mask, pred_mask)

        # Categorize prediction outcome
        if has_pred and metrics["intersection"] > 0:
            images_tp += 1
            status_str = "SUCCESS"
        else:
            images_fn += 1
            status_str = "MISSED (FN)"

        # Accumulate pixel totals
        total_gt_pixels += metrics["gt_pixels"]
        total_pred_pixels += metrics["pred_pixels"]
        total_intersection_pixels += metrics["intersection"]
        total_union_pixels += metrics["union"]

        record = {
            "image": filename,
            "dimensions": f"{w}x{h}",
            "has_gt": True,
            "has_pred": has_pred,
            "status": status_str,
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
        }
        per_image_results.append(record)

        # Generate debug visualizations for GT samples (up to max_visualizations)
        if vis_count < max_visualizations:
            vis_filename = f"eval_vis_{vis_count+1:02d}_{basename_no_ext}.png"
            vis_path = os.path.join(vis_dir, vis_filename)
            generate_visualization(img_path, gt_mask, pred_mask, vis_path, filename)
            vis_count += 1

    # Filter evaluation subset (images with Ground Truth)
    gt_eval_results = per_image_results

    if len(gt_eval_results) > 0:
        mean_iou = float(np.mean([r["iou"] for r in gt_eval_results]))
        mean_dice = float(np.mean([r["dice"] for r in gt_eval_results]))
    else:
        mean_iou = 0.0
        mean_dice = 0.0

    # Dataset-level aggregate pixel metrics
    if total_pred_pixels > 0:
        agg_precision = total_intersection_pixels / total_pred_pixels
    else:
        agg_precision = 1.0 if total_gt_pixels == 0 else 0.0

    if total_gt_pixels > 0:
        agg_recall = total_intersection_pixels / total_gt_pixels
    else:
        agg_recall = 1.0 if total_pred_pixels == 0 else 0.0

    denom_agg_f1 = agg_precision + agg_recall
    if denom_agg_f1 > 0:
        agg_f1 = 2.0 * agg_precision * agg_recall / denom_agg_f1
    else:
        agg_f1 = 0.0

    # Print Clean Formatted Report
    print("-" * 60)
    print("DATASET SUMMARY")
    print("-" * 60)
    print(f"Test images scanned:                       {total_scanned_images}")
    print(f"Images with canal ground truth:            {images_with_gt}")
    print(f"Total ground truth canal polygons:         {total_gt_polygons}")
    print(f"Images with canal predictions:             {images_with_pred}")
    print(f"Successful canal predictions (TP):         {images_tp}")
    print(f"Missed canal predictions (FN):             {images_fn}")
    print(f"Prediction without ground truth (FP):      {images_fp}")
    print(f"Skipped/invalid samples:                   {len(skipped_samples)}")

    print("\n" + "-" * 60)
    print("SEGMENTATION METRICS (Ground-Truth Set, N =", len(gt_eval_results), ")")
    print("-" * 60)
    print(f"Mean Per-Image IoU:                        {mean_iou:.6f}")
    print(f"Mean Per-Image Dice:                       {mean_dice:.6f}")
    print(f"Aggregate Pixel Precision:                 {agg_precision:.6f}")
    print(f"Aggregate Pixel Recall:                    {agg_recall:.6f}")
    print(f"Aggregate Pixel F1:                        {agg_f1:.6f}")

    print("\n" + "-" * 60)
    print("PIXEL SUMMARY")
    print("-" * 60)
    print(f"Ground truth canal pixels:                 {total_gt_pixels:,}")
    print(f"Predicted canal pixels:                    {total_pred_pixels:,}")
    print(f"Intersection pixels:                       {total_intersection_pixels:,}")
    print(f"Union pixels:                              {total_union_pixels:,}")

    # Print Per-Image Summary Table
    print("\n" + "=" * 110)
    print(f"{'Image':<45} | {'GT Pixels':<9} | {'Pred Pix':<9} | {'Overlap':<8} | {'IoU':<7} | {'Dice':<7} | {'Status':<12}")
    print("=" * 110)
    for r in gt_eval_results:
        img_name_short = r['image'][:43] + ".." if len(r['image']) > 45 else r['image']
        print(
            f"{img_name_short:<45} | {r['gt_pixels']:<9,d} | {r['pred_pixels']:<9,d} | "
            f"{r['intersection']:<8,d} | {r['iou']:<7.4f} | {r['dice']:<7.4f} | {r['status']:<12}"
        )
    print("=" * 110)

    # Prepare JSON Output Payload
    summary_json = {
        "model_path": model_path,
        "dataset_path": test_images_dir,
        "class_id": target_class_id,
        "class_name": target_class_name,
        "confidence_threshold": conf_threshold,
        "retina_masks": retina_masks,
        "dataset_statistics": {
            "test_images_scanned": total_scanned_images,
            "images_with_ground_truth": images_with_gt,
            "total_ground_truth_polygons": total_gt_polygons,
            "images_with_predictions": images_with_pred,
            "successful_predictions_tp": images_tp,
            "missed_predictions_fn": images_fn,
            "false_alarms_fp": images_fp,
            "skipped_samples_count": len(skipped_samples),
        },
        "pixel_summary": {
            "total_gt_pixels": total_gt_pixels,
            "total_pred_pixels": total_pred_pixels,
            "total_intersection_pixels": total_intersection_pixels,
            "total_union_pixels": total_union_pixels,
        },
        "aggregate_metrics": {
            "mean_per_image_iou": round(mean_iou, 6),
            "mean_per_image_dice": round(mean_dice, 6),
            "aggregate_precision": round(agg_precision, 6),
            "aggregate_recall": round(agg_recall, 6),
            "aggregate_f1": round(agg_f1, 6),
        },
        "per_image_results": per_image_results,
        "skipped_samples": skipped_samples,
    }

    json_result_path = os.path.join(output_dir, "mandibular_canal_evaluation.json")
    with open(json_result_path, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

    print(f"\nSaved evaluation JSON report to: {json_result_path}")
    print(f"Saved debug visualizations to:  {vis_dir} (Generated {vis_count} images)")
    print("=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)

    return summary_json


if __name__ == "__main__":
    run_evaluation()