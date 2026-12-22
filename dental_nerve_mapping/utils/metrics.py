import numpy as np
import torch
from typing import Dict, List, Tuple
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree


def compute_landmark_mre(
    pred: List[Tuple[float, float]],
    true: List[Tuple[float, float]],
    image_size: Tuple[int, int],
    pixel_spacing_mm: float = 0.1,
) -> Dict[str, float]:
    """
    pred/true are in pixel coordinates (x, y) for the same resolution.
    MRE is normalized by max image dim in pixels.
    SDR@{1,2,3}mm thresholds are converted from mm to pixels.
    """
    if not pred or not true:
        return {
            "mre": float("inf"),
            "mre_pixels": float("inf"),
            "sdr_1mm": 0.0,
            "sdr_2mm": 0.0,
            "sdr_3mm": 0.0,
            "detection_rate": 0.0,
        }

    min_n = min(len(pred), len(true))
    p, t = np.array(pred[:min_n], dtype=np.float32), np.array(true[:min_n], dtype=np.float32)
    dists_px = np.sqrt(np.sum((p - t) ** 2, axis=1))  # pixels
    max_dim_px = max(image_size)
    mre = float(np.mean(dists_px) / max_dim_px)

    thr_1_px = 1.0 / pixel_spacing_mm
    thr_2_px = 2.0 / pixel_spacing_mm
    thr_3_px = 3.0 / pixel_spacing_mm

    return {
        "mre": mre,
        "mre_pixels": float(np.mean(dists_px)),
        "sdr_1mm": float(np.mean(dists_px <= thr_1_px)),
        "sdr_2mm": float(np.mean(dists_px <= thr_2_px)),
        "sdr_3mm": float(np.mean(dists_px <= thr_3_px)),
        "detection_rate": min_n / max(len(pred), len(true)),
    }


def compute_segmentation_dice(pred: np.ndarray, true: np.ndarray) -> Dict[str, float]:
    p, t = pred.astype(bool), true.astype(bool)
    inter, union = (p & t).sum(), (p | t).sum()
    ps, ts = p.sum(), t.sum()
    smooth = 1e-6

    dice = (2.0 * inter + smooth) / (ps + ts + smooth)
    iou = (inter + smooth) / (union + smooth)
    tp, fp, fn = inter, ps - inter, ts - inter
    prec = tp / (tp + fp + smooth)
    rec = tp / (tp + fn + smooth)
    f1 = 2 * prec * rec / (prec + rec + smooth)

    hd = 0.0
    if ps > 0 and ts > 0:
        p_dt = distance_transform_edt(~p)
        t_dt = distance_transform_edt(~t)
        hd = max(p_dt[t].max(), t_dt[p].max())

    return {
        "dice": float(dice), "iou": float(iou),
        "precision": float(prec), "recall": float(rec),
        "f1_score": float(f1), "hausdorff": float(hd),
    }


def compute_path_error(pred_path: np.ndarray,
                        true_path: np.ndarray) -> Dict[str, float]:
    if len(pred_path) == 0 or len(true_path) == 0:
        return {"mean_distance": float("inf"), "max_distance": float("inf"),
                "std_distance": float("inf"), "rmse": float("inf")}

    tree = cKDTree(true_path)
    dists, _ = tree.query(pred_path[::2])
    return {
        "mean_distance": float(np.mean(dists)),
        "max_distance": float(np.max(dists)),
        "std_distance": float(np.std(dists)),
        "rmse": float(np.sqrt(np.mean(dists ** 2))),
    }


def evaluate_landmark_model(model, loader, device) -> Dict[str, float]:
    model.eval()
    mres, sdrs = [], {1: [], 2: [], 3: []}

    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device)
            true_lms = batch["landmarks"].numpy()
            out = model.predict_landmarks(imgs, confidence_threshold=0.0)

            for b in range(len(out["landmarks"])):
                pred, true = [], []
                for c in range(len(out["landmarks"][b])):
                    if out["landmarks"][b][c] is not None:
                        pred.append(out["landmarks"][b][c])
                        true.append(true_lms[b, c].tolist())
                if pred:
                    m = compute_landmark_mre(pred, true, (512, 512))
                    mres.append(m["mre"])
                    sdrs[1].append(m["sdr_1mm"])
                    sdrs[2].append(m["sdr_2mm"])
                    sdrs[3].append(m["sdr_3mm"])

    return {
        "mean_mre": float(np.mean(mres)) if mres else float("inf"),
        "mean_sdr_1mm": float(np.mean(sdrs[1])) if sdrs[1] else 0,
        "mean_sdr_2mm": float(np.mean(sdrs[2])) if sdrs[2] else 0,
        "mean_sdr_3mm": float(np.mean(sdrs[3])) if sdrs[3] else 0,
    }


def evaluate_nerve_model(model, loader, device) -> Dict[str, float]:
    model.eval()
    dices, ious = [], []

    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device)
            true_masks = batch["mask"].numpy()
            out = model.predict_segmentation(imgs)
            probs = out["nerve_probability"]

            for b in range(len(probs)):
                pm = probs[b] > 0.5
                tm = true_masks[b, 0] > 0.5
                m = compute_segmentation_dice(pm, tm)
                dices.append(m["dice"])
                ious.append(m["iou"])

    return {
        "mean_dice": float(np.mean(dices)) if dices else 0,
        "mean_iou": float(np.mean(ious)) if ious else 0,
    }
