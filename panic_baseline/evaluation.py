from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from panic_baseline.data.panic import PANICDataset


def _entropy_from_counts(values: np.ndarray) -> float:
    vals = values[values > 0]
    if vals.size <= 1:
        return 0.0
    probs = vals / vals.sum()
    return float(-np.sum(probs * np.log(probs)))


def _compute_homogeneity_completeness_from_counts(
    pair_counts: dict[tuple[int, int], int],
    true_counts: dict[int, int],
    pred_counts: dict[int, int],
) -> tuple[float, float]:
    n = int(sum(true_counts.values()))
    if n == 0:
        return 1.0, 1.0

    h_true = _entropy_from_counts(np.array(list(true_counts.values()), dtype=np.float64))
    h_pred = _entropy_from_counts(np.array(list(pred_counts.values()), dtype=np.float64))

    pred_to_true: dict[int, dict[int, int]] = defaultdict(dict)
    true_to_pred: dict[int, dict[int, int]] = defaultdict(dict)
    for (g, p), c in pair_counts.items():
        pred_to_true[p][g] = pred_to_true[p].get(g, 0) + int(c)
        true_to_pred[g][p] = true_to_pred[g].get(p, 0) + int(c)

    h_true_given_pred = 0.0
    for p, p_count in pred_counts.items():
        counts = np.array(list(pred_to_true.get(p, {}).values()), dtype=np.float64)
        h_true_given_pred += (p_count / n) * _entropy_from_counts(counts)

    h_pred_given_true = 0.0
    for g, g_count in true_counts.items():
        counts = np.array(list(true_to_pred.get(g, {}).values()), dtype=np.float64)
        h_pred_given_true += (g_count / n) * _entropy_from_counts(counts)

    homogeneity = 1.0 if h_true == 0 else max(0.0, 1.0 - (h_true_given_pred / h_true))
    completeness = 1.0 if h_pred == 0 else max(0.0, 1.0 - (h_pred_given_true / h_pred))
    return float(homogeneity), float(completeness)


def _match_and_miou_from_counts(
    gt_area: dict[int, int],
    pred_area: dict[int, int],
    intersection_counts: dict[tuple[int, int], int],
) -> tuple[float, dict[int, float], dict[int, int]]:
    """Compute unknown-class mIoU with global class matching.

    - gt=0 is known/non-anomaly.
    - pred=0 is known/non-anomaly.
    - unknown classes are positive integers.
    """
    gt_classes = sorted(gt_area.keys())
    pred_classes = sorted(pred_area.keys())

    if not gt_classes:
        return 0.0, {}, {}

    gt_idx = {cid: i for i, cid in enumerate(gt_classes)}
    pred_idx = {cid: i for i, cid in enumerate(pred_classes)}

    intersections = np.zeros((len(gt_classes), len(pred_classes)), dtype=np.int64)
    for (g, p), inter in intersection_counts.items():
        i = gt_idx.get(g)
        j = pred_idx.get(p)
        if i is None or j is None:
            continue
        intersections[i, j] += int(inter)

    if len(pred_classes) == 0:
        per_class = {cid: 0.0 for cid in gt_classes}
        return 0.0, per_class, {}

    iou = np.zeros_like(intersections, dtype=np.float64)
    for i in range(len(gt_classes)):
        for j in range(len(pred_classes)):
            inter = int(intersections[i, j])
            union = int(gt_area[gt_classes[i]]) + int(pred_area[pred_classes[j]]) - inter
            if union > 0:
                iou[i, j] = inter / union

    # maximize IoU via Hungarian assignment
    rows, cols = linear_sum_assignment(-iou)

    matched_pred_for_gt: dict[int, int] = {}
    per_class: dict[int, float] = {cid: 0.0 for cid in gt_classes}
    for r, c in zip(rows, cols):
        gt_cid = gt_classes[r]
        pred_cid = pred_classes[c]
        val = float(iou[r, c])
        per_class[gt_cid] = val
        matched_pred_for_gt[gt_cid] = pred_cid

    miou = float(np.mean(list(per_class.values()))) if per_class else 0.0
    return miou, per_class, matched_pred_for_gt


def _accumulate_metrics_counts(
    gt: np.ndarray,
    pred: np.ndarray,
    gt_area: dict[int, int],
    pred_area: dict[int, int],
    intersections: dict[tuple[int, int], int],
    hom_pairs: dict[tuple[int, int], int],
    hom_true: dict[int, int],
    hom_pred: dict[int, int],
) -> int:
    gt = gt.astype(np.int64, copy=False)
    pred = pred.astype(np.int64, copy=False)

    gt_unknown = gt > 0
    pred_unknown = pred > 0
    unknown_pixels = int(gt_unknown.sum())

    if gt_unknown.any():
        g_ids, g_cnt = np.unique(gt[gt_unknown], return_counts=True)
        for gid, cnt in zip(g_ids.tolist(), g_cnt.tolist()):
            gt_area[int(gid)] = gt_area.get(int(gid), 0) + int(cnt)
            hom_true[int(gid)] = hom_true.get(int(gid), 0) + int(cnt)

        # Homogeneity/completeness uses gt-unknown region against all predicted labels.
        pairs = (gt[gt_unknown] << 32) | (pred[gt_unknown] & 0xFFFFFFFF)
        p_ids, p_cnt = np.unique(pairs, return_counts=True)
        for code, cnt in zip(p_ids.tolist(), p_cnt.tolist()):
            g = int((code >> 32) & 0xFFFFFFFF)
            p = int(code & 0xFFFFFFFF)
            hom_pairs[(g, p)] = hom_pairs.get((g, p), 0) + int(cnt)
            hom_pred[p] = hom_pred.get(p, 0) + int(cnt)

    if pred_unknown.any():
        p_ids, p_cnt = np.unique(pred[pred_unknown], return_counts=True)
        for pid, cnt in zip(p_ids.tolist(), p_cnt.tolist()):
            pred_area[int(pid)] = pred_area.get(int(pid), 0) + int(cnt)

    overlap = gt_unknown & pred_unknown
    if overlap.any():
        pairs = (gt[overlap] << 32) | (pred[overlap] & 0xFFFFFFFF)
        pair_ids, pair_cnt = np.unique(pairs, return_counts=True)
        for code, cnt in zip(pair_ids.tolist(), pair_cnt.tolist()):
            g = int((code >> 32) & 0xFFFFFFFF)
            p = int(code & 0xFFFFFFFF)
            intersections[(g, p)] = intersections.get((g, p), 0) + int(cnt)

    return unknown_pixels


def evaluate_unknown_semantics(gt_masks: list[np.ndarray], pred_masks: list[np.ndarray]) -> dict:
    if len(gt_masks) != len(pred_masks):
        raise ValueError("GT and prediction list lengths must match.")

    gt_area: dict[int, int] = {}
    pred_area: dict[int, int] = {}
    intersections: dict[tuple[int, int], int] = {}

    hom_pairs: dict[tuple[int, int], int] = {}
    hom_true: dict[int, int] = {}
    hom_pred: dict[int, int] = {}

    unknown_pixels = 0
    for gt, pred in zip(gt_masks, pred_masks):
        unknown_pixels += _accumulate_metrics_counts(
            gt=gt,
            pred=pred,
            gt_area=gt_area,
            pred_area=pred_area,
            intersections=intersections,
            hom_pairs=hom_pairs,
            hom_true=hom_true,
            hom_pred=hom_pred,
        )

    miou, per_class_iou, matched = _match_and_miou_from_counts(gt_area, pred_area, intersections)
    homogeneity, completeness = _compute_homogeneity_completeness_from_counts(
        pair_counts=hom_pairs,
        true_counts=hom_true,
        pred_counts=hom_pred,
    )

    return {
        "miou_unknown": float(miou),
        "homogeneity": float(homogeneity),
        "completeness": float(completeness),
        "n_images": len(gt_masks),
        "n_unknown_pixels": int(unknown_pixels),
        "per_class_iou": {str(k): float(v) for k, v in per_class_iou.items()},
        "matched_prediction_class": {str(k): int(v) for k, v in matched.items()},
    }


def _load_mask(path: Path) -> np.ndarray:
    return np.array(Image.open(path), dtype=np.int32)


def evaluate_panic_val_from_dir(panic_root: str | Path, prediction_dir: str | Path) -> dict:
    dataset = PANICDataset(panic_root, split="val")
    pred_dir = Path(prediction_dir)

    gt_area: dict[int, int] = {}
    pred_area: dict[int, int] = {}
    intersections: dict[tuple[int, int], int] = {}

    hom_pairs: dict[tuple[int, int], int] = {}
    hom_true: dict[int, int] = {}
    hom_pred: dict[int, int] = {}

    missing_predictions: list[str] = []
    shape_mismatches: list[str] = []
    unknown_pixels = 0
    num_evaluated = 0

    for sample in dataset.samples:
        if sample.semantic_path is None:
            continue

        pred_path = pred_dir / sample.output_filename
        if not pred_path.exists():
            missing_predictions.append(sample.output_filename)
            continue

        gt = _load_mask(sample.semantic_path)
        pred = _load_mask(pred_path)

        if gt.shape != pred.shape:
            shape_mismatches.append(sample.output_filename)
            continue

        unknown_pixels += _accumulate_metrics_counts(
            gt=gt,
            pred=pred,
            gt_area=gt_area,
            pred_area=pred_area,
            intersections=intersections,
            hom_pairs=hom_pairs,
            hom_true=hom_true,
            hom_pred=hom_pred,
        )
        num_evaluated += 1

    miou, per_class_iou, matched = _match_and_miou_from_counts(gt_area, pred_area, intersections)
    homogeneity, completeness = _compute_homogeneity_completeness_from_counts(
        pair_counts=hom_pairs,
        true_counts=hom_true,
        pred_counts=hom_pred,
    )

    metrics = {
        "miou_unknown": float(miou),
        "homogeneity": float(homogeneity),
        "completeness": float(completeness),
        "n_images": num_evaluated,
        "n_unknown_pixels": int(unknown_pixels),
        "per_class_iou": {str(k): float(v) for k, v in per_class_iou.items()},
        "matched_prediction_class": {str(k): int(v) for k, v in matched.items()},
    }
    metrics["num_expected"] = len([s for s in dataset.samples if s.semantic_path is not None])
    metrics["num_evaluated"] = num_evaluated
    metrics["num_missing_predictions"] = len(missing_predictions)
    metrics["num_shape_mismatches"] = len(shape_mismatches)
    metrics["missing_predictions"] = missing_predictions
    metrics["shape_mismatches"] = shape_mismatches
    return metrics
