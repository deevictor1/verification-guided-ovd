from __future__ import annotations

import math

import torch
from torchvision.ops import box_iou

from .config import COCO_MAP


def match_detections_to_ground_truth(boxes, labels, image_id: int, coco_gt,
                                     iou_threshold: float = 0.5) -> list[bool]:
    """Same-category correctness with greedy one-to-one claiming."""
    if len(boxes) == 0:
        return []
    correct = [False] * len(boxes)
    claimed = set()
    for category in dict.fromkeys(labels):
        category_id = COCO_MAP.get(category)
        if category_id is None:
            continue
        annotations = coco_gt.loadAnns(
            coco_gt.getAnnIds(imgIds=[image_id], catIds=[category_id])
        )
        if not annotations:
            continue
        gt_boxes = torch.tensor([
            [a["bbox"][0], a["bbox"][1],
             a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
            for a in annotations
        ], dtype=torch.float32, device=boxes.device)
        for index in [i for i, label in enumerate(labels) if label == category]:
            ious = box_iou(boxes[index].unsqueeze(0), gt_boxes)[0]
            best_iou, best_gt = ious.max(0)
            key = (category, int(best_gt.item()))
            if float(best_iou.item()) >= iou_threshold and key not in claimed:
                correct[index] = True
                claimed.add(key)
    return correct


def reliability_summary(records: list[dict]) -> dict:
    """Summarise records containing verified, correct and joint_score."""
    from scipy.stats import chi2_contingency
    from sklearn.metrics import average_precision_score, roc_auc_score

    verified = [r for r in records if r["verified"]]
    rejected = [r for r in records if not r["verified"]]
    v_correct = sum(bool(r["correct"]) for r in verified)
    r_correct = sum(bool(r["correct"]) for r in rejected)
    v_precision = v_correct / len(verified) if verified else float("nan")
    r_precision = r_correct / len(rejected) if rejected else float("nan")
    table = [[len(rejected) - r_correct, r_correct],
             [len(verified) - v_correct, v_correct]]
    chi_square = float(chi2_contingency(table)[0])
    odds_ratio = (
        (v_correct * (len(rejected) - r_correct)) /
        ((len(verified) - v_correct) * r_correct)
    )
    labels = [int(bool(r["correct"])) for r in records]
    scores = [float(r["joint_score"]) for r in records]
    return {
        "detections": len(records),
        "verified_correct": v_correct,
        "verified_total": len(verified),
        "verified_precision": v_precision,
        "rejected_correct": r_correct,
        "rejected_total": len(rejected),
        "rejected_precision": r_precision,
        "odds_ratio": odds_ratio,
        "chi_square": chi_square,
        "cohens_h": 2 * math.asin(math.sqrt(v_precision))
        - 2 * math.asin(math.sqrt(r_precision)),
        "auc_roc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
    }
