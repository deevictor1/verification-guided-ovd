from __future__ import annotations

import contextlib
import io

from pycocotools.cocoeval import COCOeval

from .config import COCO_MAP


def predictions_to_coco(boxes, scores, labels, image_id: int) -> list[dict]:
    predictions = []
    for box, score, label in zip(boxes, scores, labels):
        category_id = COCO_MAP.get(label)
        if category_id is None:
            continue
        x1, y1, x2, y2 = [float(value) for value in box.tolist()]
        predictions.append({
            "image_id": image_id,
            "category_id": category_id,
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "score": float(score),
        })
    return predictions


def per_image_ap(predictions: list[dict], coco_gt, image_id: int) -> float:
    """COCO AP@[0.50:0.95] restricted to one image."""
    if not predictions:
        return 0.0
    detections = coco_gt.loadRes(predictions)
    evaluation = COCOeval(coco_gt, detections, "bbox")
    evaluation.params.imgIds = [image_id]
    with contextlib.redirect_stdout(io.StringIO()):
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    return float(evaluation.stats[0])
