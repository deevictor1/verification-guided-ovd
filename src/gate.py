from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torchvision.transforms as transforms
import torchvision.transforms.functional as functional
from PIL import Image
from torchvision.ops import box_iou

from .config import COCO_MAP


@dataclass(frozen=True)
class GateConfig:
    n_views: int = 5
    matching_iou: float = 0.40
    consistency_threshold_views: int = 2
    snr_epsilon: float = 1e-4
    alpha: float = 0.40
    beta: float = 0.60
    normalised_snr_cap: float = 2.0
    calibration_percentile: float = 25.0


@dataclass(frozen=True)
class Calibration:
    snr_baseline: float
    tau: float
    eligible_detections: int


def augment(image: np.ndarray, seed: int) -> np.ndarray:
    """Reproduce Block 24's seeded photometric view generation."""
    rng = random.Random(seed * 31 + 7)
    view = Image.fromarray(image.astype(np.uint8))
    view = functional.adjust_brightness(view, 0.85 + rng.random() * 0.30)
    view = functional.adjust_contrast(view, 0.85 + rng.random() * 0.30)
    if seed % 3 == 0:
        view = functional.adjust_saturation(view, 0.80 + rng.random() * 0.40)
    elif seed % 3 == 1:
        view = transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.4))(view)
    else:
        view = functional.adjust_hue(view, -0.05 + rng.random() * 0.10)
    return np.array(view)


def compute_detections(detector, image: np.ndarray,
                       config: GateConfig = GateConfig()) -> list[dict]:
    ref_boxes, ref_scores, ref_labels = detector.predict(image)
    if len(ref_boxes) == 0:
        return []

    views = [detector.predict(augment(image, seed=v))
             for v in range(1, config.n_views)]
    detections = []
    for box, score, label in zip(ref_boxes, ref_scores, ref_labels):
        if label not in COCO_MAP:
            continue
        scores_seen = [float(score.item())]
        match_count = 1
        for view_boxes, view_scores, _ in views:
            if len(view_boxes) == 0:
                continue
            ious = box_iou(box.unsqueeze(0), view_boxes)
            max_iou, best = ious[0].max(0)
            if float(max_iou.item()) >= config.matching_iou:
                scores_seen.append(float(view_scores[best].item()))
                match_count += 1
        values = np.asarray(scores_seen, dtype=float)
        detections.append({
            "box": box,
            "label": label,
            "score_mean": float(values.mean()),
            "score_std": float(values.std()),
            "s_snr": float(values.mean() / (values.std() + config.snr_epsilon)),
            "iou_consensus": match_count / config.n_views,
            "match_count": match_count,
        })
    return detections


def joint_score(detection: dict, snr_baseline: float,
                config: GateConfig = GateConfig()) -> float:
    snr_norm = min(
        detection["s_snr"] / max(snr_baseline, 1e-6),
        config.normalised_snr_cap,
    )
    return float(
        detection["iou_consensus"] ** config.alpha * snr_norm ** config.beta
    )


def calibrate(detector, clean_images: list[np.ndarray],
              config: GateConfig = GateConfig()) -> Calibration:
    """Two-pass fixed-threshold calibration.

    Historical protocol: clean versions of the first 10 evaluation-pool
    images. This function does not make calibration disjoint.
    """
    min_consistency = config.consistency_threshold_views / config.n_views
    cached = [compute_detections(detector, image, config)
              for image in clean_images]
    eligible = [d for detections in cached for d in detections
                if d["iou_consensus"] >= min_consistency]
    if len(eligible) < 5:
        raise ValueError("Fewer than five eligible calibration detections")
    snr_baseline = float(np.percentile(
        [d["s_snr"] for d in eligible], config.calibration_percentile
    ))
    tau = float(np.percentile(
        [joint_score(d, snr_baseline, config) for d in eligible],
        config.calibration_percentile,
    ))
    return Calibration(snr_baseline, tau, len(eligible))


def apply_gate(detections: list[dict], calibration: Calibration,
               config: GateConfig = GateConfig()):
    boxes, labels, scores = [], [], []
    for detection in detections:
        score = joint_score(detection, calibration.snr_baseline, config)
        detection["joint_score"] = score
        detection["verified"] = score >= calibration.tau
        if detection["verified"]:
            boxes.append(detection["box"])
            labels.append(detection["label"])
            scores.append(score)
    return boxes, labels, scores
