#!/usr/bin/env python3
"""Run the recorded verification-gated adaptation protocol.

Historical limitations are preserved: calibration uses clean versions of the
first 10 pool images, LoRA A persists across images, and summary statistics
are pooled across repeated source images.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adaptation import adapt_one_image
from src.config import load_config
from src.corruptions import apply_corruption
from src.detector import GroundingDINODetector
from src.gate import Calibration, GateConfig, apply_gate, calibrate, compute_detections
from src.lora import inject_lora, reset_lora_b_only
from src.metrics import per_image_ap, predictions_to_coco
from src.statistics import pooled_paired_summary


def annotated_pool(coco_gt, image_dir: Path, limit: int):
    pool = []
    for path in sorted(image_dir.glob("*.jpg")):
        try:
            image_id = int(path.stem)
        except ValueError:
            continue
        if coco_gt.getAnnIds(imgIds=[image_id]):
            pool.append((image_id, path))
        if len(pool) == limit:
            break
    if len(pool) < limit:
        raise ValueError(f"Only {len(pool)} annotated images found; need {limit}")
    return pool


def load_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/paper.json")
    parser.add_argument("--use-recorded-calibration", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    gate_config = GateConfig(
        n_views=config["gate"]["n_views"],
        matching_iou=config["gate"]["matching_iou"],
        consistency_threshold_views=config["gate"]["consistency_threshold_views"],
        snr_epsilon=config["gate"]["snr_epsilon"],
        alpha=config["gate"]["spatial_weight_alpha"],
        beta=config["gate"]["snr_weight_beta"],
        normalised_snr_cap=config["gate"]["normalised_snr_cap"],
        calibration_percentile=config["gate"]["calibration_percentile"],
    )
    coco_gt = COCO(str(args.annotations))
    pool = annotated_pool(
        coco_gt, args.image_dir, config["evaluation_source_images"]
    )
    device = torch.device(args.device)
    detector = GroundingDINODetector.from_pretrained(
        config["model_id"], device,
        text_threshold=config["text_threshold"],
        revision=config["model_revision"],
    )
    injected = inject_lora(
        detector.model, device,
        rank=config["lora"]["rank"], alpha=config["lora"]["alpha"],
    )
    reset_lora_b_only(detector.model)

    if args.use_recorded_calibration:
        calibration = Calibration(
            snr_baseline=config["gate"]["recorded_snr_baseline"],
            tau=config["gate"]["recorded_tau"],
            eligible_detections=config["gate"][
                "calibration_eligible_detections_recorded"
            ],
        )
    else:
        calibration_images = [
            load_image(path)
            for _, path in pool[:config["gate"]["calibration_images"]]
        ]
        calibration = calibrate(detector, calibration_images, gate_config)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "calibration.json").write_text(json.dumps({
        "snr_baseline": calibration.snr_baseline,
        "tau": calibration.tau,
        "eligible_detections": calibration.eligible_detections,
        "calibration_image_ids": [
            image_id for image_id, _ in pool[:config["gate"]["calibration_images"]]
        ],
        "disjoint_from_evaluation": False,
        "lora_layers_injected": injected,
    }, indent=2), encoding="utf-8")
    (args.output_dir / "evaluation_image_ids.json").write_text(
        json.dumps([image_id for image_id, _ in pool], indent=2),
        encoding="utf-8",
    )

    rows = []
    output_csv = args.output_dir / "per_image_results.csv"
    fieldnames = [
        "image_id", "corruption", "severity", "baseline_ap", "adapted_ap",
        "difference", "n_verified", "adaptation_fired",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for severity in config["severities"]:
            for corruption in config["corruptions"]:
                for image_id, path in pool:
                    corrupted = apply_corruption(
                        load_image(path), image_id, corruption, severity
                    )
                    # Baseline is measured before this image's update. B is
                    # zeroed inside adapt_one_image; A retains prior values,
                    # as in the historical sequential protocol. Zero B here
                    # too so the baseline is the unadapted output for this row.
                    reset_lora_b_only(detector.model)
                    boxes, scores, labels = detector.predict(corrupted)
                    baseline_ap = per_image_ap(
                        predictions_to_coco(boxes, scores, labels, image_id),
                        coco_gt, image_id,
                    )
                    detections = compute_detections(
                        detector, corrupted, gate_config
                    )
                    verified_boxes, _, _ = apply_gate(
                        detections, calibration, gate_config
                    )
                    fired = adapt_one_image(
                        detector, corrupted, verified_boxes,
                        max_steps=config["adaptation"]["max_steps"],
                        learning_rate=config["adaptation"]["learning_rate"],
                        weight_decay=config["adaptation"]["weight_decay"],
                        gradient_clip_norm=config["adaptation"][
                            "gradient_clip_norm"
                        ],
                    )
                    if fired:
                        boxes, scores, labels = detector.predict(corrupted)
                        adapted_ap = per_image_ap(
                            predictions_to_coco(boxes, scores, labels, image_id),
                            coco_gt, image_id,
                        )
                    else:
                        adapted_ap = baseline_ap
                    row = {
                        "image_id": image_id,
                        "corruption": corruption,
                        "severity": severity,
                        "baseline_ap": baseline_ap,
                        "adapted_ap": adapted_ap,
                        "difference": adapted_ap - baseline_ap,
                        "n_verified": len(verified_boxes),
                        "adaptation_fired": fired,
                    }
                    rows.append(row)
                    writer.writerow(row)
                    handle.flush()

    summary = pooled_paired_summary(
        [row["baseline_ap"] for row in rows],
        [row["adapted_ap"] for row in rows],
    )
    summary["protocol_note"] = (
        "Pooled paired analysis; 200 source images repeated across conditions; "
        "calibration not disjoint; LoRA A retained across images."
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
