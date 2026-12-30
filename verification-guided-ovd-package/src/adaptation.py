from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torchvision.ops import box_iou

from .config import DINO_TEXT_PROMPT
from .lora import reset_lora_b_only


def confidence_loss(detector, image: np.ndarray, verified_boxes: list):
    if not verified_boxes:
        return None
    inputs = detector.processor(
        images=image, text=DINO_TEXT_PROMPT, return_tensors="pt"
    ).to(detector.device)
    outputs = detector.model(**inputs)
    scores = outputs.logits.sigmoid().max(dim=-1).values[0]
    height, width = image.shape[:2]
    cxcywh = outputs.pred_boxes[0]
    cx, cy = cxcywh[:, 0] * width, cxcywh[:, 1] * height
    box_width, box_height = cxcywh[:, 2] * width, cxcywh[:, 3] * height
    predicted = torch.stack([
        cx - box_width / 2, cy - box_height / 2,
        cx + box_width / 2, cy + box_height / 2,
    ], dim=-1)
    verified = torch.stack(verified_boxes).to(detector.device)
    with torch.no_grad():
        best_iou, best_query = box_iou(verified, predicted.detach()).max(dim=1)
    valid = best_iou > 0.25
    if int(valid.sum().item()) == 0:
        return None
    return -scores[best_query[valid]].mean()


def adapt_one_image(detector, image: np.ndarray, verified_boxes: list,
                    max_steps: int = 5, learning_rate: float = 1e-4,
                    weight_decay: float = 1e-4,
                    gradient_clip_norm: float = 1.0) -> bool:
    """Apply the recorded sequential protocol to one image.

    B is zeroed and AdamW is renewed. A is intentionally not reset.
    """
    reset_lora_b_only(detector.model)
    if not verified_boxes:
        return False
    optimizer = torch.optim.AdamW(
        [p for p in detector.model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    fired = False
    detector.model.train()
    for _ in range(max_steps):
        optimizer.zero_grad()
        loss = confidence_loss(detector, image, verified_boxes)
        if loss is None or not loss.requires_grad:
            continue
        loss.backward()
        nn.utils.clip_grad_norm_(
            [p for p in detector.model.parameters() if p.requires_grad],
            max_norm=gradient_clip_norm,
        )
        optimizer.step()
        fired = True
    detector.model.eval()
    return fired
