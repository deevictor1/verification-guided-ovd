from __future__ import annotations

import numpy as np
import torch

from .config import DINO_TEXT_PROMPT


class GroundingDINODetector:
    """Thin wrapper around the historical processor post-processing path."""

    def __init__(self, model, processor, device, text_threshold: float = 0.12):
        self.model = model
        self.processor = processor
        self.device = device
        self.text_threshold = text_threshold

    @classmethod
    def from_pretrained(cls, model_id: str, device, text_threshold: float = 0.12,
                        revision: str | None = None):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        kwargs = {"revision": revision} if revision else {}
        processor = AutoProcessor.from_pretrained(model_id, **kwargs)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id, **kwargs
        ).to(device)
        return cls(model, processor, device, text_threshold)

    def predict(self, image: np.ndarray):
        self.model.eval()
        with torch.no_grad():
            inputs = self.processor(
                images=image, text=DINO_TEXT_PROMPT, return_tensors="pt"
            ).to(self.device)
            outputs = self.model(**inputs)
            result = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                target_sizes=[image.shape[:2]],
                text_threshold=self.text_threshold,
            )[0]
        label_key = "text_labels" if "text_labels" in result else "labels"
        labels = [
            str(label).lower().replace(".", "").strip()
            for label in result[label_key]
        ]
        return result["boxes"], result["scores"], labels
