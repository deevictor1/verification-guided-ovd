from __future__ import annotations

import random

import numpy as np
from imagecorruptions import corrupt

CORRUPTION_SEED_OFFSET = {
    "gaussian_noise": 1_000,
    "motion_blur": 2_000,
    "snow": 3_000,
    "contrast": 4_000,
}


def seed_for_corruption(image_id: int, corruption: str, severity: int) -> int:
    offset = CORRUPTION_SEED_OFFSET.get(corruption, 9_000)
    return (image_id * 100 + offset + severity) % (2**31)


def apply_corruption(image: np.ndarray, image_id: int, corruption: str,
                     severity: int) -> np.ndarray:
    seed = seed_for_corruption(image_id, corruption, severity)
    np.random.seed(seed)
    random.seed(seed)
    return corrupt(image, corruption_name=corruption, severity=severity)
