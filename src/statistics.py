from __future__ import annotations

import numpy as np
from scipy import stats


def pooled_paired_summary(baseline, adapted) -> dict:
    """Original pooled paired analysis across image-condition rows.

    This intentionally does not model repeated source images; callers must
    label it accordingly.
    """
    baseline = np.asarray(baseline, dtype=float)
    adapted = np.asarray(adapted, dtype=float)
    differences = adapted - baseline
    n = len(differences)
    mean = float(differences.mean())
    std = float(differences.std(ddof=1))
    standard_error = std / np.sqrt(n)
    t_stat, t_p = stats.ttest_rel(adapted, baseline)
    if np.any(differences != 0):
        wilcoxon_w, wilcoxon_p = stats.wilcoxon(adapted, baseline)
    else:
        wilcoxon_w, wilcoxon_p = float("nan"), float("nan")
    return {
        "n_image_condition_observations": n,
        "mean_paired_difference": mean,
        "pooled_paired_95_ci": [
            mean - 1.96 * standard_error,
            mean + 1.96 * standard_error,
        ],
        "paired_t": float(t_stat),
        "paired_t_p": float(t_p),
        "wilcoxon_w": float(wilcoxon_w),
        "wilcoxon_p": float(wilcoxon_p),
        "cohens_d": mean / std if std else float("nan"),
        "source_image_clustering_modelled": False,
    }
