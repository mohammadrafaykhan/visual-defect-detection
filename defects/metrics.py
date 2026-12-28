"""Detection, localisation and decision metrics."""

import math

import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score


def ranking(defective: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    return {
        "auroc": float(roc_auc_score(defective, scores)),
        "averagePrecision": float(average_precision_score(defective, scores)),
    }


def aupro(masks: np.ndarray, maps: np.ndarray, limit: float = 0.3, steps: int = 300) -> float:
    """Area under the per-region overlap curve up to a pixel false positive rate, scaled to 0..1.

    Every defect region counts equally, so a large defect cannot hide a missed small one.
    """
    regions = []
    for mask, scores in zip(masks, maps, strict=True):
        labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
        regions += [np.sort(scores[labels == number]) for number in range(1, count + 1)]
    if not regions:
        raise ValueError("no defect regions")
    rates = np.linspace(0, limit, steps + 1)
    thresholds = np.quantile(maps[~masks], 1 - rates)
    overlap = np.mean([1 - np.searchsorted(region, thresholds, side="right") / len(region) for region in regions], 0)
    return (
        float(np.trapezoid(overlap, rates) / limit)
        if hasattr(np, "trapezoid")
        else float(np.trapz(overlap, rates) / limit)
    )


def threshold_for(good_scores: np.ndarray, false_reject_rate: float) -> float:
    """Lowest observed score that rejects at most the given share of held-out good parts."""
    return float(np.quantile(good_scores, 1 - false_reject_rate, method="higher"))


def wilson(events: int, total: int, z: float = 1.96) -> list[float]:
    """95% confidence interval for a rate."""
    rate, spread = events / total, z * z / total
    centre = (rate + spread / 2) / (1 + spread)
    margin = z * math.sqrt(rate * (1 - rate) / total + spread / (4 * total)) / (1 + spread)
    return [max(0.0, centre - margin), min(1.0, centre + margin)]


def decisions(defective: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Escapes (defects passed) and false rejects (good parts stopped) at a fixed threshold."""
    rejected = scores > threshold
    defects, good = int(defective.sum()), int((~defective).sum())
    escapes, false_rejects = int((defective & ~rejected).sum()), int((~defective & rejected).sum())
    return {
        "defects": defects,
        "good": good,
        "escapes": escapes,
        "falseRejects": false_rejects,
        "escapeRate": escapes / defects,
        "escapeRate95": wilson(escapes, defects),
        "falseRejectRate": false_rejects / good,
        "falseRejectRate95": wilson(false_rejects, good),
    }


def cost_per_thousand(report: dict, defect_rate: float, escape_cost: float, false_reject_cost: float) -> float:
    """Expected cost of 1000 parts at a real defect rate, which the balanced test set does not have."""
    escapes = defect_rate * report["escapeRate"] * escape_cost
    false_rejects = (1 - defect_rate) * report["falseRejectRate"] * false_reject_cost
    return 1000 * (escapes + false_rejects)
