import numpy as np
import pytest

from defects import metrics


def test_aupro_is_one_for_perfect_maps_and_low_for_inverted_ones():
    masks = np.zeros((2, 40, 40), dtype=bool)
    masks[0, 5:10, 5:10] = masks[1, 20:30, 20:30] = True
    noise = np.random.default_rng(0).random(masks.shape) * 0.1
    assert metrics.aupro(masks, masks + noise) == pytest.approx(1)
    assert metrics.aupro(masks, noise - masks) == pytest.approx(0)


def test_aupro_weights_small_and_large_regions_equally():
    masks = np.zeros((1, 60, 60), dtype=bool)
    masks[0, 0:30, 0:30] = masks[0, 50:52, 50:52] = True
    found_large = np.random.default_rng(0).random(masks.shape) * 0.1
    found_large[0, 0:30, 0:30] += 1
    found_large[0, 50:52, 50:52] -= 1
    assert metrics.aupro(masks, found_large) == pytest.approx(0.5)


def test_threshold_respects_the_false_reject_target():
    scores = np.random.default_rng(0).random(200)
    threshold = metrics.threshold_for(scores, 0.02)
    assert 0 < (scores > threshold).mean() <= 0.02


def test_decisions_and_cost():
    defective = np.array([True] * 4 + [False] * 10)
    scores = np.array([0.9, 0.8, 0.7, 0.1] + [0.2] * 9 + [0.95])
    report = metrics.decisions(defective, scores, 0.5)
    assert (report["escapes"], report["falseRejects"]) == (1, 1)
    # 10 defects at 25% escapes x 100, plus 990 good parts at 10% rejects x 2.
    assert metrics.cost_per_thousand(report, 0.01, 100, 2) == pytest.approx(250 + 198)


def test_wilson_interval_is_honest_about_zero_events():
    low, high = metrics.wilson(0, 100)
    assert low == 0 and high == pytest.approx(0.037, abs=0.001)
