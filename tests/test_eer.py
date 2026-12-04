"""Checks of the EER/FAR/FRR conventions on small synthetic scores (python -m pytest tests/ or python tests/test_eer.py)."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
from common import eer  # noqa: E402
from evaluation import compute_eer  # noqa: E402


def test_separable_scores_give_zero_eer():
    # higher score = bona fide
    assert eer(np.array([2.0, 3.0, 4.0]), np.array([-1.0, 0.0, 1.0])) == 0.0
    assert 100 * compute_eer(np.array([2.0, 3.0, 4.0]), np.array([-1.0, 0.0, 1.0]))[0] == 0.0


def test_reversed_scores_give_full_error():
    assert eer(np.array([-1.0, 0.0]), np.array([2.0, 3.0])) == 100.0


def test_one_overlap():
    bona = np.array([0.5, 2.0, 3.0, 4.0])
    spoof = np.array([-1.0, 0.0, 1.0, 5.0])
    assert eer(bona, spoof) == 25.0
    assert 100 * compute_eer(bona, spoof)[0] == 25.0


def test_scorer_agreement_on_continuous_scores():
    rng = np.random.default_rng(0)
    for _ in range(200):
        bona = rng.normal(1, 1, 300)
        spoof = rng.normal(-1, 1, 900)
        a, b = eer(bona, spoof), 100 * compute_eer(bona, spoof)[0]
        # without ties, the two conventions differ by at most one trial at the crossing point
        assert abs(a - b) <= 100 * (1 / len(bona) + 1 / len(spoof)), (a, b)


def test_all_tied_scores():
    assert eer(np.zeros(10), np.zeros(30)) == 50.0


def test_far_frr_direction_at_fixed_threshold():
    bona = np.array([0.2, 0.8, 1.5])
    spoof = np.array([-0.5, 0.9, 0.1])
    thr = 0.5
    frr = np.mean(bona < thr)    # bona fide rejected
    far = np.mean(spoof >= thr)  # spoof accepted
    assert (frr, far) == (1 / 3, 1 / 3)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
