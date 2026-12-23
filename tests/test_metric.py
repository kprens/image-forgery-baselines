import doctest

import numpy as np
import pandas as pd
import pytest

from src import metric


def rect(top, left, h=10, w=10, shape=(64, 64)):
    mask = np.zeros(shape, dtype=np.uint8)
    mask[top:top + h, left:left + w] = 1
    return mask


def test_official_doctests_pass():
    result = doctest.testmod(metric, extraglobs={"pd": pd})
    assert result.attempted == 15 and result.failed == 0


def test_rle_round_trip():
    mask = rect(5, 7) | rect(30, 40)
    decoded = metric.rle_decode(metric.rle_encode([mask]), mask.shape)
    assert np.array_equal(decoded.astype(np.uint8), mask)


@pytest.mark.parametrize(
    "preds, expected",
    [
        ([rect(0, 0), rect(30, 30)], 1.0),  # iki maske de doğru
        ([rect(30, 30), rect(0, 0)], 1.0),  # sıra önemsiz (Hungarian eşleme)
        ([rect(0, 0)], 0.5),                # eksik örnek
        ([rect(0, 0), rect(30, 30), rect(50, 50)], 2 / 3),  # fazla örnek cezası
    ],
)
def test_of1_instance_matching(preds, expected):
    assert metric.oF1_score(preds, [rect(0, 0), rect(30, 30)]) == pytest.approx(expected)


def test_merging_two_regions_into_one_mask_is_penalised():
    """Bölgeleri ayırmamak, kapsama tam olsa da puan düşürür."""
    gts = [rect(0, 0), rect(30, 30)]
    assert metric.oF1_score([gts[0] | gts[1]], gts) == pytest.approx(1 / 3)


def test_wrong_image_level_decision_scores_zero():
    solution = pd.DataFrame({
        "row_id": [0, 1],
        "annotation": ["authentic", "[101, 102]"],
        "shape": ["authentic", "[720, 960]"],
    })
    submission = pd.DataFrame({"row_id": [0, 1], "annotation": ["[101, 102]", "authentic"]})
    assert metric.score(solution, submission, "row_id") == 0.0
