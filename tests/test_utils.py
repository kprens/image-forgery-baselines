import numpy as np
import pandas as pd
import pytest

from src import metric, utils


def rect(top, left, shape=(64, 64)):
    mask = np.zeros(shape, dtype=np.uint8)
    mask[top:top + 10, left:left + 10] = 1
    return mask


def test_image_score_matches_official_score_through_rle():
    truth_a = np.stack([rect(0, 0), rect(30, 30)])
    truth_b = np.stack([rect(10, 10)])
    cases = [
        ([], None),
        ([rect(0, 0)], None),
        ([], truth_a),
        ([rect(0, 0)], truth_a),
        ([rect(30, 30), rect(0, 0), rect(50, 50)], truth_a),
        ([rect(12, 12)], truth_b),
    ]
    for predictions, truth in cases:
        label = "authentic" if truth is None else metric.rle_encode(list(truth))
        shape = "authentic" if truth is None else "[64, 64]"
        solution = pd.DataFrame({"row_id": [0], "annotation": [label], "shape": [shape]})
        submission = pd.DataFrame({"row_id": [0], "annotation": [utils.to_annotation(predictions)]})
        official = metric.score(solution, submission, "row_id")
        assert utils.image_score(predictions, truth) == pytest.approx(official)


def test_evaluate_reports_overall_and_group_scores(tmp_path):
    path = tmp_path / "1.npy"
    np.save(path, np.stack([rect(0, 0)]))
    rows = pd.DataFrame({"group": ["authentic", "forged"], "case_id": ["1", "1"]})
    result = utils.evaluate(rows, {("forged", "1"): path}, lambda row: [])
    assert result == {"genel": 0.5, "gorsel": 2, "authentic": 1.0, "forged": 0.0}
