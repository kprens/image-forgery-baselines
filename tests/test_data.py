import numpy as np
import pandas as pd
from PIL import Image

from src import data


def build_dataset(root):
    (root / "train_images/authentic").mkdir(parents=True)
    (root / "train_images/forged").mkdir(parents=True)
    (root / "train_masks").mkdir()
    for folder, name in [("authentic", "1"), ("forged", "1"), ("forged", "2")]:
        pixels = np.random.default_rng(int(name)).integers(0, 255, (40, 60, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(root / f"train_images/{folder}/{name}.png")
    mask = np.zeros((1, 40, 60), dtype=np.uint8)
    mask[0, 5:10, 5:10] = 1
    np.save(root / "train_masks/1.npy", mask)
    np.save(root / "train_masks/2.npy", np.zeros((40, 60), dtype=np.uint8))


def test_inventory_and_mask_statistics_report_problems(tmp_path):
    build_dataset(tmp_path)
    images, masks = data.list_images(tmp_path), data.list_masks(tmp_path)
    table, pairing = data.inventory(images, masks)
    assert table.loc["forged", "gorsel"] == 2
    assert pairing["her_iki_klasorde"] == 1 and pairing["yalniz_forged"] == 1

    stats = data.image_statistics(images)
    assert stats.error.isna().all() and set(stats["mode"]) == {"RGB"}

    masks_df, heatmaps = data.mask_statistics(masks, stats)
    by_case = masks_df.set_index("case_id")
    assert by_case.loc["1", "instances"] == 1 and by_case.loc["1", "total_components"] == 1
    assert by_case.loc["2", "problem"].startswith("beklenmeyen")
    assert heatmaps["forged"].sum() > 0


def test_duplicate_groups_merge_transitively():
    stats = pd.DataFrame({
        "case_id": ["a", "b", "c", "d"],
        "md5": ["x", "x", "y", "z"],
        "dhash": ["p", "q", "q", "r"],
    })
    groups = data.duplicate_groups(stats)
    assert groups["a"] == groups["b"] == groups["c"]
    assert groups["d"] != groups["a"]


def test_supplemental_overlap_separates_shared_ids_from_shared_content():
    stats = pd.DataFrame({
        "group": ["forged", "authentic", "supplemental", "supplemental", "supplemental"],
        "case_id": ["1", "2", "1", "3", "4"],
        "md5": ["a", "b", "c", "b", "d"],
        "dhash": ["p", "q", "r", "s", "t"],
    })
    overlap = data.supplemental_overlap(stats)
    assert overlap["shared_case_ids"] == ["1"]
    assert overlap["same_content_case_ids"] == ["3"]


def test_splits_keep_groups_together_and_are_reproducible():
    group_of = {str(i): str(i // 2) for i in range(200)}
    splits = data.make_splits(group_of, seed=1)
    assert splits == data.make_splits(group_of, seed=1)
    assert set(splits.values()) == {"train", "val", "test"}
    for i in range(0, 200, 2):
        assert splits[str(i)] == splits[str(i + 1)]
    shares = pd.Series(splits).value_counts(normalize=True)
    assert abs(shares["train"] - 0.7) < 0.02


def test_dataset_keeps_tiny_regions_and_handles_authentic(tmp_path):
    build_dataset(tmp_path)
    mask = np.zeros((1, 40, 60), dtype=np.uint8)
    mask[0, 20, 30] = 1
    np.save(tmp_path / "train_masks/1.npy", mask)
    images, masks = data.list_images(tmp_path), data.list_masks(tmp_path)

    forged = images[(images.group == "forged") & (images.case_id == "1")]
    image, target = data.ForgeryDataset(forged, masks, size=16)[0]
    assert image.shape == (3, 16, 16) and target.shape == (1, 16, 16)
    assert target.sum() > 0

    authentic = images[images.group == "authentic"]
    _, target = data.ForgeryDataset(authentic, masks, size=16, augment=True)[0]
    assert target.sum() == 0
