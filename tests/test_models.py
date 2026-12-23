import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src import models


def textured_image(seed=0, size=400):
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 255, (size // 8, size // 8, 3), dtype=np.uint8)
    return np.kron(coarse, np.ones((8, 8, 1), dtype=np.uint8))


def test_sift_finds_copied_region_and_marks_both_sides():
    image = textured_image()
    image[260:360, 250:350] = image[40:140, 30:130]
    masks = models.SiftCopyMoveDetector().predict(image)
    assert len(masks) >= 1
    assert masks[0].shape == image.shape[:2]
    assert masks[0][90, 80] == 1 and masks[0][310, 300] == 1


def test_sift_threshold_filters_weak_instances():
    image = textured_image()
    image[260:360, 250:350] = image[40:140, 30:130]
    assert models.SiftCopyMoveDetector().predict(image, min_inliers=10**6) == []


def test_sift_returns_empty_on_flat_image():
    assert models.SiftCopyMoveDetector().find_instances(np.zeros((64, 64, 3), dtype=np.uint8)) == []


def test_sift_scales_masks_back_to_original_size():
    image = np.repeat(np.repeat(textured_image(), 3, axis=0), 3, axis=1)
    image[780:1080, 750:1050] = image[120:420, 90:390]
    masks = models.SiftCopyMoveDetector(max_side=512).predict(image)
    assert masks and masks[0].shape == image.shape[:2]


def test_all_authentic_predicts_nothing():
    assert models.AllAuthenticBaseline().predict(np.zeros((4, 4, 3), dtype=np.uint8)) == []


def test_unet_output_matches_input_and_trains():
    torch.manual_seed(0)
    model = models.ResNetUNet(pretrained=False)
    images = torch.rand(4, 3, 64, 64)
    targets = torch.zeros(4, 1, 64, 64)
    targets[:, :, 16:32, 16:32] = 1
    assert model(images).shape == targets.shape

    loader = DataLoader(TensorDataset(images, targets), batch_size=2)
    history = models.train_unet(model, loader, loader, epochs=2, lr=1e-3, device="cpu")
    assert len(history) == 2

    probabilities = models.predict_probabilities(model, loader, "cpu")
    assert probabilities.shape == (4, 64, 64) and probabilities.dtype == np.uint8


def test_masks_from_probability_resizes_and_filters_small_areas():
    probability = np.zeros((10, 10), dtype=np.uint8)
    probability[2:5, 2:5] = 255
    masks = models.masks_from_probability(probability, (100, 200), threshold=0.5)
    assert len(masks) == 1 and masks[0].shape == (100, 200)
    assert models.masks_from_probability(probability, (100, 200), min_area_share=0.5) == []
    assert models.masks_from_probability(np.zeros((10, 10), dtype=np.uint8), (100, 200)) == []
