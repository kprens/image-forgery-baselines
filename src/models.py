"""Assignment 1 baseline modelleri: boş tahmin, SIFT eşleştirme ve küçük bir U-Net."""
import copy
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


class AllAuthenticBaseline:
    """Her görsele `authentic` diyen en basit karşılaştırma tabanı."""

    def predict(self, rgb: np.ndarray) -> list[np.ndarray]:
        return []


@dataclass
class CopyMoveInstance:
    """Bir geometrik dönüşümle eşleşen kaynak ve hedef bölge."""

    inliers: int
    source_hull: np.ndarray
    target_hull: np.ndarray
    shape: tuple[int, int]

    def rasterize(self) -> np.ndarray:
        mask = np.zeros(self.shape, dtype=np.uint8)
        for hull in (self.source_hull, self.target_hull):
            cv2.fillConvexPoly(mask, np.round(hull).astype(np.int32), 1)
        return mask


class SiftCopyMoveDetector:
    """Görselin SIFT noktalarını kendisiyle eşleştirip kopyalanan bölgeleri arar.

    Sınırlama: SIFT tanımlayıcıları yansımaya duyarlı olduğu için aynalanmış kopyaları kaçırabilir.
    """

    def __init__(self, max_side: int = 1024, max_features: int = 6000, ratio: float = 0.6,
                 min_distance: float = 20.0, ransac_threshold: float = 3.0, min_inliers: int = 5,
                 max_instances: int = 4, margin: float = 1.15):
        self.max_side = max_side
        self.max_features = max_features
        self.ratio = ratio
        self.min_distance = min_distance
        self.ransac_threshold = ransac_threshold
        self.min_inliers = max(min_inliers, 3)
        self.max_instances = max_instances
        self.margin = margin

    def _candidate_pairs(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sift = cv2.SIFT_create(nfeatures=self.max_features, contrastThreshold=0.02)
        keypoints, descriptors = sift.detectAndCompute(gray, None)
        empty = np.empty((0, 2), dtype=np.float32)
        if descriptors is None or len(keypoints) < 3:
            return empty, empty
        matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 32})
        points = np.array([keypoint.pt for keypoint in keypoints], dtype=np.float32)
        pairs = set()
        for neighbours in matcher.knnMatch(descriptors.astype(np.float32), descriptors.astype(np.float32), k=3):
            # En yakın komşu çoğunlukla noktanın kendisidir; oran testi sonraki iki komşuyla yapılır.
            others = [match for match in neighbours if match.trainIdx != match.queryIdx]
            if len(others) < 2 or others[0].distance >= self.ratio * others[1].distance:
                continue
            query, train = others[0].queryIdx, others[0].trainIdx
            if np.linalg.norm(points[query] - points[train]) >= self.min_distance:
                pairs.add((min(query, train), max(query, train)))
        if not pairs:
            return empty, empty
        indices = np.array(sorted(pairs))
        return points[indices[:, 0]], points[indices[:, 1]]

    def _hull(self, points: np.ndarray) -> np.ndarray:
        hull = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2)
        center = hull.mean(axis=0)
        return center + (hull - center) * self.margin

    def find_instances(self, rgb: np.ndarray) -> list[CopyMoveInstance]:
        height, width = rgb.shape[:2]
        scale = min(1.0, self.max_side / max(height, width))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        source, target = self._candidate_pairs(gray)
        cv2.setRNGSeed(42)

        instances = []
        while len(source) >= self.min_inliers and len(instances) < self.max_instances:
            transform, flags = cv2.estimateAffinePartial2D(
                source, target, method=cv2.RANSAC, ransacReprojThreshold=self.ransac_threshold,
                maxIters=2000, confidence=0.99,
            )
            if transform is None:
                break
            inlier = flags.ravel().astype(bool)
            if inlier.sum() < self.min_inliers:
                break
            instances.append(CopyMoveInstance(
                inliers=int(inlier.sum()),
                source_hull=self._hull(source[inlier] / scale),
                target_hull=self._hull(target[inlier] / scale),
                shape=(height, width),
            ))
            source, target = source[~inlier], target[~inlier]
        return instances

    def predict(self, rgb: np.ndarray, min_inliers: int | None = None) -> list[np.ndarray]:
        threshold = self.min_inliers if min_inliers is None else min_inliers
        return [item.rasterize() for item in self.find_instances(rgb) if item.inliers >= threshold]


def _decoder_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class ResNetUNet(nn.Module):
    """ResNet-18 kodlayıcılı, tek çıkışlı U-Net. Sahte pikselleri tek maske olarak bulur."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.layer1, self.layer2 = encoder.layer1, encoder.layer2
        self.layer3, self.layer4 = encoder.layer3, encoder.layer4
        self.up3 = _decoder_block(512 + 256, 256)
        self.up2 = _decoder_block(256 + 128, 128)
        self.up1 = _decoder_block(128 + 64, 64)
        self.up0 = _decoder_block(64 + 64, 32)
        self.head = nn.Conv2d(32, 1, 1)

    @staticmethod
    def _merge(block: nn.Module, low: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        low = F.interpolate(low, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return block(torch.cat([low, skip], dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stem = self.stem(x)
        c1 = self.layer1(self.pool(stem))
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        out = self._merge(self.up3, c4, c3)
        out = self._merge(self.up2, out, c2)
        out = self._merge(self.up1, out, c1)
        out = self._merge(self.up0, out, stem)
        return F.interpolate(self.head(out), size=x.shape[-2:], mode="bilinear", align_corners=False)


def dice_bce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probabilities = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = (probabilities * targets).sum(dims)
    union = probabilities.sum(dims) + targets.sum(dims)
    dice = 1 - (2 * intersection + 1) / (union + 1)
    return bce + dice.mean()


def train_unet(model: nn.Module, train_loader, val_loader, epochs: int, lr: float, device: str) -> list[dict]:
    """Modeli eğitir, en düşük doğrulama kaybındaki ağırlıklara döner ve geçmişi verir."""
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best_loss, best_state, history = float("inf"), None, []
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=amp):
                loss = dice_bce_loss(model(images), targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * len(images)
        scheduler.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(device), targets.to(device)
                val_loss += dice_bce_loss(model(images), targets).item() * len(images)
        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss / max(len(train_loader.dataset), 1),
            "val_loss": val_loss / max(len(val_loader.dataset), 1),
        }
        history.append(record)
        print(record)
        if record["val_loss"] < best_loss:
            best_loss = record["val_loss"]
            best_state = copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    return history


@torch.no_grad()
def predict_probabilities(model: nn.Module, loader, device: str) -> np.ndarray:
    """Olasılık haritalarını bellek için uint8 olarak döndürür."""
    model.to(device).eval()
    batches = [
        (torch.sigmoid(model(images.to(device))).squeeze(1).cpu().numpy() * 255).astype(np.uint8)
        for images, _ in loader
    ]
    return np.concatenate(batches) if batches else np.empty((0, 0, 0), dtype=np.uint8)


def masks_from_probability(probability: np.ndarray, shape: tuple[int, int], threshold: float = 0.5,
                           min_area_share: float = 0.0) -> list[np.ndarray]:
    """Olasılık haritasını özgün boyuta taşır; alan yetersizse `authentic` kabul eder."""
    resized = cv2.resize(probability, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    mask = (resized >= threshold * 255).astype(np.uint8)
    if not mask.any() or mask.mean() < min_area_share:
        return []
    return [mask]
