"""Veri erişimi, keşifçi analiz hesapları, doğrulama ayrımı ve PyTorch veri kümesi."""
import hashlib
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import scipy.ndimage
import torch
from PIL import Image
from torch.utils.data import Dataset

Image.MAX_IMAGE_PIXELS = None  # Bilimsel figürlerin bir kısmı çok büyük

COMPETITION = "recodai-luc-scientific-image-forgery-detection"
IMAGE_DIRS = {
    "authentic": "train_images/authentic",
    "forged": "train_images/forged",
    "supplemental": "supplemental_images",
    "test": "test_images",
}
MASK_DIRS = {"forged": "train_masks", "supplemental": "supplemental_masks"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
WORKERS = min(4, os.cpu_count() or 1)


def locate_data() -> Path:
    """Veriyi sırasıyla açık yol, yerel data/, Kaggle girdisi ve kagglehub indirmesiyle bulur."""
    if os.environ.get("EDA_DATA_DIR"):
        return Path(os.environ["EDA_DATA_DIR"])
    local = Path("data")
    if (local / "train_images").exists():
        return local
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        found = list(kaggle_input.rglob("sample_submission.csv"))
        if found:
            return found[0].parent
    try:
        from google.colab import userdata
        os.environ["KAGGLE_API_TOKEN"] = userdata.get("KAGGLE_API_TOKEN")
    except ImportError:
        pass
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kagglehub"], check=True)
    import kagglehub
    return Path(kagglehub.competition_download(COMPETITION))


def list_images(root: Path) -> pd.DataFrame:
    records = [
        {"group": group, "case_id": path.stem, "path": path}
        for group, rel in IMAGE_DIRS.items()
        for path in sorted((root / rel).glob("*.png"))
    ]
    return pd.DataFrame(records, columns=["group", "case_id", "path"])


def list_masks(root: Path) -> dict[tuple[str, str], Path]:
    return {
        (group, path.stem): path
        for group, rel in MASK_DIRS.items()
        for path in sorted((root / rel).glob("*.npy"))
    }


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def load_masks(path: Path) -> np.ndarray:
    """(örnek sayısı, yükseklik, genişlik) biçiminde ikili maskeler döndürür."""
    return (np.load(path, allow_pickle=False) > 0).astype(np.uint8)


def inventory(images: pd.DataFrame, masks: dict) -> tuple[pd.DataFrame, dict]:
    table = images.groupby("group").size().rename("gorsel").to_frame()
    mask_counts = pd.Series(Counter(group for group, _ in masks), dtype=int)
    table["maske"] = mask_counts.reindex(table.index).fillna(0).astype(int)
    ids = {group: set(images.loc[images.group == group, "case_id"]) for group in IMAGE_DIRS}
    pairing = {
        "her_iki_klasorde": len(ids["authentic"] & ids["forged"]),
        "yalniz_forged": len(ids["forged"] - ids["authentic"]),
        "yalniz_authentic": len(ids["authentic"] - ids["forged"]),
        "maskesiz_forged": len(ids["forged"] - {c for g, c in masks if g == "forged"}),
        "gorselsiz_maske": sum(1 for g, c in masks if c not in ids[g]),
    }
    return table, pairing


def _image_stats(row: dict) -> dict:
    path = row["path"]
    result = {"group": row["group"], "case_id": row["case_id"], "bytes": path.stat().st_size, "error": None}
    try:
        result["md5"] = hashlib.md5(path.read_bytes()).hexdigest()
        with Image.open(path) as image:
            result.update(width=image.width, height=image.height, mode=image.mode)
            rgb = image.convert("RGB")
            small = np.asarray(rgb.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
            result["dhash"] = np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex()
            rgb.thumbnail((256, 256))
            pixels = np.asarray(rgb, dtype=np.float32) / 255
        result["brightness"] = float(pixels.mean())
        result["saturation"] = float((pixels.max(axis=2) - pixels.min(axis=2)).mean())
        result["white_share"] = float((pixels.min(axis=2) > 0.94).mean())
    except Exception as exc:  # Bozuk dosya analizi durdurmamalı, raporlanmalı.
        result["error"] = repr(exc)
    return result


def image_statistics(images: pd.DataFrame) -> pd.DataFrame:
    with ThreadPoolExecutor(WORKERS) as pool:
        stats = pd.DataFrame(list(pool.map(_image_stats, images.to_dict("records"))))
    stats["megapixels"] = stats.width * stats.height / 1e6
    return stats


def mask_statistics(masks: dict, stats: pd.DataFrame, heatmap_size: int = 64) -> tuple[pd.DataFrame, dict]:
    """Her maske dosyası için biçim denetimi, alan ve konum bilgilerini hesaplar."""
    heatmaps = {group: np.zeros((heatmap_size, heatmap_size)) for group in MASK_DIRS}
    sizes = stats.set_index(["group", "case_id"])[["height", "width"]]
    rows = []
    for (group, case_id), path in masks.items():
        row = {"group": group, "case_id": case_id, "problem": None}
        try:
            array = np.load(path, allow_pickle=False)
            row.update(ndim=array.ndim, dtype=str(array.dtype), non_binary=bool(((array != 0) & (array != 1)).any()))
            if array.ndim != 3:
                row["problem"] = f"beklenmeyen şekil {array.shape}"
                rows.append(row)
                continue
            instances, height, width = array.shape
            binary = array > 0
            union = binary.any(axis=0)
            areas = binary.sum(axis=(1, 2))
            row.update(
                instances=instances, height=height, width=width,
                coverage=float(union.mean()),
                min_instance_share=float(areas.min() / (height * width)),
                total_components=int(sum(scipy.ndimage.label(m)[1] for m in binary)),
                empty_instances=int((areas == 0).sum()),
                overlap_share=float((binary.sum(axis=0) > 1).sum() / max(union.sum(), 1)),
            )
            if (group, case_id) in sizes.index:
                row["size_matches_image"] = tuple(sizes.loc[(group, case_id)]) == (height, width)
            heatmaps[group] += cv2.resize(union.astype(np.float32), (heatmap_size, heatmap_size), interpolation=cv2.INTER_AREA)
        except Exception as exc:
            row["problem"] = repr(exc)
        rows.append(row)
    return pd.DataFrame(rows), heatmaps


def _pair_stats(item: tuple) -> dict:
    case_id, authentic_path, forged_path, mask_path = item
    row = {"case_id": case_id}
    try:
        authentic, forged = load_rgb(authentic_path), load_rgb(forged_path)
        row["same_shape"] = authentic.shape == forged.shape
        if not row["same_shape"]:
            return row
        diff = np.abs(authentic.astype(np.int16) - forged.astype(np.int16)).max(axis=2) > 0
        row["identical"] = not diff.any()
        row["diff_share"] = float(diff.mean())
        if mask_path is not None:
            mask = load_masks(mask_path).max(axis=0) > 0
            if mask.shape == diff.shape:
                overlap = (diff & mask).sum()
                row["recall"] = float(overlap / max(mask.sum(), 1))
                row["precision"] = float(overlap / max(diff.sum(), 1))
    except Exception as exc:
        row["error"] = repr(exc)
    return row


def pair_statistics(root: Path, images: pd.DataFrame, masks: dict) -> pd.DataFrame:
    """Aynı case_id'li authentic ve forged görsellerin piksel farkını maskeyle karşılaştırır."""
    authentic = set(images.loc[images.group == "authentic", "case_id"])
    forged = set(images.loc[images.group == "forged", "case_id"])
    items = [
        (case_id, root / IMAGE_DIRS["authentic"] / f"{case_id}.png", root / IMAGE_DIRS["forged"] / f"{case_id}.png",
         masks.get(("forged", case_id)))
        for case_id in sorted(authentic & forged)
    ]
    with ThreadPoolExecutor(WORKERS) as pool:
        pairs = pd.DataFrame(list(pool.map(_pair_stats, items)))
    for column in ["case_id", "same_shape", "identical", "diff_share", "recall", "precision", "error"]:
        if column not in pairs:
            pairs[column] = np.nan
    return pairs


def duplicate_groups(stats: pd.DataFrame) -> dict[str, str]:
    """Aynı MD5 veya dHash'e sahip case_id'leri birleşik gruplara ayırır."""
    parent: dict[str, str] = {}

    def find(item: str) -> str:
        parent.setdefault(item, item)
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for column in ["md5", "dhash"]:
        for _, part in stats.dropna(subset=[column]).groupby(column):
            members = part.case_id.unique()
            for other in members[1:]:
                parent[find(other)] = find(members[0])
    return {case_id: find(case_id) for case_id in stats.case_id.unique()}


def supplemental_overlap(stats: pd.DataFrame) -> dict:
    """Eğitim görselleriyle numarası veya içeriği çakışan supplemental görselleri bulur."""
    train = stats[stats.group.isin(["authentic", "forged"])]
    supplemental = stats[stats.group == "supplemental"]
    same_content = supplemental.md5.isin(train.md5) | supplemental.dhash.isin(train.dhash)
    return {
        "shared_case_ids": sorted(set(supplemental.case_id) & set(train.case_id)),
        "same_content_case_ids": sorted(supplemental.loc[same_content, "case_id"]),
    }


def make_splits(group_of: dict[str, str], seed: int = 42, val: float = 0.15, test: float = 0.15) -> dict[str, str]:
    """Her case_id'yi train/val/test'e atar; aynı gruptaki kimlikler ayrılmaz."""
    groups = sorted(set(group_of.values()))
    order = np.random.default_rng(seed).permutation(len(groups))
    n_test, n_val = round(len(groups) * test), round(len(groups) * val)
    labels = {}
    for rank, index in enumerate(order):
        labels[groups[index]] = "test" if rank < n_test else "val" if rank < n_test + n_val else "train"
    return {case_id: labels[group] for case_id, group in group_of.items()}


class ForgeryDataset(Dataset):
    """Görseli ve tüm örneklerin birleşik maskesini sabit boyutta döndürür."""

    def __init__(self, rows: pd.DataFrame, masks: dict, size: int = 320, augment: bool = False):
        self.rows = rows.reset_index(drop=True)
        self.masks = masks
        self.size = size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows.iloc[index]
        image = cv2.resize(load_rgb(row["path"]), (self.size, self.size), interpolation=cv2.INTER_AREA)
        target = np.zeros((self.size, self.size), dtype=np.float32)
        mask_path = self.masks.get((row["group"], row["case_id"]))
        if mask_path is not None:
            union = load_masks(mask_path).max(axis=0).astype(np.float32)
            # INTER_AREA + eşik: küçük bölgeler küçültmede kaybolmasın.
            target = (cv2.resize(union, (self.size, self.size), interpolation=cv2.INTER_AREA) > 0).astype(np.float32)
        if self.augment:
            if torch.rand(1).item() < 0.5:
                image, target = image[:, ::-1], target[:, ::-1]
            if torch.rand(1).item() < 0.5:
                image, target = image[::-1], target[::-1]
            turns = int(torch.randint(4, (1,)).item())
            image, target = np.rot90(image, turns), np.rot90(target, turns)
        pixels = (image.astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD
        return (
            torch.from_numpy(pixels.transpose(2, 0, 1).copy()),
            torch.from_numpy(target.copy()).unsqueeze(0),
        )
