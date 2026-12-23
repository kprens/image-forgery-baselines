"""Değerlendirme, özet ve grafik yardımcıları."""
import random
from collections import Counter
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from . import metric
from .data import IMAGE_DIRS, load_masks, load_rgb

# Sınıf renkleri her grafikte aynıdır.
COLORS = {"authentic": "#2a78d6", "forged": "#eb6834", "supplemental": "#1baf7a"}
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
LABELLED_GROUPS = ["authentic", "forged", "supplemental"]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_plots() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "#e7e6e2",
        "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 11,
        "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 110,
    })


def image_score(predictions: list[np.ndarray], truth: np.ndarray | None) -> float:
    """Resmi metriğin tek görsel için verdiği puanı hesaplar."""
    if truth is None:
        return 1.0 if not predictions else 0.0
    if not predictions:
        return 0.0
    return float(metric.oF1_score(predictions, list(truth)))


def to_annotation(predictions: list[np.ndarray]) -> str:
    """Tahmini yarışmanın gönderim biçimine çevirir."""
    return metric.rle_encode(predictions) if predictions else "authentic"


def evaluate(rows: pd.DataFrame, masks: dict, predict: Callable[[pd.Series], list[np.ndarray]]) -> dict:
    """Bir tahmin işlevini verilen görsellerde resmi metrikle puanlar."""
    scores = []
    for _, row in rows.iterrows():
        mask_path = masks.get((row["group"], row["case_id"]))
        truth = load_masks(mask_path) if mask_path is not None else None
        scores.append(image_score(predict(row), truth))
    frame = pd.DataFrame({"group": rows["group"].to_numpy(), "score": scores})
    result = {"genel": float(frame.score.mean()) if len(frame) else float("nan"), "gorsel": len(frame)}
    for group, part in frame.groupby("group"):
        result[group] = float(part.score.mean())
    return result


def describe(series: pd.Series) -> dict | None:
    series = series.dropna()
    if series.empty:
        return None
    values = {"p10": series.quantile(0.1), "median": series.median(), "p90": series.quantile(0.9), "max": series.max()}
    return {key: round(float(value), 5) for key, value in values.items()}


def duplicate_summary(stats: pd.DataFrame, group_of: dict) -> dict:
    sizes = Counter(group_of.values())
    return {
        "kimlik_sayisi": len(group_of),
        "grup_sayisi": len(sizes),
        "birden_fazla_kimlikli_grup": sum(1 for size in sizes.values() if size > 1),
        "en_buyuk_grup": max(sizes.values(), default=0),
        "farkli_kimlikte_ayni_md5": int(stats.groupby("md5").case_id.nunique().gt(1).sum()),
        "farkli_kimlikte_ayni_dhash": int(stats.groupby("dhash").case_id.nunique().gt(1).sum()),
    }


def eda_summary(table: pd.DataFrame, pairing: dict, stats: pd.DataFrame, masks_df: pd.DataFrame,
                pairs: pd.DataFrame, duplicates: dict) -> dict:
    components = masks_df.total_components / masks_df.instances
    return {
        "inventory": table.to_dict(),
        "pairing": pairing,
        "unreadable_images": int(stats.error.notna().sum()),
        "mode_counts": pd.crosstab(stats.group, stats["mode"]).to_dict(),
        "megapixels": {g: describe(stats.loc[stats.group == g, "megapixels"]) for g in IMAGE_DIRS},
        "visual": {
            g: {c: describe(stats.loc[stats.group == g, c]) for c in ["brightness", "saturation", "white_share"]}
            for g in LABELLED_GROUPS
        },
        "masks": {
            g: {
                "instance_share": {
                    str(k): round(float(v), 4)
                    for k, v in masks_df.loc[masks_df.group == g, "instances"].value_counts(normalize=True).sort_index().items()
                },
                "coverage": describe(masks_df.loc[masks_df.group == g, "coverage"]),
                "min_instance_share": describe(masks_df.loc[masks_df.group == g, "min_instance_share"]),
                "components_per_instance": describe(components[masks_df.group == g]),
            }
            for g in ["forged", "supplemental"]
        },
        "mask_problems": {
            "problem": int(masks_df.problem.notna().sum()),
            "non_binary": int(masks_df.non_binary.fillna(False).astype(bool).sum()),
            "with_empty_instance": int((masks_df.empty_instances.fillna(0) > 0).sum()),
            "size_mismatch": int(masks_df.size_matches_image.eq(False).sum()),
            "with_overlap": int((masks_df.overlap_share.fillna(0) > 0).sum()),
        },
        "pairs": {
            "count": len(pairs),
            "same_shape": int(pairs.same_shape.eq(True).sum()),
            "identical": int(pairs.identical.eq(True).sum()),
            "errors": int(pairs.error.notna().sum()),
            "recall": describe(pairs.recall),
            "precision": describe(pairs.precision),
            "diff_share": describe(pairs.diff_share),
        },
        "duplicates": duplicates,
    }


def plot_image_sizes(stats: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for group in ["forged", "supplemental"]:
        part = stats[stats.group == group]
        forged = group == "forged"
        axes[0].scatter(part.width, part.height, s=10 if forged else 30, alpha=0.35 if forged else 0.9,
                        color=COLORS[group], edgecolors=SURFACE, linewidths=0.4, label=f"{group} ({len(part)})")
    axes[0].set(xscale="log", yscale="log", xlabel="Genişlik (piksel)", ylabel="Yükseklik (piksel)", title="Görsel boyutları")
    axes[0].legend(frameon=False)
    bins = np.logspace(np.log10(max(stats.megapixels.min(), 1e-3)), np.log10(stats.megapixels.max() + 1e-6), 30)
    for group in ["forged", "supplemental"]:
        axes[1].hist(stats.loc[stats.group == group, "megapixels"], bins=bins, histtype="step", linewidth=2,
                     color=COLORS[group], label=group)
    axes[1].set(xscale="log", yscale="log", xlabel="Megapiksel", ylabel="Görsel sayısı", title="Çözünürlük dağılımı")
    axes[1].set_ylim(bottom=0.8)
    axes[1].legend(frameon=False)
    plt.tight_layout()
    plt.show()


def plot_visual_stats(stats: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    columns = {"brightness": "Ortalama parlaklık", "saturation": "Ortalama doygunluk", "white_share": "Beyaz piksel oranı"}
    for ax, (column, title) in zip(axes, columns.items()):
        for group in LABELLED_GROUPS:
            ax.hist(stats.loc[stats.group == group, column].dropna(), bins=np.linspace(0, 1, 26), density=True,
                    histtype="step", linewidth=2, color=COLORS[group], label=group)
        ax.set(title=title, xlabel="Değer (0-1)", ylabel="Yoğunluk")
    axes[0].legend(frameon=False)
    plt.tight_layout()
    plt.show()


def plot_samples(root: Path, case_ids: list[str], masks: dict) -> None:
    fig, axes = plt.subplots(len(case_ids), 4, figsize=(12, 3 * len(case_ids)), squeeze=False)
    titles = ["authentic", "forged", "maske bindirme", "piksel farkı"]
    for row, case_id in enumerate(case_ids):
        authentic = load_rgb(root / IMAGE_DIRS["authentic"] / f"{case_id}.png")
        forged = load_rgb(root / IMAGE_DIRS["forged"] / f"{case_id}.png")
        mask = load_masks(masks[("forged", case_id)]).max(axis=0) > 0
        overlay = forged.copy()
        overlay[mask] = (0.45 * overlay[mask] + 0.55 * np.array([235, 104, 52])).astype(np.uint8)
        same_shape = authentic.shape == forged.shape
        diff = np.abs(authentic.astype(np.int16) - forged.astype(np.int16)).max(axis=2) if same_shape else np.zeros(mask.shape)
        for ax, picture, title in zip(axes[row], [authentic, forged, overlay, diff], titles):
            ax.imshow(picture, cmap="gray" if picture.ndim == 2 else None)
            ax.set_title(f"{case_id} · {title}", fontsize=10, fontweight="normal")
            ax.axis("off")
    plt.tight_layout()
    plt.show()


def plot_mask_overview(masks_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    limit = int(min(masks_df.instances.max(), 8))
    positions = np.arange(1, limit + 1)
    for offset, group in zip([-0.2, 0.2], ["forged", "supplemental"]):
        part = masks_df.loc[masks_df.group == group, "instances"].clip(upper=limit)
        share = part.value_counts(normalize=True).reindex(positions, fill_value=0)
        axes[0].bar(positions + offset, share * 100, width=0.36, color=COLORS[group], label=group)
    axes[0].set(xticks=positions, xlabel=f"Görsel başına maske sayısı ({limit} = {limit} ve üstü)",
                ylabel="Görsel payı (%)", title="Maske sayısı")
    axes[0].legend(frameon=False)
    bins = np.logspace(-5, 0, 31)
    for group in ["forged", "supplemental"]:
        axes[1].hist(masks_df.loc[masks_df.group == group, "coverage"].clip(lower=1e-5), bins=bins, histtype="step",
                     linewidth=2, color=COLORS[group], label=group)
    axes[1].set(xscale="log", yscale="log", xlabel="Sahte bölgenin görsele oranı", ylabel="Görsel sayısı", title="Kapsama oranı")
    axes[1].set_ylim(bottom=0.8)
    axes[1].legend(frameon=False)
    components = (masks_df.total_components / masks_df.instances)[masks_df.group == "forged"]
    axes[2].hist(components.clip(upper=12), bins=np.arange(1, 13.5, 1), color=COLORS["forged"], rwidth=0.9)
    axes[2].set(xlabel="Maske başına bağlı parça (12 = 12 ve üstü)", ylabel="Görsel sayısı", title="Maskelerin parçalılığı")
    plt.tight_layout()
    plt.show()


def plot_heatmaps(heatmaps: dict, masks_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (group, heatmap) in zip(axes, heatmaps.items()):
        count = int((masks_df.group == group).sum())
        picture = ax.imshow(heatmap / max(count, 1), cmap="Blues", vmin=0)
        ax.set_title(f"Sahte bölge konumu: {group}")
        ax.grid(False)
        ax.set(xticks=[], yticks=[])
        fig.colorbar(picture, ax=ax, fraction=0.046, label="Ortalama kapsama")
    plt.tight_layout()
    plt.show()


def plot_pairs(pairs: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    titles = {"recall": "Maskenin ne kadarı farklı", "precision": "Farkın ne kadarı maskede"}
    for ax, (column, title) in zip(axes, titles.items()):
        ax.hist(pairs[column].dropna(), bins=np.linspace(0, 1, 21), color=COLORS["forged"], rwidth=0.9)
        ax.set(title=title, xlabel="Oran", ylabel="Eş sayısı")
    plt.tight_layout()
    plt.show()


def plot_history(history: list[dict]) -> None:
    frame = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(frame.epoch, frame.train_loss, color=COLORS["authentic"], linewidth=2, marker="o", label="Eğitim")
    ax.plot(frame.epoch, frame.val_loss, color=COLORS["forged"], linewidth=2, marker="o", label="Doğrulama")
    ax.set(xlabel="Epoch", ylabel="Dice + BCE kaybı", title="U-Net eğitim geçmişi")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.show()
