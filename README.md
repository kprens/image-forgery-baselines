# Scientific Image Forgery Detection: Data Analysis and Baselines

Some papers reuse part of a figure as if it were a new result. This project looks for those copied regions, pixel by pixel, using data from the Kaggle competition [Recod.ai/LUC Scientific Image Forgery Detection](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection).

This was a two-person university project by **Ahmet Selim Tekiz** ([kprens](https://github.com/kprens)) and **Yaşar Yağız Temizci** ([yagiztmc](https://github.com/yagiztmc)).

This repository holds the first stage, which I wrote: the data analysis, the train/test split, the baseline models and the evaluation. The team's later model, led by Yağız, scored 0.644 on the same held-out images and is not included here.

## Results

Score: the competition's official F1 metric, measured on our own held-out 20% (1,031 images). These are not leaderboard scores.

| Baseline | Held-out F1 |
|---|---:|
| Label every image authentic | 0.464 |
| **SIFT keypoint matching with RANSAC** | **0.553** |
| ResNet-18 U-Net (Dice + BCE) | 0.457 |

The U-Net did slightly better on forged images but drew false masks on authentic ones, so it scored lower overall.

## What the data showed

- **Leakage risk.** All 2,377 authentic images have a forged version with the same ID. A random split would put near-copies on both sides, so the split keeps related images together.
- **Small targets.** The median forged area is 2.7% of the image.
- **Several regions per image.** About a third of forged images have more than one mask. Even perfect pixels merged into one mask would score only 0.789 on forged images.

## Layout

| File | Content |
|---|---|
| `eda_and_baselines.ipynb` | Analysis and experiments (text in Turkish) |
| `src/data.py` | Data access, analysis helpers, grouped split |
| `src/models.py` | SIFT and U-Net baselines, training |
| `src/utils.py` | Evaluation and plots |
| `src/metric.py` | Official metric, copied unchanged (Apache 2.0, see the file header) |
| `tests/` | Unit tests |

## Run

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest
```

The competition rules do not allow the data to be shared here. Accept the rules on Kaggle, then unpack the files into `data/`. Figures were removed from the notebook because they contain competition images; running it draws them again.
