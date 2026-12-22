# To understand new people, should a speech recognizer forget who is speaking?

Project 3, CS-GY 6953 Deep Learning, NYU Tandon, Fall 2026. The report is in [`report/report.pdf`](report/report.pdf).

A digit recognizer trained on five people drops from 98% to 82% accuracy on a sixth. This repository tests whether adversarial training that makes the network "forget" the speaker closes that gap, compared with adding variety through augmentation or more training voices. Accuracy is always measured on a speaker the model has never heard.

![Accuracy on new voices](figures/methods.png)

| Method (6 held-out speakers, 3 seeds) | Familiar voices | New voice |
|---|---|---|
| Baseline | 98.2% | 81.8% |
| Forget the speaker (adversarial, weight 1) | 97.8% | 79.9% |
| Remember the speaker (multi-task) | 98.2% | 80.7% |
| Voice warp (our proposal, w = 0.2) | 95.6% | 75.9% |
| Masking | 98.0% | **85.1%** |

The adversary ends at chance, yet a fresh linear probe still identifies the speaker 96% of the time.

## Setup

Python 3.10 or newer and `git`. No GPU is needed.

```bash
pip install -r requirements.txt
python -m pytest -q          # sanity checks; the first run downloads the dataset
```

The Free Spoken Digit Dataset (3000 clips, 6 speakers, 8 kHz) is cloned automatically into `data/` at a fixed commit.

## Reproduce

All results are saved in `results/`, so tables and figures can be rebuilt without training:

```bash
python scripts/analyze.py         # prints every table, writes figures/ and results/summary.json
python scripts/check_claims.py    # numeric checks behind the failure analysis
```

To retrain, delete the matching folder in `results/` (finished runs are skipped) and run:

```bash
python scripts/run_experiments.py methods   --workers 2   # 198 runs, main comparison
python scripts/run_experiments.py followup  --workers 2   #  90 runs, stronger adversary, weaker warp
python scripts/run_experiments.py diversity --workers 2   # 144 runs, 1 to 5 training voices, 400 clips
```

One run takes about 30 s on one CPU core. Everything takes about 2 hours on 2 cores. Seeds and the thread count are fixed, and runs repeat exactly on the same setup. Other machines or PyTorch versions round differently, and a single run can then move by several points on a new voice (we saw 12 in one case). Compare averages, not single runs.

`notebooks/results.ipynb` is executed and shows the tables, the figures and one live training run.

Build the report from the repository root: `latexmk -pdf -output-directory=report report/report.tex`

## Layout

| Path | Contents |
|---|---|
| `src/data.py` | Dataset download, log-mel features, leave-one-speaker-out splits |
| `src/model.py` | CNN encoder, classifier heads, gradient-reversal layer |
| `src/augment.py` | Voice warp and masking |
| `src/train.py` | Training loop for every method, and the fresh speaker probes |
| `scripts/` | Experiment suites, tables and figures, claim checks |
| `results/` | One JSON per run: config, metrics, predictions, learning curves |
| `tests/` | Checks on speaker leakage, class balance, gradient reversal, augmentation |

## Settings

| | |
|---|---|
| Splits, training speakers | recordings 10-49 train, 5-9 validation, 0-4 familiar-voice test |
| Splits, held-out speaker | recordings 0-24 new-voice test, 25-49 unlabeled adaptation clips |
| Input | 40 log-mel bands x 64 frames (0.8 s) |
| Model | 3 strided conv layers (16, 32, 64), 64-d features, about 106,000 parameters |
| Optimizer | AdamW, 800 steps, batch 64, one-cycle peak lr 2e-3, weight decay 1e-2 |
| Hardware | 2-core CPU, 8 GB RAM, Python 3.13, PyTorch 2.16 |

## Acknowledgment

Claude (Anthropic) was used for the experimental design, code, experiments and report drafting. Data: [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset) by Zohar Jackson and contributors. Gradient reversal follows Ganin et al. (2016).
