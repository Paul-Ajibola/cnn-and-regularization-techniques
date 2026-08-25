# CNN Architecture & Regularization Study — Oxford-IIIT Pet Classification

A from-scratch PyTorch study of two questions on a genuinely hard fine-grained image
classification problem:

1. **Does raw architecture depth help**, given a fixed training budget and no regularization?
2. **Which regularization technique(s)** — dropout, batch normalization, weight decay, data
   augmentation, or combinations — actually close the train/val generalization gap, and by how
   much?

## Why this dataset

The [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) is 37 breeds of cats
and dogs (~7,400 images). Distinguishing similar breeds is hard enough, and the dataset small
enough (~2,900 training images after the split), that regularization choices actually move the
needle — on an easy/large dataset every technique tends to look equally fine, which defeats the
point of an ablation study.

## What's in the notebook

| Section | What it does |
|---|---|
| 1. Data Loading & Preprocessing | Loads the dataset, builds separate "plain" and "augmented" transform pipelines, and does an 80/20 train/val split with a fixed seed so every later experiment trains on identical images. |
| 2. Three CNN Architectures | `BaselineCNN` (2 conv layers), `LeNetLikeCNN` (3 conv layers), `AlexNetMini` (5 conv layers, more channels) — same optimizer, same epochs, no regularization, so depth is the only variable. |
| 3. Training & Evaluation Infrastructure | Standard train/val loop with best-checkpoint-by-val-loss (not last-epoch) restoration, plus a held-out test evaluator and loss/accuracy curve plotting. |
| 4. Architecture Comparison | Trains and evaluates all three architectures, compares test accuracy and train/val gap. |
| 5. Regularization Ablation | Holds architecture constant (`ConfigurableCNN`) and runs 6 configs: no regularization, dropout only, batchnorm only, weight decay only, augmentation only, and all combined. |
| 6. Conclusions | Summary of findings, limitations, and next steps. |

## Results

> Fill this in after running the notebook end-to-end — see "Status" below.

**Architecture comparison (Section 4):**

| Architecture | Parameters | Test Accuracy | Train–Val Gap |
|---|---|---|---|
| BaselineCNN | | | |
| LeNetLikeCNN | | | |
| AlexNetMini | | | |

**Regularization ablation (Section 5):**

| Configuration | Test Accuracy | Train–Val Gap |
|---|---|---|
| No regularization | | |
| + Dropout (p=0.5) | | |
| + BatchNorm | | |
| + Weight Decay (1e-4) | | |
| + Data Augmentation | | |
| All combined | | |

**Key takeaway:** _one or two sentences on which technique(s) you'd keep and why, once you have the numbers._

## Status

This notebook is written and reviewed but the training runs have **not yet been executed**
(no GPU/network access in the environment it was authored in). To reproduce results:

1. Open in Google Colab or a local environment with a GPU.
2. `Runtime > Change runtime type > T4 GPU` (Colab) or set `device = "cuda"` if running locally.
3. Run all cells top-to-bottom. Training 3 architectures + 6 regularization configs at 12 epochs
   each is slow on CPU — a GPU runtime is strongly recommended.
4. Fill in the results tables above and the "fill in after running" markdown cells in Sections
   4, 5, and 6 with your actual numbers and observations.

## Setup

```bash
pip install torch torchvision scikit-learn pandas matplotlib numpy
```

The dataset downloads automatically via `torchvision.datasets.OxfordIIITPet` on first run.

## Known limitations

- Small training set (~2,900 images) for a 37-way fine-grained problem
- Fixed 12-epoch budget for every config rather than tuning epochs per configuration
- Single train/val split rather than cross-validation — results could shift somewhat with a
  different split seed
- Hyperparameters (dropout rate, weight decay strength, learning rate) are reasonable defaults,
  not tuned per configuration
- Each configuration is a single run (one seed) — no repeated trials to separate real effects
  from run-to-run noise

## Possible extensions

- Transfer learning from a pretrained backbone (e.g. ResNet18) as a strong baseline for comparison
  against these from-scratch models
- Sweep regularization strengths instead of single fixed values
- Cosine learning-rate scheduling
- Per-class accuracy / confusion matrix, since this is explicitly a fine-grained classification
  problem where some breed pairs will be much harder than others
