# CIFAR-10 Image Classification — CNN From Scratch in PyTorch

A CNN built and trained **from scratch with `torch.nn` and `torch.optim`**,
with a hand-written training loop (no `Trainer` class, no high-level
`.fit()`), to demonstrate understanding of what happens "under the hood" of
deep learning training — not just calling a library function.

## Why this project

This repo runs a **controlled before/after experiment**:

| | Baseline | Improved |
|---|---|---|
| Architecture | 3 conv blocks (Conv→ReLU→MaxPool) | same base architecture |
| BatchNorm | ❌ | ✅ `BatchNorm2d` after every conv |
| Dropout | ❌ | ✅ `Dropout(0.4)` before FC layers |
| LR schedule | constant LR | ✅ `StepLR` (halves LR every 7 epochs) |
| Optimizer | Adam | Adam |

Both models share the same data, batch size, number of epochs, and random
seed — so any difference in results is attributable to the regularization
techniques being tested, not to confounding factors.

## Manual training loop

The core training step (`src/train.py`) is written explicitly instead of
hidden behind a framework call, to show the actual mechanics:

```python
optimizer.zero_grad()
outputs = model(inputs)
loss = criterion(outputs, labels)
loss.backward()
optimizer.step()
```

## Project structure

```
cifar_cnn_project/
├── src/
│   ├── data.py            # CIFAR-10 loading, train/val/test split, augmentation
│   ├── model.py            # BaselineCNN and ImprovedCNN (BatchNorm + Dropout)
│   ├── train.py             # manual training loop, runs BOTH experiments
│   ├── plot_results.py      # loss/accuracy/LR comparison plots
│   └── evaluate.py          # classification report + confusion matrix on test set
├── outputs/                 # created when you run the scripts
│   ├── figures/              # all PNG plots
│   ├── history_baseline.csv
│   ├── history_improved.csv
│   ├── final_test_results.csv
│   ├── baseline_model.pt
│   └── improved_model.pt
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt

# Trains BOTH the baseline and improved models, saves histories + weights
python src/train.py --epochs 15

# Generates the before/after comparison plots
python src/plot_results.py

# Classification report + confusion matrix for the improved model
python src/evaluate.py
```

CIFAR-10 (~170 MB) downloads automatically via `torchvision.datasets.CIFAR10`
on first run. A GPU is not required but will train noticeably faster — a free
Google Colab GPU runtime comfortably runs the full experiment in a few minutes.

> **Note:** this repo was written and syntax-checked without a GPU/torch
> runtime available at authoring time. Run it once locally to produce your
> own `outputs/figures/` for the actual numbers and plots.

## What gets measured

- **Loss & accuracy curves** (train vs. validation) for both models, side
  by side — `outputs/figures/loss_comparison.png` and
  `accuracy_comparison.png`
- **Train/val accuracy gap** as an overfitting indicator: a smaller gap for
  the Improved model demonstrates that BatchNorm + Dropout are doing their
  job
- **Learning rate schedule** plot showing the `StepLR` decay
- **Test-set classification report** (precision/recall/F1 per class) and a
  **confusion matrix** for the final Improved model

## Key techniques demonstrated

- Manual `torch.nn.Module` architecture design (no pretrained backbones)
- Hand-written training loop: `zero_grad → forward → loss → backward → step`
- `BatchNorm2d` for training stability and faster convergence
- `Dropout` for regularization
- `torch.optim.lr_scheduler.StepLR` for learning rate decay
- Correct train/val/test splitting that avoids leaking data augmentation
  into the validation set (a common subtle bug)
- Reproducibility via fixed random seeds for both data split and weight init

## Possible extensions

- Add residual connections (mini ResNet) and compare again
- Try `CosineAnnealingLR` or `OneCycleLR` instead of `StepLR`
- Add mixed-precision training (`torch.cuda.amp`) and compare training speed
- Swap in a simple text classification task (e.g. an LSTM/embedding model on
  IMDB reviews) using the same baseline-vs-improved experiment structure

---
*Built as part of an AI/ML portfolio — PyTorch, CNNs, experiment design.*
