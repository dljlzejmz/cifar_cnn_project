"""
train.py
--------
Trains and compares two models with a HAND-WRITTEN training loop
(no Trainer class, no high-level fit() call) so every step is explicit:
forward pass -> loss -> zero_grad -> backward -> optimizer.step().

Experiment design (controlled comparison):
  1. Baseline : BaselineCNN, Adam, constant LR, no scheduler
  2. Improved : ImprovedCNN (BatchNorm + Dropout), Adam, StepLR scheduler

Both use the identical data, batch size, number of epochs, and random seed
for weight initialization, so any difference in results can be attributed
to the regularization techniques + LR scheduling being tested.

Run:
    python src/train.py --epochs 15
Then:
    python src/plot_results.py
    python src/evaluate.py
"""

import argparse
import csv
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim

from data import get_dataloaders
from model import BaselineCNN, ImprovedCNN

OUT_DIR = "outputs"


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        correct += outputs.argmax(1).eq(labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * inputs.size(0)
        correct += outputs.argmax(1).eq(labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def run_experiment(name, model, train_loader, val_loader, device,
                    epochs, lr, use_scheduler):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = (
        optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)
        if use_scheduler else None
    )

    history = {"epoch": [], "train_loss": [], "train_acc": [],
               "val_loss": [], "val_acc": [], "lr": []}

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        current_lr = optimizer.param_groups[0]["lr"]

        if scheduler is not None:
            scheduler.step()

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        print(f"[{name}] epoch {epoch:2d}/{epochs} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
              f"lr={current_lr:.5f} | {time.time()-t0:.1f}s")

    return history


def save_history_csv(history, path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(history.keys())
        writer.writerows(zip(*history.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data_dir", type=str, default="./data")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(OUT_DIR, exist_ok=True)
    train_loader, val_loader, test_loader, classes = get_dataloaders(
        args.data_dir, args.batch_size
    )

    # --- Experiment 1: Baseline ---
    torch.manual_seed(42)
    baseline = BaselineCNN(num_classes=len(classes)).to(device)
    base_hist = run_experiment("Baseline", baseline, train_loader, val_loader,
                                device, args.epochs, args.lr, use_scheduler=False)
    save_history_csv(base_hist, f"{OUT_DIR}/history_baseline.csv")
    torch.save(baseline.state_dict(), f"{OUT_DIR}/baseline_model.pt")

    # --- Experiment 2: Improved (BatchNorm + Dropout + StepLR) ---
    torch.manual_seed(42)
    improved = ImprovedCNN(num_classes=len(classes)).to(device)
    imp_hist = run_experiment("Improved", improved, train_loader, val_loader,
                               device, args.epochs, args.lr, use_scheduler=True)
    save_history_csv(imp_hist, f"{OUT_DIR}/history_improved.csv")
    torch.save(improved.state_dict(), f"{OUT_DIR}/improved_model.pt")

    # --- Final comparison on the held-out TEST set ---
    criterion = nn.CrossEntropyLoss()
    base_test_loss, base_test_acc = evaluate(baseline, test_loader, criterion, device)
    imp_test_loss, imp_test_acc = evaluate(improved, test_loader, criterion, device)

    print("\n==== FINAL TEST RESULTS ====")
    print(f"Baseline : loss={base_test_loss:.4f}  acc={base_test_acc:.4f}")
    print(f"Improved : loss={imp_test_loss:.4f}  acc={imp_test_acc:.4f}")

    with open(f"{OUT_DIR}/final_test_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "test_loss", "test_acc"])
        writer.writerow(["Baseline", base_test_loss, base_test_acc])
        writer.writerow(["Improved", imp_test_loss, imp_test_acc])


if __name__ == "__main__":
    main()
