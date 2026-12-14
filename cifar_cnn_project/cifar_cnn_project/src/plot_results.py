"""
plot_results.py
----------------
Reads the CSV histories saved by train.py and produces the before/after
comparison figures:
  - loss_comparison.png      (train & val loss, baseline vs improved)
  - accuracy_comparison.png  (train & val accuracy, baseline vs improved)
  - lr_schedule.png          (learning rate over epochs for the improved model)

Run AFTER train.py:
    python src/plot_results.py
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

OUT_DIR = "outputs"
FIG_DIR = f"{OUT_DIR}/figures"


def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    base = pd.read_csv(f"{OUT_DIR}/history_baseline.csv")
    imp = pd.read_csv(f"{OUT_DIR}/history_improved.csv")

    # --- Loss comparison ---
    plt.figure(figsize=(7, 5))
    plt.plot(base["epoch"], base["train_loss"], label="Baseline - train", color="tab:orange")
    plt.plot(base["epoch"], base["val_loss"], label="Baseline - val", color="tab:orange", linestyle="--")
    plt.plot(imp["epoch"], imp["train_loss"], label="Improved - train", color="tab:blue")
    plt.plot(imp["epoch"], imp["val_loss"], label="Improved - val", color="tab:blue", linestyle="--")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training/Validation Loss: Baseline vs Improved")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/loss_comparison.png", dpi=150)
    plt.close()

    # --- Accuracy comparison ---
    plt.figure(figsize=(7, 5))
    plt.plot(base["epoch"], base["train_acc"], label="Baseline - train", color="tab:orange")
    plt.plot(base["epoch"], base["val_acc"], label="Baseline - val", color="tab:orange", linestyle="--")
    plt.plot(imp["epoch"], imp["train_acc"], label="Improved - train", color="tab:blue")
    plt.plot(imp["epoch"], imp["val_acc"], label="Improved - val", color="tab:blue", linestyle="--")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training/Validation Accuracy: Baseline vs Improved")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/accuracy_comparison.png", dpi=150)
    plt.close()

    # --- LR schedule (improved model only) ---
    plt.figure(figsize=(6, 4))
    plt.plot(imp["epoch"], imp["lr"], marker="o", color="tab:green")
    plt.xlabel("Epoch")
    plt.ylabel("Learning rate")
    plt.title("Learning Rate Schedule (StepLR, Improved model)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/lr_schedule.png", dpi=150)
    plt.close()

    # --- Print a plain-text summary table ---
    final = pd.read_csv(f"{OUT_DIR}/final_test_results.csv")
    gap_base = base["train_acc"].iloc[-1] - base["val_acc"].iloc[-1]
    gap_imp = imp["train_acc"].iloc[-1] - imp["val_acc"].iloc[-1]

    print("\n==== SUMMARY: Baseline vs Improved ====")
    print(final.to_string(index=False))
    print(f"\nFinal train/val accuracy GAP (overfitting indicator):")
    print(f"  Baseline : {gap_base:.4f}")
    print(f"  Improved : {gap_imp:.4f}  (should be smaller -> BatchNorm/Dropout reduce overfitting)")

    print(f"\nSaved figures to {FIG_DIR}/")


if __name__ == "__main__":
    main()
