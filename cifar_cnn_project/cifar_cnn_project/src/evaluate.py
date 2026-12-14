"""
evaluate.py
-----------
Loads the saved (trained) ImprovedCNN weights and reports a full
classification_report + confusion matrix on the CIFAR-10 TEST set.

Run AFTER train.py:
    python src/evaluate.py
"""

import os

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from data import get_dataloaders
from model import ImprovedCNN

OUT_DIR = "outputs"
FIG_DIR = f"{OUT_DIR}/figures"


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, test_loader, classes = get_dataloaders()

    model = ImprovedCNN(num_classes=len(classes)).to(device)
    model.load_state_dict(torch.load(f"{OUT_DIR}/improved_model.pt", map_location=device))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            preds = model(inputs).argmax(1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

    print(classification_report(all_labels, all_preds, target_names=classes))

    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Blues", xticks_rotation=45)
    plt.title("Confusion Matrix - Improved Model (Test Set)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/confusion_matrix_improved.png", dpi=150)
    print(f"Saved confusion matrix to {FIG_DIR}/confusion_matrix_improved.png")


if __name__ == "__main__":
    main()
