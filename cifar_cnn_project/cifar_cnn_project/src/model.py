"""
model.py
--------
Two CNNs with the SAME base architecture, so the only difference between
experiments is the regularization techniques being tested:

- BaselineCNN  : plain Conv -> ReLU -> MaxPool stack, no regularization.
- ImprovedCNN  : same conv stack + BatchNorm2d after every conv, and
                 Dropout before the fully-connected layers.

Both are built entirely from torch.nn primitives (no pretrained backbones,
no torchvision.models) so every layer's role is explicit.
"""

import torch.nn as nn


class BaselineCNN(nn.Module):
    """'Before' model: no BatchNorm, no Dropout."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),   # 32x32x32
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                # 32x16x16

            nn.Conv2d(32, 64, kernel_size=3, padding=1),    # 64x16x16
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                # 64x8x8

            nn.Conv2d(64, 128, kernel_size=3, padding=1),   # 128x8x8
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                # 128x4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class ImprovedCNN(nn.Module):
    """'After' model: same architecture + BatchNorm2d + Dropout."""

    def __init__(self, num_classes: int = 10, dropout_p: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_p),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_p),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)
