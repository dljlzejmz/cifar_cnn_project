"""
data.py
-------
Loads CIFAR-10 and returns train / validation / test DataLoaders.

Notes on design choices:
- Data augmentation (random crop + horizontal flip) is applied ONLY to the
  training split. The validation split must use the same (no-augmentation)
  transform as test, which is why we build TWO CIFAR10 dataset objects
  (one per transform) and slice both with the SAME indices via Subset,
  rather than calling random_split on a single dataset (a common bug: that
  would leak augmentation settings between train/val since they'd share
  the same underlying .transform).
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

CIFAR10_CLASSES = (
    "plane", "car", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)

# Standard CIFAR-10 per-channel mean/std (precomputed over the training set)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def get_dataloaders(data_dir="./data", batch_size=128, val_split=0.1,
                     num_workers=2, seed=42):
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    # Two views of the SAME training data, one augmented, one not.
    train_full_aug = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    train_full_noaug = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=eval_transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=eval_transform
    )

    n_total = len(train_full_aug)
    n_val = int(n_total * val_split)

    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_total, generator=generator).tolist()
    val_indices = perm[:n_val]
    train_indices = perm[n_val:]

    train_set = Subset(train_full_aug, train_indices)
    val_set = Subset(train_full_noaug, val_indices)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, list(CIFAR10_CLASSES)
