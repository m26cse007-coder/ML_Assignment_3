import os, json
import numpy as np
import torch
from torchvision.datasets import CIFAR10
from sklearn.model_selection import train_test_split

SEED = 26007

os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

print("Downloading CIFAR-10...")
train = CIFAR10("data", train=True, download=True)
test = CIFAR10("data", train=False, download=True)

labels = np.array(train.targets)
indices = np.arange(len(labels))

train_idx, val_idx = train_test_split(
    indices, test_size=5000,
    random_state=SEED, stratify=labels
)

np.savez_compressed(
    "results/cifar10_split.npz",
    train_indices=train_idx,
    validation_indices=val_idx
)

np.save("results/train_labels.npy", labels)
np.save("results/test_labels.npy", np.array(test.targets))

with open("results/split_metadata.json", "w") as f:
    json.dump({
        "seed": SEED,
        "train_size": len(train_idx),
        "validation_size": len(val_idx),
        "test_size": len(test),
        "classes": train.classes
    }, f, indent=4)

print("DATASET READY!")
print("Train:", len(train_idx))
print("Validation:", len(val_idx))
print("Test:", len(test))
