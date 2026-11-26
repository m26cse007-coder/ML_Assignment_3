
import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.datasets import CIFAR10
from torchvision import transforms
from torch.utils.data import DataLoader, Subset

SEED = 26007
BATCH_SIZE = 256

torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

os.makedirs("results", exist_ok=True)


# This architecture matches the trained Q2 CNN checkpoint.
class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

    def extract_features(self, x):
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        return torch.flatten(x, 1)


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

train_data = CIFAR10(
    root="data",
    train=True,
    download=False,
    transform=transform
)

test_data = CIFAR10(
    root="data",
    train=False,
    download=False,
    transform=transform
)

split = np.load("results/cifar10_split.npz")
train_indices = split["train_indices"]
val_indices = split["validation_indices"]

train_loader = DataLoader(
    Subset(train_data, train_indices.tolist()),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    Subset(train_data, val_indices.tolist()),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)


model = CNN().to(DEVICE)

checkpoint_path = "checkpoints/q2_clean_cnn_best.pth"

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=True
)

state = checkpoint["model_state_dict"]

model.load_state_dict(state)
model.eval()

print("Loaded checkpoint:", checkpoint_path)


def extract(loader, name):
    all_features = []
    all_labels = []

    with torch.no_grad():
        for batch_index, (images, labels) in enumerate(loader):
            images = images.to(DEVICE)

            features = model.extract_features(images)

            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())

            if (batch_index + 1) % 40 == 0:
                print(
                    f"{name}: processed "
                    f"{(batch_index + 1) * BATCH_SIZE} images",
                    flush=True
                )

    X = np.concatenate(all_features).astype(np.float32)
    y = np.concatenate(all_labels).astype(np.int64)

    print(name, "feature shape:", X.shape)
    return X, y


X_train, y_train = extract(train_loader, "TRAIN")
X_val, y_val = extract(val_loader, "VALIDATION")
X_test, y_test = extract(test_loader, "TEST")

np.savez_compressed(
    "results/q4_features.npz",
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test
)

metadata = {
    "representation": "Q2 frozen CNN final convolutional features with global average pooling",
    "feature_dimension": int(X_train.shape[1]),
    "training_examples": int(len(y_train)),
    "validation_examples": int(len(y_val)),
    "test_examples": int(len(y_test)),
    "checkpoint": checkpoint_path,
    "seed": SEED
}

with open("results/q4_feature_metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("\nQ4 FEATURE EXTRACTION COMPLETE")
print("Saved: results/q4_features.npz")
print("Feature dimension:", X_train.shape[1])
