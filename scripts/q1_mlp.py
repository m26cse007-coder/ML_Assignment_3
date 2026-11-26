
import os
import csv
import json
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torchvision.datasets import CIFAR10
from torchvision import transforms
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score

SEED = 26007
EPOCHS = 10
BATCH_SIZE = 256

torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

train_data = CIFAR10(
    root="data", train=True,
    download=False, transform=transform
)

split = np.load("results/cifar10_split.npz")
train_idx = split["train_indices"]
val_idx = split["validation_indices"]

train_loader = DataLoader(
    Subset(train_data, train_idx.tolist()),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    Subset(train_data, val_idx.tolist()),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)


class MLP(nn.Module):
    def __init__(self, hidden1, hidden2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3072, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, 10)
        )

    def forward(self, x):
        return self.network(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            output = model(x)
            loss = criterion(output, y)

            total_loss += loss.item() * y.size(0)
            correct += (output.argmax(1) == y).sum().item()
            total += y.size(0)

    return total_loss / total, correct / total


configs = {
    "mlp_512_256": (512, 256),
    "mlp_384_384": (384, 384)
}

all_results = {}

for name, widths in configs.items():

    print("\nStarting:", name)

    model = MLP(*widths).to(DEVICE)
    print("Parameters:", count_parameters(model))

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )
    criterion = nn.CrossEntropyLoss()

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": []
    }

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for x, y in train_loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * y.size(0)
            correct += (output.argmax(1) == y).sum().item()
            total += y.size(0)

        train_loss = total_loss / total
        train_acc = correct / total

        val_loss, val_acc = evaluate(
            model, val_loader, criterion
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)

        print(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Train acc: {train_acc:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Val acc: {val_acc:.4f}",
            flush=True
        )

    torch.save(
        model.state_dict(),
        f"checkpoints/{name}.pth"
    )

    all_results[name] = {
        "parameters": count_parameters(model),
        **history
    }

with open("results/q1_results.json", "w") as f:
    json.dump(all_results, f, indent=4)

# Plot accuracy
plt.figure(figsize=(9, 5))

for name, result in all_results.items():
    plt.plot(
        result["train_accuracy"],
        label=name + " train"
    )
    plt.plot(
        result["val_accuracy"],
        linestyle="--",
        label=name + " validation"
    )

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Q1: MLP Training and Validation Accuracy")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("figures/q1_accuracy.png", dpi=200)
plt.close()

# Plot loss
plt.figure(figsize=(9, 5))

for name, result in all_results.items():
    plt.plot(result["train_loss"], label=name + " train")
    plt.plot(
        result["val_loss"],
        linestyle="--",
        label=name + " validation"
    )

plt.xlabel("Epoch")
plt.ylabel("Cross Entropy Loss")
plt.title("Q1: MLP Training and Validation Loss")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("figures/q1_loss.png", dpi=200)
plt.close()

print("\nQ1 INITIAL EXPERIMENT COMPLETE")
print("Saved checkpoints, JSON results and figures.")
print("No official test data was used.")
