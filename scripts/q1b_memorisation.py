
import os, json, csv
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torchvision.datasets import CIFAR10
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

SEED = 26007
EPOCHS = 20
BATCH = 256
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(SEED)
np.random.seed(SEED)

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

base = CIFAR10("data", train=True, download=False,
               transform=transform)

split = np.load("results/cifar10_split.npz")
train_idx = split["train_indices"]
val_idx = split["validation_indices"]

labels = np.array(base.targets)

# Fixed stratified subset
selected, _ = train_test_split(
    train_idx,
    train_size=10000,
    random_state=SEED,
    stratify=labels[train_idx]
)

# Corrupt 20% of selected training labels
rng = np.random.default_rng(SEED)
noisy_labels = labels.copy()
corrupted = np.zeros(len(labels), dtype=bool)

num_corrupt = int(0.20 * len(selected))
corrupt_idx = rng.choice(selected, num_corrupt, replace=False)

for idx in corrupt_idx:
    old = noisy_labels[idx]
    new = rng.integers(0, 9)
    if new >= old:
        new += 1
    noisy_labels[idx] = new
    corrupted[idx] = True

np.savez_compressed(
    "results/q1b_subset.npz",
    indices=selected,
    corrupted_indices=corrupt_idx,
    noisy_labels=noisy_labels[corrupt_idx]
)

class NoisyDataset(Dataset):
    def __init__(self, indices):
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        x, true_y = base[idx]
        return (
            x, int(noisy_labels[idx]),
            int(true_y), bool(corrupted[idx])
        )

train_loader = DataLoader(
    NoisyDataset(selected),
    batch_size=BATCH,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    torch.utils.data.Subset(base, val_idx.tolist()),
    batch_size=BATCH,
    shuffle=False,
    num_workers=0
)

class LargeMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3072, 2048),
            nn.ReLU(),
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Linear(1024, 10)
        )

    def forward(self, x):
        return self.net(x)

model = LargeMLP().to(DEVICE)
print("Device:", DEVICE)
print("Parameters:", sum(p.numel() for p in model.parameters()))
print("Training images:", len(selected))
print("Corrupted labels:", num_corrupt)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

history = {
    "train_fit_accuracy": [],
    "clean_accuracy": [],
    "noisy_fit_accuracy": [],
    "validation_accuracy": [],
    "train_loss": []
}

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    total = 0

    for x, noisy_y, true_y, is_corrupt in train_loader:
        x = x.to(DEVICE)
        noisy_y = noisy_y.to(DEVICE)

        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, noisy_y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(x)
        total += len(x)

    # Measure training behaviour
    model.eval()
    correct_fit = 0
    clean_correct = 0
    noisy_correct = 0
    clean_count = 0
    noisy_count = 0

    with torch.no_grad():
        for x, noisy_y, true_y, is_corrupt in DataLoader(
            NoisyDataset(selected),
            batch_size=BATCH,
            shuffle=False,
            num_workers=0
        ):
            pred = model(x.to(DEVICE)).argmax(1).cpu()

            correct_fit += (pred == noisy_y).sum().item()

            clean_mask = ~is_corrupt
            noisy_mask = is_corrupt

            clean_correct += (
                (pred[clean_mask] == true_y[clean_mask]).sum().item()
            )
            clean_count += clean_mask.sum().item()

            noisy_correct += (
                (pred[noisy_mask] == noisy_y[noisy_mask]).sum().item()
            )
            noisy_count += noisy_mask.sum().item()

    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for x, y in val_loader:
            pred = model(x.to(DEVICE)).argmax(1)
            val_correct += (pred == y.to(DEVICE)).sum().item()
            val_total += len(y)

    fit_acc = correct_fit / len(selected)
    clean_acc = clean_correct / clean_count
    noisy_acc = noisy_correct / noisy_count
    val_acc = val_correct / val_total

    history["train_fit_accuracy"].append(fit_acc)
    history["clean_accuracy"].append(clean_acc)
    history["noisy_fit_accuracy"].append(noisy_acc)
    history["validation_accuracy"].append(val_acc)
    history["train_loss"].append(total_loss / total)

    print(
        f"Epoch {epoch+1}/{EPOCHS} | "
        f"Loss {total_loss/total:.4f} | "
        f"Train fit {fit_acc:.4f} | "
        f"Clean {clean_acc:.4f} | "
        f"Noisy fit {noisy_acc:.4f} | "
        f"Validation {val_acc:.4f}",
        flush=True
    )

torch.save(model.state_dict(),
           "checkpoints/q1b_large_mlp.pth")

with open("results/q1b_results.json", "w") as f:
    json.dump(history, f, indent=4)

plt.figure(figsize=(10, 6))
for key, label in [
    ("train_fit_accuracy", "All training labels"),
    ("clean_accuracy", "Clean examples"),
    ("noisy_fit_accuracy", "Corrupted-label examples"),
    ("validation_accuracy", "Validation")
]:
    plt.plot(history[key], label=label)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Q1(b): Learning and Memorisation Trajectory")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("figures/q1b_memorisation.png", dpi=200)
plt.close()

print("Q1(b) COMPLETE")
print("Saved checkpoint, metrics and figure.")
