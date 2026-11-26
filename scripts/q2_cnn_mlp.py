import os
import json
import csv
import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# --------------------------------------------------
# Configuration
# --------------------------------------------------
SEED = 26007
BATCH_SIZE = 256
EPOCHS = 10
NUM_CLASSES = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ROOT = Path(".")
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
CHECKPOINT_DIR = ROOT / "checkpoints"
LOG_DIR = ROOT / "logs"

for folder in [RESULTS_DIR, FIGURES_DIR, CHECKPOINT_DIR, LOG_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Device:", DEVICE)
print("Loading CIFAR-10...")

# --------------------------------------------------
# Dataset and fixed split
# --------------------------------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

train_base = datasets.CIFAR10(
    root=str(DATA_DIR), train=True, download=False, transform=transform
)
test_base = datasets.CIFAR10(
    root=str(DATA_DIR), train=False, download=False, transform=transform
)

split = np.load(RESULTS_DIR / "cifar10_split.npz")
train_indices = split["train_indices"].tolist()
val_indices = split["validation_indices"].tolist()

print("Train:", len(train_indices))
print("Validation:", len(val_indices))
print("Official test:", len(test_base))

# One fixed permutation of the 1024 spatial positions.
# The same permutation is applied independently to each colour channel.
generator = torch.Generator().manual_seed(SEED)
spatial_permutation = torch.randperm(32 * 32, generator=generator)

class CIFARSubset(Dataset):
    def __init__(self, base, indices, permutation=None):
        self.base = base
        self.indices = list(indices)
        self.permutation = permutation

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, label = self.base[self.indices[index]]

        if self.permutation is not None:
            image = image.reshape(3, -1)[:, self.permutation]
            image = image.reshape(3, 32, 32)

        return image, label


def make_loader(base, indices, permutation=None, shuffle=False):
    dataset = CIFARSubset(base, indices, permutation)
    loader_generator = torch.Generator().manual_seed(SEED)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
        generator=loader_generator
    )


# --------------------------------------------------
# Models: closely matched parameter counts
# --------------------------------------------------
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3072, 640),
            nn.ReLU(),
            nn.Linear(640, 320),
            nn.ReLU(),
            nn.Linear(320, 10)
        )

    def forward(self, x):
        return self.network(x)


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
        return self.classifier(self.features(x))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------
# Training and validation
# --------------------------------------------------
def train_model(model_name, model, train_loader, val_loader, checkpoint):
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    best_val_accuracy = 0.0
    best_epoch = 0
    best_state = None
    history = []

    print("\n" + "=" * 60)
    print("Training:", model_name)
    print("Parameters:", count_parameters(model))
    print("=" * 60)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / total
        train_accuracy = correct / total

        val_accuracy, _, _ = evaluate(
            model, val_loader, apply_occlusion=False
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_accuracy": val_accuracy
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss {train_loss:.4f} | "
            f"Train {train_accuracy:.4f} | "
            f"Validation {val_accuracy:.4f}"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    torch.save({
        "model_name": model_name,
        "model_state_dict": best_state,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_val_accuracy,
        "parameter_count": count_parameters(model)
    }, checkpoint)

    print(
        f"Best validation accuracy: {best_val_accuracy:.4f} "
        f"at epoch {best_epoch}"
    )

    return model, history, best_epoch, best_val_accuracy


# --------------------------------------------------
# Evaluation, confidence, class accuracy and errors
# --------------------------------------------------
def evaluate(model, loader, apply_occlusion=False, save_errors=None):
    model.eval()
    correct = 0
    total = 0
    confidence_all = []
    confidence_correct = []
    confidence_wrong = []
    class_correct = [0] * 10
    class_total = [0] * 10
    errors = []

    test_offset = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            if apply_occlusion:
                # Neutral grey patch in normalized image space.
                images = images.clone()
                images[:, :, 10:22, 10:22] = 0.0

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predictions = probabilities.max(dim=1)

            matches = predictions.eq(labels)
            correct += matches.sum().item()
            total += labels.size(0)

            confidence_all.extend(confidence.cpu().tolist())
            confidence_correct.extend(confidence[matches].cpu().tolist())
            confidence_wrong.extend(confidence[~matches].cpu().tolist())

            for i in range(labels.size(0)):
                true_label = labels[i].item()
                predicted_label = predictions[i].item()
                class_total[true_label] += 1

                if predicted_label == true_label:
                    class_correct[true_label] += 1
                else:
                    errors.append({
                        "test_index": test_offset + i,
                        "true_label": true_label,
                        "predicted_label": predicted_label,
                        "confidence": float(confidence[i].item())
                    })

            test_offset += labels.size(0)

    class_accuracy = {
        str(i): (
            class_correct[i] / class_total[i]
            if class_total[i] else 0.0
        )
        for i in range(10)
    }

    result = {
        "accuracy": correct / total,
        "mean_confidence": float(np.mean(confidence_all)),
        "mean_confidence_correct": (
            float(np.mean(confidence_correct)) if confidence_correct else None
        ),
        "mean_confidence_incorrect": (
            float(np.mean(confidence_wrong)) if confidence_wrong else None
        ),
        "class_accuracy": class_accuracy,
        "number_of_errors": len(errors)
    }

    if save_errors:
        with open(save_errors, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "test_index", "true_label",
                    "predicted_label", "confidence"
                ]
            )
            writer.writeheader()
            writer.writerows(errors)

    return result["accuracy"], result, errors


# --------------------------------------------------
# Run clean and spatially shuffled experiments
# --------------------------------------------------
results = {
    "seed": SEED,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "spatial_shuffle": "One fixed permutation of 1024 positions, applied per channel",
    "occlusion": "Central 12x12 neutral patch, normalized pixel value zero",
    "models": {}
}

histories = {}

experiments = [
    ("clean_mlp", MLP, None),
    ("clean_cnn", CNN, None),
    ("shuffled_mlp", MLP, spatial_permutation),
    ("shuffled_cnn", CNN, spatial_permutation)
]

for name, model_class, permutation in experiments:
    print("\nPreparing experiment:", name)

    train_loader = make_loader(
        train_base, train_indices, permutation, shuffle=True
    )
    val_loader = make_loader(
        train_base, val_indices, permutation, shuffle=False
    )

    model = model_class()
    params = count_parameters(model)

    checkpoint_path = CHECKPOINT_DIR / f"q2_{name}_best.pth"

    model, history, best_epoch, best_val = train_model(
        name, model, train_loader, val_loader, checkpoint_path
    )

    histories[name] = history
    results["models"][name] = {
        "parameter_count": params,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_val,
        "checkpoint": str(checkpoint_path)
    }

    # Official test evaluation after validation-based model selection.
    test_loader = make_loader(
        test_base, list(range(len(test_base))), permutation, shuffle=False
    )

    test_accuracy, test_metrics, _ = evaluate(
        model,
        test_loader,
        apply_occlusion=False,
        save_errors=LOG_DIR / f"q2_{name}_test_errors.csv"
    )

    results["models"][name]["test"] = test_metrics

    print(f"{name} final test accuracy: {test_accuracy:.4f}")

    # The clean-trained models are also evaluated under occlusion.
    if name in ("clean_mlp", "clean_cnn"):
        _, occluded_metrics, _ = evaluate(
            model,
            test_loader,
            apply_occlusion=True,
            save_errors=LOG_DIR / f"q2_{name}_occlusion_errors.csv"
        )
        results["models"][name]["occluded_test"] = occluded_metrics

        print(
            f"{name} occluded test accuracy: "
            f"{occluded_metrics['accuracy']:.4f}"
        )

# --------------------------------------------------
# Save metrics and training curves
# --------------------------------------------------
with open(RESULTS_DIR / "q2_results.json", "w") as f:
    json.dump(results, f, indent=2)

plt.figure(figsize=(10, 6))
for name, history in histories.items():
    plt.plot(
        [x["epoch"] for x in history],
        [x["validation_accuracy"] for x in history],
        marker="o",
        label=name
    )
plt.xlabel("Epoch")
plt.ylabel("Validation accuracy")
plt.title("Q2: Validation accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "q2_validation_accuracy.png", dpi=200)
plt.close()

plt.figure(figsize=(10, 6))
for name, history in histories.items():
    plt.plot(
        [x["epoch"] for x in history],
        [x["train_loss"] for x in history],
        label=name
    )
plt.xlabel("Epoch")
plt.ylabel("Training loss")
plt.title("Q2: Training loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "q2_training_loss.png", dpi=200)
plt.close()

print("\nQ2 COMPLETE")
print("Metrics: results/q2_results.json")
print("Figures: figures/q2_validation_accuracy.png")
print("         figures/q2_training_loss.png")
print("Checkpoints: checkpoints/q2_*_best.pth")
print("Error logs: logs/q2_*_errors.csv")
