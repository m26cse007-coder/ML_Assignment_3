import json
import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# ============================================================
# Q3: Convolutional autoencoders, denoising and frozen features
# ============================================================

SEED = 26007
BATCH_SIZE = 256
AE_EPOCHS = 6
PROBE_EPOCHS = 20
NOISE_STD = 0.35
BOTTLENECKS = [64, 256, 1024]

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

MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
LOW = (0.0 - MEAN) / STD
HIGH = (1.0 - MEAN) / STD

# ------------------------------------------------------------
# Dataset and the existing fixed split
# ------------------------------------------------------------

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
test_indices = list(range(len(test_base)))

class ImageSubset(Dataset):
    def __init__(self, base, indices):
        self.base = base
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        image, label = self.base[self.indices[i]]
        return image, label


train_loader = DataLoader(
    ImageSubset(train_base, train_indices),
    batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)
train_eval_loader = DataLoader(
    ImageSubset(train_base, train_indices),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)
val_loader = DataLoader(
    ImageSubset(train_base, val_indices),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)
test_loader = DataLoader(
    ImageSubset(test_base, test_indices),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

print("Train:", len(train_indices))
print("Validation:", len(val_indices))
print("Test:", len(test_indices))

# ------------------------------------------------------------
# Fixed corruption: additive Gaussian noise, clipped to the
# valid normalized CIFAR-10 pixel range.
# ------------------------------------------------------------

def add_noise(images, generator=None):
    if generator is None:
        noise = torch.randn_like(images) * NOISE_STD
    else:
        noise = torch.randn(
            images.shape, generator=generator, dtype=images.dtype
        ).to(images.device) * NOISE_STD

    low = LOW.to(images.device)
    high = HIGH.to(images.device)
    return torch.maximum(torch.minimum(images + noise, high), low)


def fixed_noise_generator():
    return torch.Generator(device="cpu").manual_seed(SEED)


# ------------------------------------------------------------
# Convolutional autoencoder
# All layers are identical except the bottleneck dimension.
# ------------------------------------------------------------

class ConvAutoencoder(nn.Module):
    def __init__(self, bottleneck):
        super().__init__()

        self.encoder_conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )

        self.to_latent = nn.Linear(128 * 4 * 4, bottleneck)
        self.from_latent = nn.Linear(bottleneck, 128 * 4 * 4)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                128, 64, kernel_size=4, stride=2, padding=1
            ),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(
                64, 32, kernel_size=4, stride=2, padding=1
            ),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(
                32, 3, kernel_size=4, stride=2, padding=1
            )
        )

        self.bottleneck = bottleneck

    def encode(self, x):
        x = self.encoder_conv(x)
        x = x.flatten(1)
        return self.to_latent(x)

    def forward(self, x):
        z = self.encode(x)
        x = self.from_latent(z)
        x = x.reshape(-1, 128, 4, 4)
        return self.decoder(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ------------------------------------------------------------
# Autoencoder training and reconstruction evaluation
# ------------------------------------------------------------

def reconstruction_mse(model, loader, denoising=False):
    model.eval()
    total_squared_error = 0.0
    total_elements = 0
    generator = fixed_noise_generator() if denoising else None

    with torch.no_grad():
        for clean, _ in loader:
            clean = clean.to(DEVICE, non_blocking=True)

            if denoising:
                inputs = add_noise(clean, generator)
            else:
                inputs = clean

            reconstructed = model(inputs)
            total_squared_error += (
                (reconstructed - clean).pow(2).sum().item()
            )
            total_elements += clean.numel()

    return total_squared_error / total_elements


def train_autoencoder(name, bottleneck, denoising=False):
    model = ConvAutoencoder(bottleneck).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    history = []

    print("\n" + "=" * 65)
    print("Training:", name)
    print("Bottleneck:", bottleneck)
    print("Parameters:", count_parameters(model))
    print("Denoising:", denoising)
    print("=" * 65)

    for epoch in range(1, AE_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_images = 0

        for clean, _ in train_loader:
            clean = clean.to(DEVICE, non_blocking=True)

            if denoising:
                inputs = add_noise(clean)
            else:
                inputs = clean

            optimizer.zero_grad()
            reconstructed = model(inputs)
            loss = criterion(reconstructed, clean)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * clean.size(0)
            total_images += clean.size(0)

        train_loss = total_loss / total_images
        val_mse = reconstruction_mse(
            model, val_loader, denoising=denoising
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_mse": val_mse
        })

        print(
            f"Epoch {epoch}/{AE_EPOCHS} | "
            f"Train MSE {train_loss:.6f} | "
            f"Validation MSE {val_mse:.6f}"
        )

        if val_mse < best_val:
            best_val = val_mse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)

    checkpoint = CHECKPOINT_DIR / f"q3_{name}_best.pth"
    torch.save({
        "model_state_dict": best_state,
        "bottleneck": bottleneck,
        "parameter_count": count_parameters(model),
        "best_epoch": best_epoch,
        "best_validation_mse": best_val,
        "denoising": denoising
    }, checkpoint)

    print("Best validation MSE:", best_val, "at epoch", best_epoch)
    return model, history, best_val, best_epoch


# ------------------------------------------------------------
# Train the three clean-image autoencoders
# ------------------------------------------------------------

results = {
    "seed": SEED,
    "bottleneck_sizes": BOTTLENECKS,
    "autoencoder_epochs": AE_EPOCHS,
    "noise": {
        "type": "Additive Gaussian noise",
        "standard_deviation_normalized_space": NOISE_STD,
        "clipping": "Valid normalized CIFAR-10 pixel range",
        "training_protocol": "No class labels; noisy input, clean target"
    },
    "clean_autoencoders": {},
    "denoising_autoencoder": {},
    "fixed_cnn_classification": {},
    "frozen_representation_probe": {}
}

models = {}
histories = {}

for bottleneck in BOTTLENECKS:
    name = f"clean_ae_{bottleneck}"
    model, history, best_val, best_epoch = train_autoencoder(
        name, bottleneck, denoising=False
    )

    models[name] = model
    histories[name] = history

    test_mse = reconstruction_mse(model, test_loader, denoising=False)

    results["clean_autoencoders"][str(bottleneck)] = {
        "bottleneck": bottleneck,
        "parameter_count": count_parameters(model),
        "best_epoch": best_epoch,
        "validation_reconstruction_mse": best_val,
        "test_reconstruction_mse": test_mse,
        "checkpoint": f"checkpoints/q3_{name}_best.pth"
    }

    print("Test reconstruction MSE:", test_mse)


# ------------------------------------------------------------
# Select clean AE using validation MSE only
# ------------------------------------------------------------

selected_bottleneck = min(
    BOTTLENECKS,
    key=lambda b: results["clean_autoencoders"][str(b)][
        "validation_reconstruction_mse"
    ]
)

selected_clean_ae = models[f"clean_ae_{selected_bottleneck}"]

print("\nSelected clean AE bottleneck:", selected_bottleneck)
print("Selection uses validation reconstruction MSE only.")


# ------------------------------------------------------------
# Train denoising AE with selected bottleneck
# ------------------------------------------------------------

denoising_ae, denoising_history, denoising_val, denoising_epoch = (
    train_autoencoder(
        "denoising_ae",
        selected_bottleneck,
        denoising=True
    )
)

histories["denoising_ae"] = denoising_history

denoising_test_mse = reconstruction_mse(
    denoising_ae, test_loader, denoising=True
)

results["denoising_autoencoder"] = {
    "bottleneck": selected_bottleneck,
    "parameter_count": count_parameters(denoising_ae),
    "best_epoch": denoising_epoch,
    "validation_reconstruction_mse": denoising_val,
    "test_reconstruction_mse": denoising_test_mse,
    "checkpoint": "checkpoints/q3_denoising_ae_best.pth"
}

print("Denoising AE test reconstruction MSE:", denoising_test_mse)


# ------------------------------------------------------------
# Fixed CNN from Q2: same architecture and selected checkpoint
# ------------------------------------------------------------

class FixedCNN(nn.Module):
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


cnn_checkpoint_path = CHECKPOINT_DIR / "q2_clean_cnn_best.pth"
if not cnn_checkpoint_path.exists():
    raise FileNotFoundError(
        "Missing Q2 CNN checkpoint: " + str(cnn_checkpoint_path)
    )

cnn_checkpoint = torch.load(
    cnn_checkpoint_path, map_location=DEVICE, weights_only=False
)

fixed_cnn = FixedCNN().to(DEVICE)
fixed_cnn.load_state_dict(cnn_checkpoint["model_state_dict"])
fixed_cnn.eval()

for parameter in fixed_cnn.parameters():
    parameter.requires_grad = False

print("\nLoaded fixed CNN from:", cnn_checkpoint_path)


# ------------------------------------------------------------
# Classifier evaluation on clean, corrupted and reconstructed
# images. CNN weights are never updated.
# ------------------------------------------------------------

def classify_condition(condition, ae=None):
    fixed_cnn.eval()
    correct = 0
    total = 0
    confidence_all = []
    confidence_correct = []
    confidence_wrong = []
    class_correct = [0] * 10
    class_total = [0] * 10
    errors = []
    generator = fixed_noise_generator()

    with torch.no_grad():
        offset = 0
        for clean, labels in test_loader:
            clean = clean.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            if condition == "clean":
                inputs = clean
            elif condition == "corrupted":
                inputs = add_noise(clean, generator)
            elif condition == "clean_ae_reconstruction":
                corrupted = add_noise(clean, generator)
                inputs = selected_clean_ae(corrupted)
            elif condition == "denoising_ae_reconstruction":
                corrupted = add_noise(clean, generator)
                inputs = denoising_ae(corrupted)
            else:
                raise ValueError(condition)

            outputs = fixed_cnn(inputs)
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
                pred_label = predictions[i].item()
                class_total[true_label] += 1

                if pred_label == true_label:
                    class_correct[true_label] += 1
                else:
                    errors.append({
                        "test_index": offset + i,
                        "true_label": true_label,
                        "predicted_label": pred_label,
                        "confidence": float(confidence[i].item())
                    })

            offset += labels.size(0)

    accuracy = correct / total
    return {
        "accuracy": accuracy,
        "mean_confidence": float(np.mean(confidence_all)),
        "mean_confidence_correct": (
            float(np.mean(confidence_correct)) if confidence_correct else None
        ),
        "mean_confidence_incorrect": (
            float(np.mean(confidence_wrong)) if confidence_wrong else None
        ),
        "number_of_errors": len(errors),
        "class_accuracy": {
            str(i): (
                class_correct[i] / class_total[i]
                if class_total[i] else 0.0
            )
            for i in range(10)
        },
        "errors": errors
    }


conditions = [
    "clean",
    "corrupted",
    "clean_ae_reconstruction",
    "denoising_ae_reconstruction"
]

for condition in conditions:
    print("\nFixed CNN evaluation:", condition)
    metrics = classify_condition(condition)
    results["fixed_cnn_classification"][condition] = metrics

    print(
        "Accuracy:", round(metrics["accuracy"], 4),
        "| Mean confidence:", round(metrics["mean_confidence"], 4),
        "| Errors:", metrics["number_of_errors"]
    )

    error_path = LOG_DIR / f"q3_{condition}_errors.json"
    with open(error_path, "w") as f:
        json.dump(metrics["errors"], f, indent=2)

    del results["fixed_cnn_classification"][condition]["errors"]


# ------------------------------------------------------------
# Frozen representation extraction
# Train a linear probe on frozen latent features.
# Encoder weights are not fine-tuned.
# ------------------------------------------------------------

def extract_features(model, loader):
    model.eval()
    features = []
    labels_all = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            z = model.encode(images)
            features.append(z.cpu())
            labels_all.append(labels.clone())

    return torch.cat(features, dim=0), torch.cat(labels_all, dim=0)


def train_linear_probe(model_name, model):
    print("\nExtracting frozen representations:", model_name)

    x_train, y_train = extract_features(model, train_eval_loader)
    x_val, y_val = extract_features(model, val_loader)
    x_test, y_test = extract_features(model, test_loader)

    # Standardize using training representations only.
    mean = x_train.mean(dim=0, keepdim=True)
    scale = x_train.std(dim=0, keepdim=True).clamp_min(1e-6)

    x_train = (x_train - mean) / scale
    x_val = (x_val - mean) / scale
    x_test = (x_test - mean) / scale

    probe = nn.Linear(x_train.shape[1], 10).to(DEVICE)
    optimizer = torch.optim.Adam(probe.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    best_val = 0.0
    best_epoch = 0
    best_state = None
    probe_history = []

    generator = torch.Generator().manual_seed(SEED)

    for epoch in range(1, PROBE_EPOCHS + 1):
        probe.train()
        permutation = torch.randperm(len(x_train), generator=generator)
        correct = 0
        total = 0

        for start in range(0, len(x_train), 512):
            idx = permutation[start:start + 512]
            xb = x_train[idx].to(DEVICE)
            yb = y_train[idx].to(DEVICE)

            optimizer.zero_grad()
            logits = probe(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            correct += (logits.argmax(1) == yb).sum().item()
            total += len(yb)

        probe.eval()
        with torch.no_grad():
            val_logits = probe(x_val.to(DEVICE))
            val_accuracy = (
                val_logits.argmax(1).cpu() == y_val
            ).float().mean().item()

        train_accuracy = correct / total
        probe_history.append({
            "epoch": epoch,
            "train_accuracy": train_accuracy,
            "validation_accuracy": val_accuracy
        })

        print(
            f"Probe epoch {epoch}/{PROBE_EPOCHS} | "
            f"Train {train_accuracy:.4f} | Val {val_accuracy:.4f}"
        )

        if val_accuracy > best_val:
            best_val = val_accuracy
            best_epoch = epoch
            best_state = copy.deepcopy(probe.state_dict())

    probe.load_state_dict(best_state)
    probe.eval()

    with torch.no_grad():
        test_logits = probe(x_test.to(DEVICE))
        test_accuracy = (
            test_logits.argmax(1).cpu() == y_test
        ).float().mean().item()

    probe_path = CHECKPOINT_DIR / f"q3_probe_{model_name}.pth"
    torch.save({
        "probe_state_dict": best_state,
        "feature_mean": mean,
        "feature_scale": scale,
        "best_epoch": best_epoch,
        "validation_accuracy": best_val,
        "test_accuracy": test_accuracy
    }, probe_path)

    del x_train, x_val, x_test
    del y_train, y_val, y_test
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "feature_dimension": int(model.bottleneck),
        "best_probe_epoch": best_epoch,
        "validation_linear_probe_accuracy": best_val,
        "test_linear_probe_accuracy": test_accuracy,
        "probe_checkpoint": str(probe_path),
        "probe_history": probe_history
    }


representation_models = {
    f"clean_ae_{b}": models[f"clean_ae_{b}"]
    for b in BOTTLENECKS
}
representation_models["denoising_ae"] = denoising_ae

for name, model in representation_models.items():
    results["frozen_representation_probe"][name] = train_linear_probe(
        name, model
    )


# ------------------------------------------------------------
# Save JSON and figures
# ------------------------------------------------------------

with open(RESULTS_DIR / "q3_results.json", "w") as f:
    json.dump(results, f, indent=2)

plt.figure(figsize=(10, 6))
for name, history in histories.items():
    plt.plot(
        [item["epoch"] for item in history],
        [item["validation_mse"] for item in history],
        marker="o",
        label=name
    )
plt.xlabel("Epoch")
plt.ylabel("Validation reconstruction MSE")
plt.title("Q3: Autoencoder validation reconstruction error")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "q3_reconstruction_curves.png", dpi=200)
plt.close()

plt.figure(figsize=(9, 5))
names = list(results["clean_autoencoders"].keys())
val_errors = [
    results["clean_autoencoders"][b]["validation_reconstruction_mse"]
    for b in names
]
test_errors = [
    results["clean_autoencoders"][b]["test_reconstruction_mse"]
    for b in names
]

x = np.arange(len(names))
width = 0.35
plt.bar(x - width / 2, val_errors, width, label="Validation")
plt.bar(x + width / 2, test_errors, width, label="Test")
plt.xticks(x, names)
plt.xlabel("Bottleneck dimension")
plt.ylabel("Reconstruction MSE")
plt.title("Q3: Bottleneck capacity comparison")
plt.legend()
plt.tight_layout()
plt.savefig(FIGURES_DIR / "q3_bottleneck_comparison.png", dpi=200)
plt.close()

plt.figure(figsize=(9, 5))
condition_names = list(results["fixed_cnn_classification"].keys())
condition_acc = [
    results["fixed_cnn_classification"][n]["accuracy"]
    for n in condition_names
]
plt.bar(range(len(condition_names)), condition_acc)
plt.xticks(
    range(len(condition_names)),
    condition_names,
    rotation=20,
    ha="right"
)
plt.ylabel("Fixed CNN test accuracy")
plt.title("Q3: Classification under corruption and reconstruction")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "q3_classifier_comparison.png", dpi=200)
plt.close()

print("\n" + "=" * 65)
print("Q3 COMPLETE")
print("Results: results/q3_results.json")
print("Figures:")
print(" figures/q3_reconstruction_curves.png")
print(" figures/q3_bottleneck_comparison.png")
print(" figures/q3_classifier_comparison.png")
print("Checkpoints: checkpoints/q3_*")
print("Probe checkpoints: checkpoints/q3_probe_*")
print("Error logs: logs/q3_*")
print("Selected clean AE bottleneck:", selected_bottleneck)
print("=" * 65)