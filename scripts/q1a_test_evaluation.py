
import json
import torch
import torch.nn as nn
from torchvision.datasets import CIFAR10
from torchvision import transforms
from torch.utils.data import DataLoader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 256

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

test_data = CIFAR10(
    root="data",
    train=False,
    download=False,
    transform=transform
)

test_loader = DataLoader(
    test_data,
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

configs = {
    "mlp_512_256": (512, 256),
    "mlp_384_384": (384, 384)
}

criterion = nn.CrossEntropyLoss()
results = {}

with open("results/q1_results.json", "r") as f:
    previous_results = json.load(f)

print("Device:", DEVICE)
print("Official CIFAR-10 test images:", len(test_data))

for name, widths in configs.items():
    model = MLP(*widths).to(DEVICE)

    state = torch.load(
        f"checkpoints/{name}.pth",
        map_location=DEVICE,
        weights_only=True
    )
    model.load_state_dict(state)
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            output = model(x)
            loss = criterion(output, y)

            total_loss += loss.item() * y.size(0)
            correct += (output.argmax(1) == y).sum().item()
            total += y.size(0)

    test_loss = total_loss / total
    test_accuracy = correct / total

    history = previous_results[name]
    best_epoch = max(
        range(len(history["val_accuracy"])),
        key=lambda i: history["val_accuracy"][i]
    )

    results[name] = {
        "parameters": history["parameters"],
        "best_validation_epoch": best_epoch + 1,
        "best_validation_accuracy": history["val_accuracy"][best_epoch],
        "epoch10_validation_accuracy": history["val_accuracy"][-1],
        "epoch10_test_accuracy": test_accuracy,
        "epoch10_test_loss": test_loss
    }

    print("\n", name)
    print("Parameters:", history["parameters"])
    print("Best validation epoch:", best_epoch + 1)
    print("Best validation accuracy:", round(history["val_accuracy"][best_epoch], 4))
    print("Epoch 10 validation accuracy:", round(history["val_accuracy"][-1], 4))
    print("Epoch 10 test accuracy:", round(test_accuracy, 4))
    print("Epoch 10 test loss:", round(test_loss, 4))

with open("results/q1a_test_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nSaved: results/q1a_test_results.json")
print("Q1(a) test evaluation completed.")
