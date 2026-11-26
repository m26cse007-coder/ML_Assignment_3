
import os
import json
import time
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 26007
SAMPLE_SIZE = 10000

C_VALUES = [0.01, 0.1, 1, 10, 100]
KERNELS = ["linear", "rbf", "poly"]

os.makedirs("results", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)

print("Loading fixed CNN representations...", flush=True)

data = np.load("results/q4_features.npz")

X_train = data["X_train"]
y_train = data["y_train"]
X_val = data["X_val"]
y_val = data["y_val"]

# Select a fixed stratified 10,000-example training sample.
X_sample, _, y_sample, _ = train_test_split(
    X_train,
    y_train,
    train_size=SAMPLE_SIZE,
    random_state=SEED,
    stratify=y_train
)

print("SVM training sample:", X_sample.shape)
print("Validation set:", X_val.shape)
print("Kernels:", KERNELS)
print("C values:", C_VALUES)
print("\nStarting SVM experiments...\n", flush=True)

results = []

for kernel in KERNELS:
    for C in C_VALUES:

        print(
            f"Training SVM: kernel={kernel}, C={C}",
            flush=True
        )

        start = time.time()

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(
                C=C,
                kernel=kernel,
                degree=3,
                gamma="scale",
                cache_size=1500
            ))
        ])

        model.fit(X_sample, y_sample)

        train_accuracy = model.score(X_sample, y_sample)
        val_accuracy = model.score(X_val, y_val)

        svm = model.named_steps["svm"]

        support_vector_count = int(
            np.sum(svm.n_support_)
        )

        support_fraction = (
            support_vector_count / len(y_sample)
        )

        elapsed = time.time() - start

        row = {
            "kernel": kernel,
            "C": C,
            "train_accuracy": float(train_accuracy),
            "validation_accuracy": float(val_accuracy),
            "support_vectors": support_vector_count,
            "support_vector_fraction": float(support_fraction),
            "training_samples": len(y_sample),
            "time_seconds": round(elapsed, 2)
        }

        results.append(row)

        print(
            f"Train={train_accuracy:.4f} | "
            f"Validation={val_accuracy:.4f} | "
            f"Support fraction={support_fraction:.4f} | "
            f"Time={elapsed:.1f}s\n",
            flush=True
        )

# Save every experiment.
df = pd.DataFrame(results)

df.to_csv(
    "results/q4_svm_results.csv",
    index=False
)

# Select using validation accuracy only.
# In a tie, prefer the smaller C.
df_sorted = df.sort_values(
    by=["validation_accuracy", "C"],
    ascending=[False, True]
)

best_row = df_sorted.iloc[0]

best_kernel = str(best_row["kernel"])
best_C = float(best_row["C"])

print("\nSVM VALIDATION RESULTS")
print(df.to_string(index=False))

print("\nSELECTED MODEL (VALIDATION ONLY)")
print("Kernel:", best_kernel)
print("C:", best_C)
print("Validation accuracy:", best_row["validation_accuracy"])

# Refit the selected configuration on the same fixed training sample.
# Do not evaluate the test set here.
best_model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        C=best_C,
        kernel=best_kernel,
        degree=3,
        gamma="scale",
        cache_size=1500
    ))
])

best_model.fit(X_sample, y_sample)

joblib.dump(
    best_model,
    "checkpoints/q4_best_svm.joblib"
)

summary = {
    "representation": "Frozen Q2 CNN features, global average pooled",
    "feature_dimension": int(X_sample.shape[1]),
    "training_sample_size": int(len(y_sample)),
    "validation_size": int(len(y_val)),
    "C_values": C_VALUES,
    "kernels": KERNELS,
    "selection_metric": "Validation accuracy",
    "selected_kernel": best_kernel,
    "selected_C": best_C,
    "selected_validation_accuracy": float(
        best_row["validation_accuracy"]
    ),
    "test_set_used_for_selection": False
}

with open("results/q4_svm_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\nQ4(a) SVM EXPERIMENTS COMPLETE")
print("Saved: results/q4_svm_results.csv")
print("Saved: results/q4_svm_summary.json")
print("Saved: checkpoints/q4_best_svm.joblib")
print("Official test set was NOT used.")
