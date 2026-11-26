
import os
import json
import itertools
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import accuracy_score, confusion_matrix

os.makedirs("results/q4_pairs", exist_ok=True)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

print("Loading fixed features and selected SVM...")

data = np.load("results/q4_features.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_test = data["X_test"]
y_test = data["y_test"]

# Recreate exactly the same stratified 10,000-example training sample.
from sklearn.model_selection import train_test_split

X_sample, _, y_sample, _ = train_test_split(
    X_train,
    y_train,
    train_size=10000,
    random_state=26007,
    stratify=y_train
)

model = joblib.load("checkpoints/q4_best_svm.joblib")

scaler = model.named_steps["scaler"]
svm = model.named_steps["svm"]

print("Selected SVM:", svm.kernel, "C =", svm.C)

# Official test evaluation: performed after model selection.
print("\nEvaluating selected SVM on official test set...")

predictions = model.predict(X_test)

test_accuracy = accuracy_score(y_test, predictions)

print("Official test accuracy:", round(test_accuracy, 4))

cm = confusion_matrix(y_test, predictions)

pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
).to_csv("results/q4_pairs/test_confusion_matrix.csv")

# Save test summary.
summary = {
    "kernel": svm.kernel,
    "C": float(svm.C),
    "validation_accuracy": 0.6466,
    "test_accuracy": float(test_accuracy),
    "test_examples": int(len(y_test)),
    "representation_dimension": int(X_test.shape[1])
}

with open("results/q4_pairs/q4_svm_test_summary.json", "w") as f:
    json.dump(summary, f, indent=4)


# Identify difficult class pairs using bidirectional test confusions.
pair_errors = []

for i, j in itertools.combinations(range(10), 2):
    errors_ij = int(np.sum((y_test == i) & (predictions == j)))
    errors_ji = int(np.sum((y_test == j) & (predictions == i)))

    pair_errors.append({
        "class_1": CLASS_NAMES[i],
        "class_2": CLASS_NAMES[j],
        "class_1_id": i,
        "class_2_id": j,
        "errors_1_to_2": errors_ij,
        "errors_2_to_1": errors_ji,
        "bidirectional_errors": errors_ij + errors_ji
    })

pair_df = pd.DataFrame(pair_errors).sort_values(
    "bidirectional_errors",
    ascending=False
)

pair_df.to_csv(
    "results/q4_pairs/all_class_pair_errors.csv",
    index=False
)

selected_pairs = pair_df.head(3)

print("\nTHREE MOST CONFUSED CLASS PAIRS")
print(selected_pairs.to_string(index=False))


# Obtain one-vs-one decision margins for all 45 class pairs.
# This is diagnostic analysis, not model selection.
svm.decision_function_shape = "ovo"

X_test_scaled = scaler.transform(X_test)
test_pair_margins = svm.decision_function(X_test_scaled)

class_pairs = list(itertools.combinations(range(10), 2))

# Support vectors from the original SVM training sample.
support_indices = svm.support_
support_labels = y_sample[support_indices]

X_support = X_sample[support_indices]
X_support_scaled = scaler.transform(X_support)

support_predictions = model.predict(X_support)

support_pair_margins = svm.decision_function(X_support_scaled)


for _, pair in selected_pairs.iterrows():

    i = int(pair["class_1_id"])
    j = int(pair["class_2_id"])

    pair_name = (
        f"{CLASS_NAMES[i]}_vs_{CLASS_NAMES[j]}"
    )

    print("\nAnalysing:", pair_name)

    pair_column = class_pairs.index((i, j))

    # Test examples whose true class is either member of this pair.
    test_mask = (y_test == i) | (y_test == j)

    test_indices = np.where(test_mask)[0]

    test_rows = pd.DataFrame({
        "test_index": test_indices,
        "true_label": y_test[test_indices],
        "true_class": [
            CLASS_NAMES[x] for x in y_test[test_indices]
        ],
        "predicted_label": predictions[test_indices],
        "predicted_class": [
            CLASS_NAMES[x] for x in predictions[test_indices]
        ],
        "pairwise_margin": test_pair_margins[
            test_indices, pair_column
        ],
        "absolute_margin": np.abs(
            test_pair_margins[test_indices, pair_column]
        )
    })

    test_rows["correct"] = (
        test_rows["true_label"] == test_rows["predicted_label"]
    )

    # Closest 20 test examples to this pair's decision boundary.
    closest_test = test_rows.sort_values(
        "absolute_margin"
    ).head(20)

    closest_test.to_csv(
        f"results/q4_pairs/{pair_name}_closest_test.csv",
        index=False
    )

    # Training support vectors belonging to either class.
    sv_mask = (support_labels == i) | (support_labels == j)

    pair_sv_positions = np.where(sv_mask)[0]

    sv_rows = pd.DataFrame({
        "training_sample_index": support_indices[pair_sv_positions],
        "true_label": support_labels[pair_sv_positions],
        "true_class": [
            CLASS_NAMES[x] for x in support_labels[pair_sv_positions]
        ],
        "predicted_label": support_predictions[pair_sv_positions],
        "predicted_class": [
            CLASS_NAMES[x] for x in support_predictions[pair_sv_positions]
        ],
        "pairwise_margin": support_pair_margins[
            pair_sv_positions, pair_column
        ],
        "absolute_margin": np.abs(
            support_pair_margins[pair_sv_positions, pair_column]
        )
    })

    # Closest 20 support vectors to the pairwise boundary.
    closest_sv = sv_rows.sort_values(
        "absolute_margin"
    ).head(20)

    closest_sv.to_csv(
        f"results/q4_pairs/{pair_name}_closest_support_vectors.csv",
        index=False
    )

    print("Test examples examined:", len(test_rows))
    print("Support vectors from these classes:", len(sv_rows))
    print("Test errors within these two true classes:",
          int((~test_rows["correct"]).sum()))

print("\nQ4(b) COMPLETE")
print("Official test accuracy:", round(test_accuracy, 4))
print("Results saved in results/q4_pairs/")
