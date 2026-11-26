
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    homogeneity_score,
    completeness_score,
    v_measure_score,
    accuracy_score
)
from scipy.optimize import linear_sum_assignment

SEED = 26007
CLUSTER_COUNTS = [8, 10, 12]
SILHOUETTE_SAMPLE = 2000

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

os.makedirs("results/q4_clustering", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)

print("Loading fixed CNN features...")

data = np.load("results/q4_features.npz")

X_train = data["X_train"]
X_val = data["X_val"]
X_test = data["X_test"]

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

# Standardization is fitted only on training features.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# Use a fixed validation subset for silhouette computation.
rng = np.random.default_rng(SEED)
val_indices = rng.choice(
    len(X_val_scaled),
    size=min(SILHOUETTE_SAMPLE, len(X_val_scaled)),
    replace=False
)
X_val_sample = X_val_scaled[val_indices]

selection_results = []
candidate_models = {}

print("\nSelecting cluster count using validation silhouette scores.")
print("No class labels are used in this selection.\n", flush=True)

for k in CLUSTER_COUNTS:

    print(f"Fitting MiniBatchKMeans with k={k}...", flush=True)

    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=SEED,
        batch_size=2048,
        n_init=3,
        max_iter=100,
        reassignment_ratio=0.01
    )

    model.fit(X_train_scaled)

    val_clusters = model.predict(X_val_sample)

    score = silhouette_score(
        X_val_sample,
        val_clusters,
        metric="euclidean"
    )

    selection_results.append({
        "method": "MiniBatchKMeans",
        "clusters": k,
        "validation_silhouette": float(score),
        "training_inertia": float(model.inertia_)
    })

    candidate_models[k] = model

    print(
        f"k={k} | validation silhouette={score:.5f} | "
        f"training inertia={model.inertia_:.2f}",
        flush=True
    )

selection_df = pd.DataFrame(selection_results)

selection_df.to_csv(
    "results/q4_clustering/cluster_selection.csv",
    index=False
)

best_position = selection_df["validation_silhouette"].idxmax()
best_k = int(selection_df.loc[best_position, "clusters"])

print("\nSELECTED CLUSTERING MODEL")
print("Method: MiniBatchKMeans")
print("Number of clusters:", best_k)
print(
    "Validation silhouette:",
    selection_df.loc[best_position, "validation_silhouette"]
)

# Final model is fitted on training representations only.
final_model = candidate_models[best_k]

# Save scaler and clustering model.
joblib.dump(
    {
        "scaler": scaler,
        "cluster_model": final_model,
        "method": "MiniBatchKMeans",
        "n_clusters": best_k,
        "seed": SEED
    },
    "checkpoints/q4_best_clustering.joblib"
)

# Assign test examples to clusters BEFORE accessing test labels.
X_test_scaled = scaler.transform(X_test)
test_clusters = final_model.predict(X_test_scaled)

np.save(
    "results/q4_clustering/test_cluster_assignments.npy",
    test_clusters
)

print("\nTest cluster assignments completed.")
print("Test examples assigned:", len(test_clusters))

# Now, and only now, use test labels for evaluation.
y_test = data["y_test"]

assert len(y_test) == len(test_clusters)

# Unsupervised clustering evaluation.
ari = adjusted_rand_score(y_test, test_clusters)
nmi = normalized_mutual_info_score(y_test, test_clusters)
homogeneity = homogeneity_score(y_test, test_clusters)
completeness = completeness_score(y_test, test_clusters)
v_measure = v_measure_score(y_test, test_clusters)

# Contingency table: rows=clusters, columns=true classes.
contingency = np.zeros((best_k, 10), dtype=np.int64)

for cluster_id in range(best_k):
    for class_id in range(10):
        contingency[cluster_id, class_id] = np.sum(
            (test_clusters == cluster_id) & (y_test == class_id)
        )

contingency_df = pd.DataFrame(
    contingency,
    index=[f"cluster_{i}" for i in range(best_k)],
    columns=CLASS_NAMES
)

contingency_df.to_csv(
    "results/q4_clustering/test_cluster_class_table.csv"
)

# Hungarian matching is used only as a post-hoc evaluation metric.
row_ind, col_ind = linear_sum_assignment(-contingency)

matched_count = int(contingency[row_ind, col_ind].sum())
hungarian_accuracy = matched_count / len(y_test)

# Majority class purity is another descriptive evaluation metric.
cluster_purity = (
    contingency.max(axis=1).sum() / len(y_test)
)

# Per-cluster majority class descriptions.
cluster_descriptions = []

for cluster_id in range(best_k):
    counts = contingency[cluster_id]
    dominant_class = int(np.argmax(counts))

    cluster_descriptions.append({
        "cluster": cluster_id,
        "size": int(counts.sum()),
        "dominant_class": CLASS_NAMES[dominant_class],
        "dominant_class_count": int(counts[dominant_class]),
        "dominant_class_fraction": (
            float(counts[dominant_class] / counts.sum())
            if counts.sum() else 0.0
        )
    })

pd.DataFrame(cluster_descriptions).to_csv(
    "results/q4_clustering/cluster_descriptions.csv",
    index=False
)

# Compare with the already selected Q4(a) SVM.
svm_model = joblib.load("checkpoints/q4_best_svm.joblib")
svm_predictions = svm_model.predict(X_test)

svm_accuracy = accuracy_score(y_test, svm_predictions)

# Per-class SVM accuracy and pair-restricted cluster purity.
class_comparison = []

for class_id, class_name in enumerate(CLASS_NAMES):
    mask = y_test == class_id

    class_comparison.append({
        "class": class_name,
        "test_examples": int(mask.sum()),
        "svm_accuracy": float(
            np.mean(svm_predictions[mask] == y_test[mask])
        ),
        "dominant_cluster": int(
            np.bincount(test_clusters[mask], minlength=best_k).argmax()
        )
    })

pd.DataFrame(class_comparison).to_csv(
    "results/q4_clustering/per_class_svm_comparison.csv",
    index=False
)

# Compare how well clustering separates the three difficult class pairs.
difficult_pairs = [
    (3, 5),  # cat and dog
    (1, 9),  # automobile and truck
    (0, 8)   # airplane and ship
]

pair_comparisons = []

for class_a, class_b in difficult_pairs:

    mask = (y_test == class_a) | (y_test == class_b)

    pair_clusters = test_clusters[mask]
    pair_labels = y_test[mask]
    pair_svm_predictions = svm_predictions[mask]

    pair_purity_numerator = 0

    for cluster_id in range(best_k):
        cluster_mask = pair_clusters == cluster_id

        if np.any(cluster_mask):
            count_a = np.sum(pair_labels[cluster_mask] == class_a)
            count_b = np.sum(pair_labels[cluster_mask] == class_b)
            pair_purity_numerator += max(count_a, count_b)

    pair_cluster_purity = (
        pair_purity_numerator / len(pair_labels)
    )

    pair_svm_accuracy = np.mean(
        pair_svm_predictions == pair_labels
    )

    pair_comparisons.append({
        "class_pair": (
            CLASS_NAMES[class_a] + "_vs_" + CLASS_NAMES[class_b]
        ),
        "examples": int(len(pair_labels)),
        "svm_pair_accuracy": float(pair_svm_accuracy),
        "pair_restricted_cluster_purity": float(pair_cluster_purity)
    })

pd.DataFrame(pair_comparisons).to_csv(
    "results/q4_clustering/difficult_pair_comparison.csv",
    index=False
)

summary = {
    "method": "MiniBatchKMeans",
    "selected_clusters": best_k,
    "selection_metric": "Validation silhouette score",
    "test_labels_used_for_selection": False,
    "test_labels_used_only_after_assignment": True,
    "test_ari": float(ari),
    "test_nmi": float(nmi),
    "test_homogeneity": float(homogeneity),
    "test_completeness": float(completeness),
    "test_v_measure": float(v_measure),
    "test_hungarian_accuracy": float(hungarian_accuracy),
    "test_cluster_purity": float(cluster_purity),
    "svm_test_accuracy": float(svm_accuracy),
    "test_examples": int(len(y_test))
}

with open(
    "results/q4_clustering/q4_clustering_summary.json", "w"
) as f:
    json.dump(summary, f, indent=4)

print("\nQ4(c) CLUSTERING RESULTS")
print("Selected clusters:", best_k)
print("Test ARI:", round(ari, 4))
print("Test NMI:", round(nmi, 4))
print("Test homogeneity:", round(homogeneity, 4))
print("Test completeness:", round(completeness, 4))
print("Test V-measure:", round(v_measure, 4))
print("Test Hungarian accuracy:", round(hungarian_accuracy, 4))
print("Test cluster purity:", round(cluster_purity, 4))
print("SVM test accuracy:", round(svm_accuracy, 4))

print("\nDIFFICULT CLASS PAIR COMPARISON")
print(pd.DataFrame(pair_comparisons).to_string(index=False))

print("\nQ4(c) COMPLETE")
print("Results saved in results/q4_clustering/")
