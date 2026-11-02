
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

from visuals import (
    plot_cluster_scatter,
)

from sklearn.metrics import adjusted_rand_score

# =========================
# LOAD DATASET
# =========================

DATA_PATH = Path(__file__).parent / "data sets" / "player_stats.csv"

player_stats = pd.read_csv(DATA_PATH)


# =========================
# FEATURE SETS
# =========================

all_features = [
    "peak_hltv_rating",
    "career_kd_ratio",
    "career_headshot_pct"
]

feature_sets = {
    "A - Original": [
        "peak_hltv_rating",
        "career_kd_ratio",
        "career_headshot_pct"
    ],

    "B - Without Rating": [
        "career_kd_ratio",
        "career_headshot_pct"
    ],

    "C - Without K/D": [
        "peak_hltv_rating",
        "career_headshot_pct"
    ]
}


# =========================
# DATA CLEANING
# =========================

player_stats[all_features] = player_stats[all_features].apply(
    pd.to_numeric,
    errors="coerce"
)

# Use the same players in every experiment
experiment_data = player_stats.dropna(
    subset=all_features
).copy()

print("Players included:", len(experiment_data))


# =========================
# FEATURE EXPERIMENT
# =========================

print("\nFEATURE SELECTION COMPARISON")
print("=" * 45)

model_labels = {}

for name, selected_features in feature_sets.items():

    pipeline = make_pipeline(
        StandardScaler(),
        KMeans(
            n_clusters=4,
            random_state=42,
            n_init=50
        )
    )

    labels = pipeline.fit_predict(
        experiment_data[selected_features]
    )

    X_scaled = pipeline.named_steps[
        "standardscaler"
    ].transform(experiment_data[selected_features])

    score = silhouette_score(X_scaled, labels)

    cluster_sizes = (
        pd.Series(labels)
        .value_counts()
        .sort_index()
        .to_dict()
    )

    model_labels[name] = labels

    print(f"\n{name}")
    print("-" * 30)
    print("Features:", selected_features)
    print("Silhouette:", round(score, 3))
    print("Inertia:", round(
        pipeline.named_steps["kmeans"].inertia_, 2
    ))
    print("Cluster Sizes:", cluster_sizes)

# =========================
# CONSENSUS CLUSTERING
# =========================

# Get B and C cluster assignments
labels_B = model_labels["B - Without Rating"]
labels_C = model_labels["C - Without K/D"]


# Compare whether pairs of players
# belong to the same cluster in B and C

same_B = (
    labels_B[:, None] == labels_B[None, :]
).astype(float)

same_C = (
    labels_C[:, None] == labels_C[None, :]
).astype(float)


# Co-association matrix:
# 1.0 = both models put the pair together
# 0.5 = only one model puts the pair together
# 0.0 = neither model puts the pair together

consensus_matrix = (same_B + same_C) / 2


# Convert similarity into distance
consensus_distance = 1 - consensus_matrix

np.fill_diagonal(consensus_distance, 0)


# =========================
# FINAL CONSENSUS MODEL
# =========================

consensus_model = AgglomerativeClustering(
    n_clusters=4,
    metric="precomputed",
    linkage="average"
)

consensus_labels = consensus_model.fit_predict(
    consensus_distance
)

experiment_data["consensus_cluster"] = consensus_labels


# =========================
# CONSENSUS RESULTS
# =========================

consensus_score = silhouette_score(
    consensus_distance,
    consensus_labels,
    metric="precomputed"
)

print("\nCONSENSUS CLUSTERING RESULTS")
print("=" * 45)

print("Silhouette:", round(consensus_score, 3))

print("\nCluster Sizes:")
print(
    experiment_data["consensus_cluster"]
    .value_counts()
    .sort_index()
    .to_dict()
)


# =========================
# PERFORMANCE ANALYSIS
# =========================

print("\nCONSENSUS CLUSTER PERFORMANCE AVERAGES:")

print(
    experiment_data.groupby("consensus_cluster")[all_features]
    .mean()
    .round(3)
)


# =========================
# ROLE DISTRIBUTION
# =========================

print("\nCONSENSUS PRIMARY ROLE DISTRIBUTION:")

role_distribution = pd.crosstab(
    experiment_data["consensus_cluster"],
    experiment_data["primary_role"],
    normalize="index"
) * 100

print(role_distribution.round(2))


# =========================
# SAVE RESULTS
# =========================

experiment_data.to_csv(
    "consensus_clustering_results.csv",
    index=False
)

print("\nResults saved to consensus_clustering_results.csv")


# =========================
# CLUSTER AGREEMENT (ARI)
# =========================

print("\nCLUSTER AGREEMENT (ARI)")
print("=" * 40)

print(
    "B vs C:",
    round(adjusted_rand_score(labels_B, labels_C), 3)
)

print(
    "Consensus vs B:",
    round(adjusted_rand_score(consensus_labels, labels_B), 3)
)

print(
    "Consensus vs C:",
    round(adjusted_rand_score(consensus_labels, labels_C), 3)
)
    
# =========================
# PLOT CONSENSUS CLUSTERS
# =========================

player_stats = experiment_data.copy()
player_stats["cluster"] = consensus_labels

plot_cluster_scatter(player_stats)

