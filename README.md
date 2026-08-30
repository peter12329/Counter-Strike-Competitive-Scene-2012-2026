# CS:GO/CS2 Player Role Clustering

## About

This project uses unsupervised machine learning to group professional CS:GO/CS2 players into archetypes based on individual performance statistics — without telling the model each player's actual competitive role in advance.

## Objective

To determine whether player performance statistics alone can recover real, human-assigned CS roles (AWPer, Rifler, IGL, etc.) through clustering, and to validate the discovered groups against each player's actual tagged role.

## Dataset

* **Number of records:** 73 professional players
* **Clustering features used:** 3 (`peak_hltv_rating`, `career_kd_ratio`, `career_headshot_pct`)
* **Validation-only variable (not used in clustering):** `primary_role`
* **Dataset source:** self-compiled CS:GO & CS2 competitive scene dataset (2012–2026)

### Data Preparation

Because this is unsupervised learning, there is no target variable to predict — the goal is to discover natural groupings in the data itself. The `primary_role` column was deliberately withheld from the clustering step and used only afterward, to check whether the discovered clusters matched real, human-assigned CS roles.

Some players carry combination role tags (e.g. `AWPer/IGL`, `Rifler/IGL`), so validation had to account for players belonging to more than one role category at once (see Cluster Role Distribution below).

## Data Preprocessing

1. Loaded player statistics into a DataFrame.
2. Selected 3 numeric performance features for clustering: `peak_hltv_rating`, `career_kd_ratio`, `career_headshot_pct`.
3. Fit K-Means with `k=4` clusters.
4. Cross-referenced each resulting cluster against the (unused-in-training) `primary_role` column to check real-world alignment.

## Machine Learning Model

### K-Means Clustering

K-Means was used because this is an unsupervised grouping task with no labeled target variable — the goal is to discover structure in the data, not predict a known outcome.

**Input:** 3 performance features per player
**Output:** A cluster assignment (0–3) per player, later mapped to a human-readable label based on the dominant `primary_role` found within each cluster

## Model Results

### Cluster Feature Averages

| Cluster | Rating | K/D | Headshot % |
|---|---|---|---|
| 0 | 1.157 | 1.141 | 49.79% |
| 1 | 1.069 | 1.035 | 48.04% |
| 2 | 1.337 | 1.307 | 43.23% |
| 3 | 1.169 | 1.148 | 37.02% |

### Cluster Role Distribution (%)

| Cluster | AWPer | AWPer/IGL | AWPer/Rifler | Entry | IGL | IGL/AWPer | IGL/Rifler | Lurker | Rifler | Rifler/IGL | Support | Support/Clutch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 0.0 | 0.0 | 5.9 | 0.0 | 0.0 | 2.9 | 2.9 | 88.2 | 0.0 | 0.0 | 0.0 |
| 1 | 4.3 | 4.3 | 0.0 | 8.7 | 34.8 | 4.3 | 0.0 | 0.0 | 30.4 | 8.7 | 0.0 | 4.3 |
| 2 | 0.0 | 0.0 | 66.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 33.3 | 0.0 | 0.0 | 0.0 |
| 3 | 76.9 | 15.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 7.7 | 0.0 |

### Cluster Labels

| Cluster | Label | Basis |
|---|---|---|
| 0 | Rifler-dominant | 88.2% pure `Rifler` |
| 1 | IGL-leaning (mixed) | Highest single tag is `IGL` (34.8%), no majority role |
| 2 | AWPer/Rifler hybrid | 66.7% `AWPer/Rifler`, 33.3% `Rifler` (n=3 — very small sample) |
| 3 | AWPer-dominant | 76.9% `AWPer` + 15.4% `AWPer/IGL` = 92.3% carry an AWPer tag |

**Inertia:** 54.03

### Interpretation

Clusters 0 and 3 recovered clean, recognizable CS roles (Rifler and AWPer respectively) using only 3 performance stats. Cluster 1 did not converge on a single dominant role — its highest share (IGL, 34.8%) is well short of a majority, suggesting these players' stats sit in an ambiguous middle ground between roles. Cluster 2 is difficult to interpret meaningfully due to its very small size (3 players).

## Limitations

* **Small dataset** — 73 players total, and one cluster (Cluster 2) contains only 3 players, too few to draw reliable conclusions from.
* **Reduced feature set** — this run clustered on 3 raw performance stats only; role information (multi-label role dummies) was used solely for post-hoc validation, not as clustering input. An earlier version of this analysis that included role-derived features as clustering inputs achieved much stronger alignment with real roles (near-total purity in 3 of 4 clusters) and a different inertia value — results here are sensitive to that feature choice.
* **No scaling confirmed** — inertia magnitude suggests these 3 features may not have been standardized before clustering, which can let higher-variance features (e.g. headshot %) dominate distance calculations.
* **k=4 not re-justified for this feature set** — the elbow-method justification for `k=4` was established using the fuller feature set, not necessarily this 3-feature version.
* **Automatic role-labeling logic needs review** — the dominant-role label assigned to each cluster should be re-checked against the role-distribution table directly; the labels shown above have been corrected from an earlier mismatched version.

## Conclusion

This project demonstrates that even a small number of individual performance statistics can partially recover real competitive roles in CS:GO/CS2 through unsupervised clustering, with Rifler and AWPer archetypes emerging clearly. IGL identification was weaker in this run than in a version that used role-derived features directly, suggesting in-game leadership is harder to detect from raw performance stats alone. Future improvements could include re-incorporating role dummy variables into the clustering features, standardizing inputs before clustering, and re-running the elbow method on this specific feature set to confirm `k=4` is still the right choice.

## Technologies

* Python
* Pandas
* Scikit-learn
* Matplotlib