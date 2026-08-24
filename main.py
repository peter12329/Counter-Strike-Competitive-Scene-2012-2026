from data_loading import load_data, encode_categorical, get_features

import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import silhouette_score

from visuals import (
    plot_dendrogram,
    plot_elbow,
    plot_tsne,
    plot_pca_variance,
    plot_pca_clusters,
    plot_cluster_scatter,
    plot_svd
)

def main():

    # ================
    # DATA_LOADING
    # ================

    #loading data
    player_stats = load_data("data sets/player_stats.csv")
    player_stats, role_dummies = encode_categorical(player_stats, "primary_role", sep="/")

    #feature variables 
    base_columns = ["peak_hltv_rating", "career_kd_ratio", "career_headshot_pct"]
    features = get_features(base_columns) 


    # ================
    # K-MEANS CLUSTERING
    # ================

    #Pipeline
    pipeline = make_pipeline(
        StandardScaler(),
        KMeans(
            n_clusters=4,
            random_state=42,
            n_init=10
        )
    )

    #Fit
    player_stats["cluster"] = pipeline.fit_predict(player_stats[features])

    #X scaled
    X_scaled = pipeline.named_steps["standardscaler"].transform(player_stats[features])

    # ================
    # CLUSTER ANALYSIS
    # ================

    #finding cluster labels
    ct = pd.crosstab(player_stats["cluster"],player_stats["primary_role"])
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100

    # Elbow Method
    k_range = range(2, 11)
    inertias = []

    for k in k_range:
        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)

        
    # ================
    # PRINT VALUES
    # ================

    print(player_stats.groupby("cluster")
          [["peak_hltv_rating","career_kd_ratio","career_headshot_pct"]].mean())
    print()

    print("Cluster Role Distribution:")
    print(ct_pct)
    print()
    
    #cluster
    cluster_labels = {
        0: "Rifler-dominant",
        1: "AWPer-dominant",
        2: "Mixed",
        3: "Mixed"
    }
    
    print("Cluster Labels:")
    for cluster, label in cluster_labels.items():
        print(f"Cluster {cluster}: {label}")

    print()
    print("Inertia:", round(pipeline.named_steps["kmeans"].inertia_, 2))
    print()

    # ================
    # VISUALS
    # ================

    plot_dendrogram(X_scaled, player_stats)

    plot_elbow(k_range, inertias)

    plot_tsne(X_scaled, player_stats)

    plot_pca_variance(X_scaled)

    plot_pca_clusters(X_scaled, player_stats)

    plot_cluster_scatter(player_stats)

    plot_svd(X_scaled, player_stats)

if __name__ == "__main__":
    main()