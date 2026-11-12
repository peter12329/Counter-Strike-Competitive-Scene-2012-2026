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
            n_clusters=5,
            random_state=42,
            n_init=50
        )
    )

    #Fit
    player_stats["cluster"] = pipeline.fit_predict(player_stats[features])

    #X scaled
    X_scaled = pipeline[:-1].transform(player_stats[features])

    # ================
    # CLUSTER ANALYSIS
    # ================

        # Separate primary and secondary roles
    player_stats[["main_role", "secondary_role"]] = (
        player_stats["primary_role"].str.split("/", n=1, expand=True)
    )

    player_stats["secondary_role"] = (
        player_stats["secondary_role"].fillna("None")
    )

    # Primary role distribution
    primary_pct = pd.crosstab(
        player_stats["cluster"],
        player_stats["main_role"],
        normalize="index"
    ) * 100

    # Secondary role distribution
    secondary_pct = pd.crosstab(
        player_stats["cluster"],
        player_stats["secondary_role"],
        normalize="index"
    ) * 100


    #finding cluster labels
    ct = pd.crosstab(player_stats["cluster"],player_stats["primary_role"])
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
    
    k_range = range(2, 11)

    inertias = []
    silhouette_scores = []

    for k in k_range:
        kmeans = KMeans(n_clusters=k,random_state=42,n_init=10)
        
        labels = kmeans.fit_predict(X_scaled)
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X_scaled, labels))

    best_k = k_range[silhouette_scores.index(max(silhouette_scores))]

    print("Silhouette scores:", silhouette_scores)
    print("Best K:", best_k)
    print("Best Silhouette:", max(silhouette_scores))


    cluster_descriptions = {
        0: "Rifler-Dominant Profile",
        1: "IGL/Rifler-Dominant Profile",
        2: "High-Performance Hybrid Profile",
        3: "AWPer-Dominant Profile",
        4: "AWPer/IGL Hybrid Profile"
    }
        
    # ================
    # PRINT VALUES
    # ================

    print("\nCluster Performance Averages:")
    print(player_stats.groupby("cluster")[features].mean().round(3))

    print("Primary Role Distribution:")
    print(primary_pct.round(2))
    print()

    print("Secondary Role Distribution:")
    print(secondary_pct.round(2))
    print()

    print("Cluster Role Distribution:")
    print(ct_pct.round(3))
    print()
  
    print("\nCluster sizes:", player_stats["cluster"].value_counts().sort_index().to_dict())
    print("Silhouette:", round(silhouette_score(X_scaled, player_stats["cluster"]), 3))
    print("Inertia:", round(pipeline.named_steps["kmeans"].inertia_, 2))

    print("\nCluster Descriptions:")
    for cluster, description in cluster_descriptions.items():
        print(f"Cluster {cluster}: {description}")
    print()
    print("\nFeature Correlation Matrix:")
    print(player_stats[features].corr().round(3))



    # ================
    # VISUALS
    # ================

    # plot_dendrogram(X_scaled, player_stats)

    # plot_elbow(k_range, inertias)

    # plot_tsne(X_scaled, player_stats)

    # plot_pca_variance(X_scaled)

    # plot_pca_clusters(X_scaled, player_stats)

    # plot_cluster_scatter(player_stats)

    # plot_svd(X_scaled, player_stats) 

if __name__ == "__main__":
    main()