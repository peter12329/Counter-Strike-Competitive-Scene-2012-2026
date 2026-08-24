from data_loading import load_data, encode_categorical, get_features
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA, TruncatedSVD


def plot_dendrogram(X_scaled, player_stats):
    mergings = linkage(X_scaled, method="complete")
    plt.figure(figsize=(10, 14))
    dendrogram(
        mergings,
        labels=player_stats["player_handle"].values,
        orientation="left",
        leaf_font_size=6
    )
    plt.title("Player Cluster Hierarchy")
    plt.xlabel("Distance")
    plt.ylabel("Players")
    plt.savefig("dendrogram.png")
    plt.show()


def plot_elbow(k_range, inertias):
    plt.figure()

    plt.plot(
        k_range,
        inertias,
        marker="o"
    )

    plt.axvline(
        x=4,
        linestyle="--",
        label="k=4 (chosen)"
    )

    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Inertia")
    plt.title("Elbow Method")
    plt.legend()

    plt.savefig("elbow.png")
    plt.show()


def plot_tsne(X_scaled, player_stats):

    tsne = TSNE(
        learning_rate=100,
        perplexity=10,
        random_state=42
    )

    tsne_features = tsne.fit_transform(X_scaled)

    plt.figure()

    plt.scatter(
        tsne_features[:, 0],
        tsne_features[:, 1],
        c=player_stats["cluster"],
        cmap="viridis"
    )

    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.title("t-SNE of Player Clusters")

    plt.savefig("tsne.png")
    plt.show()


def plot_pca_variance(X_scaled):

    pca = PCA()

    pca.fit(X_scaled)

    plt.figure()

    plt.bar(
        range(1, len(pca.explained_variance_ratio_) + 1),
        pca.explained_variance_ratio_
    )

    plt.xlabel("PCA Component")
    plt.ylabel("Variance Explained")
    plt.title("PCA Explained Variance")

    plt.savefig("pca_variance.png")
    plt.show()


def plot_pca_clusters(X_scaled, player_stats):

    pca = PCA(n_components=2)

    pca_features = pca.fit_transform(X_scaled)

    plt.figure()

    scatter = plt.scatter(
        pca_features[:, 0],
        pca_features[:, 1],
        c=player_stats["cluster"],
        cmap="viridis"
    )

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA of Player Clusters")

    plt.legend(
        *scatter.legend_elements(),
        title="Cluster"
    )

    plt.savefig("pca_clusters.png")
    plt.show()

    return pca


def plot_cluster_scatter(player_stats):

    plt.figure()

    scatter = plt.scatter(
        player_stats["career_kd_ratio"],
        player_stats["career_headshot_pct"],
        c=player_stats["cluster"],
        cmap="viridis"
    )

    plt.xlabel("K/D Ratio")
    plt.ylabel("Headshot %")
    plt.title("Player Clusters")

    plt.legend(
        *scatter.legend_elements(),
        title="Cluster"
    )

    plt.savefig("cluster_scatter.png")
    plt.show()


def plot_svd(X_scaled, player_stats):

    svd = TruncatedSVD(
        n_components=2,
        random_state=42
    )

    svd_features = svd.fit_transform(X_scaled)

    plt.figure()

    plt.scatter(
        svd_features[:, 0],
        svd_features[:, 1],
        c=player_stats["cluster"],
        cmap="viridis"
    )

    plt.xlabel("SVD1")
    plt.ylabel("SVD2")
    plt.title("TruncatedSVD of Player Clusters")

    plt.savefig("svd_clusters.png")
    plt.show()
