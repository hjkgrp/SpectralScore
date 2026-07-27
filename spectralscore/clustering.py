import igraph as ig
import leidenalg
from matplotlib.cm import get_cmap
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, MiniBatchKMeans
from spectralscore.utils import faiss_index, faiss_query, build_edges


def get_clusters(
    X,
    n_clusters=None,
    large=False,
    batch_size=1024,
    index=None,
    threshold=0.0,
    random_state=0,
    show_plot=True,
    figname="spectral_clusters.png",
    gpu_avail=False,
    dtype=np.float32,
):
    """
    Cluster spectral fingerprints and plot reduced-dimension embeddings.
    Args:
        X (array): Array of spectral fingerprints for each processed molecule
        n_clusters (int): Number of clusters in which to group molecules. Default=None
        large (bool): Flag to trigger approximations for handling large datasets. Default=False
        batch_size (int): Number of molecules to process per batch when performing MiniBatchKMeans. Default=1024
        index (Index): FAISS Index object containing vector embeddings and distances. Default=None
        threshold (float): Similarity threshold for including edges in similarity graph. Default=0.0
        random_state (int): Seed for reproducibility. Default=0
        show_plot (bool): Flag to indicate whether to show cluster plot. Default=True
        figname (str): File name to use for saving cluster plot. Default="spectral_clusters.png"
        gpu_avail (bool): Flag indicating whether a GPU is available. Default=False
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
    Returns:
        labels (list): Cluster assignments for each molecule
        centers (array): Coordinates of each cluster center
        centroid_ids (list): Coordinates of point closest to each cluster center
    """

    print("Clustering molecules based on spectral fingerprints...")
    if n_clusters is not None:
        if not large:
            labels, centers, centroid_ids = run_KMeans(
                X=X, n_clusters=n_clusters, random_state=random_state
            )
        else:
            labels, centers, centroid_ids = run_MiniBatchKMeans(
                X=X,
                n_clusters=n_clusters,
                random_state=random_state,
                batch_size=batch_size,
            )
    else:
        labels, centers, centroid_ids = run_Leiden(
            X=X,
            index=index,
            threshold=threshold,
            gpu_avail=gpu_avail,
            dtype=dtype,
            random_state=random_state,
        )

    if show_plot:
        visualize_clusters(
            X=X,
            labels=labels,
            centroid_ids=centroid_ids,
            figname=figname,
            random_state=random_state,
        )

    return labels, centers, centroid_ids


def run_KMeans(X, n_clusters, random_state=0):
    """
    Group molecules into a specified number of clusters with KMeans.
    Args:
        X (array): Array of spectral fingerprints for each processed molecule
        n_clusters (int): Number of clusters in which to group molecules
        random_state (int): Seed for reproducibility. Default=0
    Returns:
        labels (list): Cluster assignments for each molecule
        centers (array): Coordinates of each cluster center
        centroid_ids (list): Coordinates of point closest to each cluster center
    """

    print(f"Running KMeans with {n_clusters} clusters...")
    assert (
        isinstance(n_clusters, int) and n_clusters > 0
    ), "Specified number of clusters must be a positive integer"
    assert len(X) >= n_clusters, "Not enough molecules to form clusters"
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state).fit(X)
    labels = kmeans.labels_
    centers = kmeans.cluster_centers_
    centroid_ids = [
        np.where(labels == k)[0][
            np.argmin(np.linalg.norm(X[labels == k] - centers[k], axis=1))
        ]
        for k in range(n_clusters)
    ]
    return labels, centers, centroid_ids


def run_MiniBatchKMeans(X, n_clusters, random_state=0, batch_size=1024):
    """
    Group molecules into a specified number of clusters in batches with MiniBatchKMeans.
    Args:
        X (array): Array of spectral fingerprints for each processed molecule
        n_clusters (int): Number of clusters in which to group molecules
        random_state (int): Seed for reproducibility. Default=0
        batch_size (int): Number of molecules to process per batch. Default=1024
    Returns:
        labels (list): Cluster assignments for each molecule
        centers (array): Coordinates of each cluster center
        centroid_ids (list): Coordinates of point closest to each cluster center
    """

    print(f"Running MiniBatchKMeans with {n_clusters} clusters...")
    assert (
        isinstance(n_clusters, int) and n_clusters > 0
    ), "Specified number of clusters must be a positive integer"
    assert len(X) >= n_clusters, "Not enough molecules to form clusters"
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters, random_state=random_state, batch_size=batch_size
    ).fit(X)
    labels = kmeans.labels_
    centers = kmeans.cluster_centers_
    centroid_ids = [int(np.argmin(np.linalg.norm(X - c, axis=1))) for c in centers]
    return labels, centers, centroid_ids


def run_Leiden(
    X, index=None, threshold=0.0, gpu_avail=False, dtype=np.float32, random_state=0
):
    """
    Group molecules into an unspecified number of clusters with the Leiden algorithm.
    Args:
        X (array): Array of spectral fingerprints for each processed molecule
        index (Index): FAISS Index object containing vector embeddings and distances. Default=None
        threshold (float): Similarity threshold for including edges in similarity graph. Default=0.0
        gpu_avail (bool): Flag indicating whether a GPU is available. Default=False
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
        random_state (int): Seed for reproducibility. Default=0
    Returns:
        cluster_labels (list): Cluster assignments for each molecule
        centers (array): Coordinates of each cluster center
        centroid_ids (list): Coordinates of point closest to each cluster center
    """

    N, D = X.shape
    # build FAISS index if not provided
    if index is None:
        index = faiss_index(X=X, N=N, D=D, dtype=dtype, gpu_avail=gpu_avail)

    # query k nearest neighbors
    k = int(5 * np.log(N)) + 1
    print(f"Querying k={k-1} nearest neighbors...")
    Sims, Ids = faiss_query(X=X, k=k, index=index, dtype=dtype)

    # build sparse similarity graph
    if threshold < 0.0 or threshold > 1.0:
        raise ValueError("Similarity threshold must be between 0 and 1")
    print(f"Building sparse similarity graph (similarity threshold={threshold})")
    sources, sinks, weights = build_edges(Sims, Ids, threshold, dtype)
    graph = ig.Graph(n=N)
    # Pass a generator to avoid materializing a 3rd Python list of ~200M tuples (~14 GB).
    graph.add_edges(zip(sources.tolist(), sinks.tolist()))
    graph.es["weight"] = weights
    print(f"Similarity graph has {graph.vcount()} nodes and {graph.ecount()} edges")

    # run Leiden community detection
    print("Clustering with Leiden algorithm...")
    partition = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,  # default solver
        weights=graph.es["weight"],  # add edge weights
        resolution_parameter=1.0,  # default value
        seed=random_state,
    )

    # get cluster labels and centroids
    cluster_labels = np.zeros(N, dtype=int)
    for cid, cluster in enumerate(partition):
        cluster_labels[list(cluster)] = cid
    n_clusters = len(set(cluster_labels))
    print(f"Leiden found {n_clusters} clusters")

    centers = np.zeros((n_clusters, D), dtype=np.float32)
    for c in range(n_clusters):
        mask = cluster_labels == c
        centers[c] = X[mask].mean(axis=0)
    centroid_ids = []
    for c in range(n_clusters):
        mask = cluster_labels == c
        dists = np.sum((X[mask] - centers[c]) ** 2, axis=1)
        centroid_ids.append(np.where(mask)[0][dists.argmin()])

    return cluster_labels, centers, centroid_ids


def visualize_clusters(
    X,
    labels,
    centroid_ids,
    figname="spectral_clusters.png",
    random_state=0,
):
    """
    Reduce dimension of clusters with PCA and visualize in 2D.
    Args:
        X (array): Array of spectral fingerprints for each processed molecule
        labels (list): Cluster assignments for each molecule
        centroid_ids (list): Coordinates of point closest to each cluster center
        figname (str): File name to use for saving cluster plot. Default="spectral_clusters.png"
        random_state (int): Seed for reproducibility. Default=None
    """

    # global dimensionality reduction on global centroids only
    print("Reducing dimensionality with PCA...")
    n_clusters = len(centroid_ids)
    pca_global = PCA(n_components=2, random_state=random_state)
    centroids = X[centroid_ids]
    if n_clusters < 2:
        print("Not enough clusters to visualize.")
        return
    centroids_2d = pca_global.fit_transform(centroids)

    # plot global centroids
    cmap = get_cmap("tab20", n_clusters)
    colors = [cmap(i % 20) for i in range(n_clusters)]
    plt.figure(figsize=(8, 6))
    for i in range(n_clusters):
        plt.scatter(
            centroids_2d[i, 0],
            centroids_2d[i, 1],
            color=colors[i],
            s=100,
            alpha=0.8,
            marker="*",
            edgecolors="#000000",
            linewidth=1,
            label=f"Cluster {i}",
        )
    plt.xlabel("PC1", fontsize=12)
    plt.ylabel("PC2", fontsize=12)
    plt.title(f"Global Centroids", fontsize=14)
    plt.legend(title="Centroid", fontsize=8, loc="best", markerscale=0.7)
    plt.tight_layout()
    plt.savefig(figname, dpi=300)
    plt.show()

    # local dimensionality reduction on each cluster
    for cid in range(n_clusters):
        cluster_points = X[labels == cid]
        if len(cluster_points) < 2:
            print(
                f"Not enough points in cluster {cid} (n={len(cluster_points)}) to visualize."
            )
            continue
        pca_local = PCA(n_components=2, random_state=random_state)
        X_2d_local = pca_local.fit_transform(cluster_points)
        centroid_local = pca_local.transform([X[centroid_ids[cid]]])[0]

        # estimate density with Gaussian kernel
        _, ax = plt.subplots(figsize=(4, 3))
        sns.kdeplot(
            x=X_2d_local[:, 0],
            y=X_2d_local[:, 1],
            color=colors[cid],
            fill=True,
            ax=ax,
            alpha=0.3,
            warn_singular=False,
        )
        ax.scatter(
            X_2d_local[:, 0],
            X_2d_local[:, 1],
            color=colors[cid],
            s=10,
            alpha=0.6,
            edgecolors="#000000",
            linewidth=0.3,
        )
        # mark centroid with star
        ax.scatter(
            centroid_local[0],
            centroid_local[1],
            color=colors[cid],
            s=50,
            marker="*",
            edgecolors="#000000",
            linewidth=0.5,
            zorder=5,
        )
        ax.set_title(f"Local PCA: Cluster {cid} (n={len(cluster_points)})", fontsize=10)
        ax.set_xlabel("PC1", fontsize=10)
        ax.set_ylabel("PC2", fontsize=10)
        plt.tight_layout()
        plt.show()

    return
