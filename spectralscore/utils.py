import os
# Must be set before numba initializes its threading layer (first parallel JIT call).
# Numba's default 'omp' backend calls omp_set_nested() which is deprecated in OMP 5.0+
# and corrupts the OMP thread pool, causing FAISS's index.search() to deadlock afterward.
# 'workqueue' is Numba's built-in thread pool with no OMP dependency.
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
import faiss
from numba import njit, prange
import numpy as np
import psutil


def estimate_memory(n_molecules, dtype=np.float32):
    """
    Helper to estimate memory required to construct dense similarity matrix.
    Indicates whether memory required is beyond memory available on machine.
    Args:
        n_molecules (int): Number of molecules
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
    Returns:
        large (bool): Flag to trigger approximations for handling large datasets
    """
    import os

    bytes_per_element = np.dtype(dtype).itemsize
    total_bytes = n_molecules**2 * bytes_per_element
    total_gb = total_bytes / (1024**3)

    # On SLURM, psutil sees the full node memory rather than the job's allocation.
    # SLURM_MEM_PER_NODE is set (in MB) when --mem is specified in the job script.
    slurm_mem_mb = os.environ.get("SLURM_MEM_PER_NODE")
    if slurm_mem_mb:
        available_gb = int(slurm_mem_mb) / 1024
    else:
        available_gb = psutil.virtual_memory().available / (1024**3)

    print(f"Available system memory: {available_gb:.2f} GB")
    print(f"Estimated memory for {n_molecules} molecules: {total_gb:.2f} GB")
    large = False
    # Use 0.45 rather than 0.9: similarity_score and similarity_stats each build a
    # dense matrix and both can be live in memory simultaneously.
    if total_gb > available_gb * 0.45:
        print("OOM likely, sampling data to avoid building dense similarity matrix")
        large = True
    else:
        print("Available memory sufficient, building dense similarity matrix")

    return large


def has_gpu():
    """
    Helper to check whether a GPU is available.
    Returns:
        gpu_avail (bool): Flag indicating whether a GPU is available.
    """

    try:
        import cupy as cp

        gpu_avail = cp.cuda.is_available()
    except ImportError:
        gpu_avail = False
    return gpu_avail


def faiss_index(X, N, D, sample_size=1000, gpu_avail=False, dtype=np.float32):
    """
    Use FAISS algorithms to index a vector dataset.
    Args:
        X (array): Array of spectral fingerprints for each processed molecule
        N (int): Number of rows in X
        D (int): Number of columns in X
        sample_size (int): Number of molecules to randomly sample for large datasets. Default=1000
        gpu_avail (bool): Flag indicating whether a GPU is available. Default=False
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
    Returns:
        index (Index): FAISS Index object containing vector embeddings and distances
    """

    if N < 1e6:
        print("Building exact index...")
        # build L2 index returing squared Euclidean distance
        index = faiss.IndexFlatL2(D)
    else:
        print(
            f"Over 1 million molecules detected (N={N}). Switching to approximate index with HNSW algorithm..."
        )
        # build HNSW index for approximate nearest neighbors search
        # M=32 is a standard value; sample_size controls k-NN query count, not graph topology
        index = faiss.IndexHNSWFlat(D, 32)

    if gpu_avail:
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)

    index.add(X.astype(dtype))

    return index


def faiss_query(X, k, index, dtype=np.float32):
    """
    Query a FAISS index for similar entries.
    Args:
        X (array): Array of spectral fingerprints for each processed molecule
        k (int): Number of nearest neighbors to search in query
        index (Index): FAISS Index object containing vector embeddings and distances
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
    Returns:
        Sims (array): Similarities between query vectors (X) and k nearest neighbors
        Ids (array): Indices of k nearest neighbors corresponding to entries in Sims
    """

    if isinstance(index, faiss.IndexHNSWFlat):
        # HNSW returns -1 sentinels when efSearch < k; temporarily raise it.
        # Save and restore so a high-k call (e.g. faiss_mean with k=1001) doesn't leave
        # efSearch=1001 for the subsequent full-dataset Leiden query (which only needs k~75).
        prev_ef = index.hnsw.efSearch
        index.hnsw.efSearch = max(prev_ef, k)
    else:
        # Small datasets use build_with_cpu (Numba @njit parallel=True) before this call.
        # Numba's OMP backend calls omp_set_nested(), which is deprecated in OMP 5.0+ and
        # corrupts the thread pool, deadlocking FAISS's own OMP search. Flat search is
        # O(N*D) and fast single-threaded so the performance cost is negligible.
        faiss.omp_set_num_threads(1)
    Dsq, Ids = index.search(X.astype(dtype), k)
    if isinstance(index, faiss.IndexHNSWFlat):
        index.hnsw.efSearch = prev_ef
    Dsq, Ids = Dsq[:, 1:], Ids[:, 1:]
    # convert distances to similarity
    Dist = np.sqrt(Dsq)
    Sims = 1.0 / (1.0 + Dist)
    return Sims, Ids


def faiss_max(X, index, dtype=np.float32):
    """
    Use FAISS Index to find entries in dataset with highest non-self similarity.
    Args:
        X (array): Array of spectral fingerprints for each processed molecule
        index (Index): FAISS Index object containing vector embeddings and distances
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
    Returns:
        max_pair (tuple): Value and indices of molecules in dataset with highest similarity
    """

    # Query k=2: self is normally at col 0 with distance 0, but we mask explicitly
    # rather than blind-stripping col 0 since (a) HNSW approximate search may not
    # return self at all and (b) tie-breaking with duplicate molecules can place
    # self at col 1 instead of col 0.
    if isinstance(index, faiss.IndexHNSWFlat):
        prev_ef = index.hnsw.efSearch
        index.hnsw.efSearch = max(prev_ef, 2)
    else:
        faiss.omp_set_num_threads(1)
    Dsq, Ids = index.search(X.astype(dtype), 2)
    if isinstance(index, faiss.IndexHNSWFlat):
        index.hnsw.efSearch = prev_ef

    # For each query row i, pick the first column whose Ids != i (i.e. not self).
    N = Ids.shape[0]
    row_idx = np.arange(N)
    not_self = Ids != row_idx[:, None]
    pick = not_self.argmax(axis=1)  # first True per row; falls through to col 0 if self absent
    nbrs = Ids[row_idx, pick]
    nbr_dsq = Dsq[row_idx, pick]

    sims = 1.0 / (1.0 + np.sqrt(nbr_dsq))
    i = int(np.argmax(sims))
    j = int(nbrs[i])
    max_pair = (float(sims[i]), f"mol {i}", f"mol {j}")

    return max_pair


def faiss_mean(X, N, index, sample_size, dtype=np.float32, random_state=0):
    """
    Use FAISS Index to find entries in dataset with most average similarity.
    Args:
        X (array): Array of spectral fingerprints for each processed molecule
        N (int): Number of rows in X
        index (Index): FAISS Index object containing vector embeddings and distances
        sample_size (int): Number of molecules to randomly sample when identifying mean_pair. Default=1000
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
        random_state (int): Seed for reproducibility. Default=0
    Returns:
        mean_pair (tuple): Value and indices of molecules in sampled dataset with most average similarity
    """

    # mean similarity (approximate)
    # sample a subset of points and average their neighbors
    sample_size = min(sample_size + 1, N)
    np.random.seed(random_state)
    rnd_idx = np.random.choice(N, size=sample_size, replace=False)
    # query for more neighbors to average local neighborhood similarity
    Sims_samp, Ids_samp = faiss_query(
        X=X[rnd_idx], k=sample_size, index=index, dtype=dtype
    )
    mean_approx = float(Sims_samp.mean())
    # find pair closest to the mean from this sample search
    diffs = np.abs(Sims_samp - mean_approx)
    minpos = np.unravel_index(np.argmin(diffs), diffs.shape)
    mean_pair = (
        mean_approx,
        f"mol {int(rnd_idx[minpos[0]])}",
        f"mol {int(Ids_samp[minpos[0], minpos[1]])}",
    )
    return mean_pair


@njit(parallel=True)
def build_edges(Sims, Ids, threshold, dtype=np.float32):
    N, k = Sims.shape
    # first pass: count how many edges
    counts = np.zeros(N, dtype=np.int64)
    for i in prange(N):
        c = 0
        for j in range(k):
            if Ids[i, j] >= 0 and Ids[i, j] != i and Sims[i, j] > threshold:
                c += 1
        counts[i] = c

    # compute offsets
    offsets = np.empty(N, dtype=np.int64)
    total = 0
    for i in range(N):
        offsets[i] = total
        total += counts[i]

    # allocate arrays
    sources = np.empty(total, dtype=np.int64)
    sinks = np.empty(total, dtype=np.int64)
    weights = np.empty(total, dtype=dtype)

    # second pass: fill in edges
    for i in prange(N):
        pos = offsets[i]
        for j in range(k):
            if Ids[i, j] >= 0 and Ids[i, j] != i and Sims[i, j] > threshold:
                sources[pos] = i
                sinks[pos] = Ids[i, j]
                weights[pos] = Sims[i, j]
                pos += 1

    return sources, sinks, weights
