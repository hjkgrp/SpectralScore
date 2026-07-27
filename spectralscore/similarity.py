from joblib import Parallel, delayed
import matplotlib.pyplot as plt
from numba import njit, prange
import numpy as np
import os
import pandas as pd
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import GroupShuffleSplit
from spectralscore.clustering import get_clusters
from spectralscore.spectrum import get_spectrum
from spectralscore.utils import (
    estimate_memory,
    has_gpu,
    faiss_index,
    faiss_max,
    faiss_mean,
)
from tqdm import tqdm


def generate_spectra_from_path(
    mol_path,
    mol_column=None,
    label_column=None,
    filetype=None,
    readstring=False,
    scope="3D",
    reaction=False,
    max_N=1000,
    cutoff=10.0,
    n_eigs=16,
    ignore_Hs=False,
    normalize=True,
    dtype=np.float32,
    n_jobs=-1,
):
    """
    Iterate over all molecules in a file or directory and compute spectral fingerprints.
    Args:
        mol_path (str): Path to molecular structure files, either file or directory
        mol_column (str): For .csv or .xls files, column containing molecular structures. Default=None
        label_column (str): Column holding labels for each molecule. Default=None
        filetype (str): Molecular structure file format. Default=None
        readstring (bool): Whether to interpret filepath as string. Default=False
        scope (str): Scope of molecular structure, either "2D" or "3D". Default="3D"
        reaction (bool): Whether to treat input as a reaction. Default=False
        max_N (int): Number of atoms beyond which to leverage sparsity. Default=1000
        cutoff (float): Distance beyond which to ignore atomic interactions for sparse matrices. Default=10.0
        n_eigs (int): Number of eigenvalues to return per-channel. Default=16
        ignore_Hs (bool): Whether to ignore hydrogen atoms. Default=False
        normalize (bool): If True, normalize each channel's adjacency matrix by its Frobenius norm. Default=True.
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
        n_jobs (int): Number of parallel jobs to use for processing molecular structures. Default=-1
    Returns:
        mol_ids (list): List of IDs corresponding to processed molecules
        spectra (array): Array of spectral fingerprints for each processed molecule
    """

    if reaction:
        print("Reaction mode active. All inputs must be iterables of equal length.")
        assert (
            len(mol_path) == len(mol_column) == len(filetype)
        ), "Must provide an equal number of mol_path, mol_column, and filetype arguments"
    else:
        mol_path, mol_column, filetype = (
            [mol_path],
            [mol_column],
            [filetype],
        )
    mol_files, labels = [], []
    for mp, mc, ft in zip(mol_path, mol_column, filetype):
        mol_file, label = get_mol_structures(
            mol_path=mp, mol_column=mc, label_column=label_column, filetype=ft
        )
        mol_files.append(mol_file)
        labels.append(label)

    def process_file(filename, mol_path, filetype):
        """
        Helper to process multiple molecular structure files in parallel.
        Args:
            filename (str): Name of file to process
        Returns:
            get_spectrum (func): Result of get_spectrum() function call
        """

        if not readstring:
            filepath = os.path.join(mol_path, filename)
        else:
            filepath = filename
        return get_spectrum(
            filepath=filepath,
            filetype=filetype,
            readstring=readstring,
            scope=scope,
            max_N=max_N,
            cutoff=cutoff,
            n_eigs=n_eigs,
            ignore_Hs=ignore_Hs,
            normalize=normalize,
            dtype=dtype,
        )

    spectra = []

    for mf, mp, ft in zip(mol_files, mol_path, filetype):
        spectra_i = np.array(
            Parallel(n_jobs=n_jobs)(
                delayed(process_file)(filename, mp, ft)
                for filename in tqdm(mf, desc="Generating spectral fingerprints")
            )
        )
        spectra.append(spectra_i)

    max_filename_length = 25
    use_numeric_labels = None in labels or any(
        len(str(label)) > max_filename_length for l in labels for label in l
    )
    if use_numeric_labels:
        mol_ids = [[f"mol {i}" for i in range(len(mf))] for mf in mol_files]
    else:
        mol_ids = labels

    spectra = np.stack(spectra, axis=1)
    spectra = spectra.reshape(spectra.shape[0], -1).astype(dtype)

    return mol_ids, spectra


def get_mol_structures(mol_path, mol_column=None, label_column=None, filetype=None):
    """
    Helper to parse file or directory and return list of molecular structures.
    Args:
        mol_path (str): Path to molecular structure files, either file or directory
        mol_column (str): For .csv or .xls files, column containing molecular structures. Default=None
        label_column (str): Column holding labels for each molecule. Default=None
        filetype (str): Molecular structure file format. Default=None
    Returns:
        mol_files (list): List of molecular structures
        labels (list): List of labels for each molecule
    """

    labels = None
    if os.path.isdir(mol_path):
        mol_files = sorted([f for f in os.listdir(mol_path) if not f.startswith(".")])
        mol_files.sort()
        labels = mol_files
    elif os.path.isfile(mol_path):
        assert (mol_column is not None) and (
            filetype is not None
        ), "Must specify mol_column and filetype when providing a file"
        if mol_path.endswith(".csv"):
            df = pd.read_csv(mol_path)
            if mol_column in df.columns:
                mol_files = df[mol_column].astype(str).tolist()
            else:
                raise ValueError(
                    f"CSV file must contain a '{mol_column}' column of molecular structures"
                )
            if label_column is not None:
                if label_column not in df.columns:
                    raise ValueError(
                        f"CSV file must contain a '{label_column}' column of labels"
                    )
                labels = df[label_column].astype(str).tolist()
        elif mol_path.endswith(".pkl"):
            df = pd.read_pickle(mol_path)
            if mol_column in df.columns:
                mol_files = df[mol_column].astype(str).tolist()
            else:
                raise ValueError(
                    f"Pickle file must contain a '{mol_column}' column of molecular structures"
                )
            if label_column is not None:
                if label_column not in df.columns:
                    raise ValueError(
                        f"Pickle file must contain a '{label_column}' column of labels"
                    )
                labels = df[label_column].astype(str).tolist()
        elif mol_path.endswith(".xls") or mol_path.endswith(".xlsx"):
            df = pd.read_excel(mol_path)
            if mol_column in df.columns:
                mol_files = df[mol_column].astype(str).tolist()
            else:
                raise ValueError(
                    f"Excel file must contain a '{mol_column}' column of molecular structures"
                )
            if label_column is not None:
                if label_column not in df.columns:
                    raise ValueError(
                        f"Excel file must contain a '{label_column}' column of labels"
                    )
                labels = df[label_column].astype(str).tolist()
        else:
            raise ValueError(
                "Input file must be a directory or a .csv, .pkl, .xls, or .xlsx file"
            )
    else:
        raise ValueError(f"No such file or directory: {mol_path}")
    return mol_files, labels


def build_dense_matrix(spectra, batch_size=1024, dtype=np.float32, gpu_avail=False):
    """
    Computes full similarity matrix for a list of spectra.
    Args:
        spectra (array): Array of spectral fingerprints for each processed molecule
        batch_size (int): Number of molecules to process at once for batched matrix construction. Default=1024
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
        gpu_avail (bool): Flag indicating whether a GPU is available. Default=False
    Returns:
        similarity_matrix (matrix): Full similarity matrix for all provided spectra
    """

    N = len(spectra)
    similarity_matrix = np.zeros((N, N), dtype=dtype)

    if gpu_avail:
        similarity_matrix = build_with_gpu(
            similarity_matrix=similarity_matrix,
            spectra=spectra,
            N=N,
            batch_size=batch_size,
            dtype=dtype,
        )
    else:
        similarity_matrix = build_with_cpu(
            similarity_matrix=similarity_matrix,
            spectra=spectra,
            N=N,
            batch_size=batch_size,
            dtype=dtype,
        )
    return similarity_matrix


def build_with_cpu(similarity_matrix, spectra, N, batch_size=256, dtype=np.float32):
    """
    Build dense similarity matrix with CPU backend.
    Args:
        similarity_matrix (matrix): Memory-mapped arrays for building similarity matrix
        spectra (array): Array of spectral fingerprints for each processed molecule
        N (int): Number of spectra to compare
        batch_size (int): Number of molecules to process at once for batched matrix construction. Default=256
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
    Returns:
        similarity_matrix (matrix): Full similarity matrix for all provided spectra
    """

    print("Using CPU backend")

    @njit(parallel=True, fastmath=True)
    def pairwise_block(block_i, block_j):
        m, n, d = block_i.shape[0], block_j.shape[0], block_i.shape[1]
        out = np.empty((m, n), dtype=dtype)
        for ii in prange(m):
            for jj in range(n):
                dist = 0.0
                for kk in range(d):
                    diff = block_i[ii, kk] - block_j[jj, kk]
                    dist += diff * diff
                out[ii, jj] = 1.0 / (1.0 + np.sqrt(dist))
        return out

    for i in tqdm(range(0, N, batch_size), desc="Building similarity matrix"):
        i_end = min(i + batch_size, N)
        block_i = spectra[i:i_end]
        for j in range(i, N, batch_size):
            j_end = min(j + batch_size, N)
            block_j = spectra[j:j_end]
            sims = pairwise_block(block_i, block_j)
            similarity_matrix[i:i_end, j:j_end] = sims.astype(dtype)
            similarity_matrix[j:j_end, i:i_end] = sims.T.astype(dtype)

    return similarity_matrix


def build_with_gpu(similarity_matrix, spectra, N, batch_size=256, dtype=np.float32):
    """
    Build dense similarity matrix with GPU backend.
    Args:
        similarity_matrix (matrix): Memory-mapped arrays for building similarity matrix
        spectra (array): Array of spectral fingerprints for each processed molecule
        N (int): Number of spectra to compare
        batch_size (int): Number of molecules to process at once for batched matrix construction. Default=256
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
    Returns:
        similarity_matrix (matrix): Full similarity matrix for all provided spectra
    """

    import cupy as cp
    print("Using GPU backend")
    spectra = cp.asarray(spectra)

    for i in tqdm(range(0, N, batch_size), desc="GPU: Building similarity matrix"):
        i_end = min(i + batch_size, N)
        block_i = spectra[i:i_end]
        for j in range(i, N, batch_size):
            j_end = min(j + batch_size, N)
            block_j = spectra[j:j_end]
            diff = block_i[:, None, :] - block_j[None, :, :]
            distances = cp.linalg.norm(diff, axis=2).astype(dtype)
            sims = 1 / (1 + distances)
            similarity_matrix[i:i_end, j:j_end] = sims.get()
            similarity_matrix[j:j_end, i:i_end] = sims.T.get()
    return similarity_matrix


def plot_similarity_heatmap(
    spectra,
    mol_ids,
    large=False,
    sample_size=1000,
    random_state=0,
    batch_size=256,
    dtype=np.float32,
    show_plot=True,
    title="Similarity Matrix",
    figname="similarity_matrix.png",
):
    """
    Create a heatmap of pairwise molecular similarities.
    Args:
        spectra (array): Array of spectral fingerprints for each processed molecule
        mol_ids (list): List of IDs corresponding to processed molecules
        large (bool): Flag to trigger approximations for handling large datasets. Default=False
        sample_size (int): Number of molecules to randomly sample when plotting heatmap for large==True. Default=1000
        random_state (int): Seed for reproducibility. Default=0
        batch_size (int): Number of molecules to process at once for batched matrix construction. Default=256
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
        show_plot (bool): Whether to save the similarity heatmap plot. Default=True
        title (str): Title to use for plotting heatmap. Default="Similarity Matrix"
        figname (str): File name to use for saving heatmap. Default="similarity_matrix.png"
    Returns:
        similarity_matrix (matrix): Elements of similarity matrix used for plotting
        sample_idx (list): List of indices of molecules used for plotting similarity matrix
    """

    N = len(spectra)
    if not large:
        sample_size = N
        sample_idx = np.arange(N)
        sampled_ids = np.array([mol_ids[idx] for idx in sample_idx])
    else:
        # randomly sample indices
        sample_size = min(sample_size, N)
        np.random.seed(random_state)
        sample_idx = np.random.choice(N, size=sample_size, replace=False)
        sample_idx.sort()
        spectra = spectra[sample_idx].astype(dtype)
        sampled_ids = np.array([mol_ids[idx] for idx in sample_idx])
        title = f"{title} (n={sample_size})"
    similarity_matrix = np.zeros((sample_size, sample_size), dtype=dtype)
    for i in tqdm(range(0, sample_size, batch_size), desc="Building similarity matrix"):
        i_end = min(i + batch_size, sample_size)
        block = spectra[i:i_end]
        dist_block = euclidean_distances(block, spectra)
        sim_block = 1 / (1 + dist_block)
        similarity_matrix[i:i_end, :] = sim_block

    if show_plot:
        MAX_PLOT_SIZE = 1000
        plot_large = sample_size > MAX_PLOT_SIZE
        if plot_large:
            # downsample for plotting
            plot_size = min(MAX_PLOT_SIZE, sample_size)
            np.random.seed(random_state)
            plot_idx = np.random.choice(sample_size, size=plot_size, replace=False)
            plot_idx.sort()
            plot_matrix = similarity_matrix[np.ix_(plot_idx, plot_idx)]
            plot_ids = sampled_ids[plot_idx].tolist()
            plot_title = f"{title} (n={plot_size})"
        else:
            # smaller plot
            plot_matrix = similarity_matrix
            plot_ids = sampled_ids
            plot_idx = sample_idx
            plot_title = title

        plt.figure(figsize=(8, 6))
        plt.imshow(plot_matrix, cmap="plasma", interpolation="nearest", vmin=0, vmax=1)
        plt.colorbar(label="similarity")
        plt.title(plot_title, fontsize=14)
        step = max(1, len(plot_ids) // 20)
        ticks = np.arange(0, len(plot_ids), step)
        plt.xticks(
            ticks=ticks,
            labels=[plot_ids[k] for k in ticks],
            rotation=90,
            fontsize=8,
        )
        plt.yticks(
            ticks=ticks,
            labels=[plot_ids[k] for k in ticks],
            fontsize=8,
        )
        plt.tight_layout()
        plt.savefig(figname, dpi=300)
        plt.show()

    return similarity_matrix, sample_idx


def get_stats(mol_ids, similarity_matrix, dtype=np.float32):
    """
    Calculate key similarity statistics across full molecular dataset.
    Args:
        mol_ids (list): List of IDs corresponding to processed molecules
        similarity_matrix (matrix): Full similarity matrix for all provided spectra
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
    Returns:
        max_pair (tuple): Value and indices of molecules in dataset with highest similarity
        mean_pair (tuple): Value and indices of molecules in dataset with most average similarity
    """

    # mask diagonal self-similar entries
    mask = np.triu(np.ones_like(similarity_matrix, dtype=bool), k=1)
    off_diags = similarity_matrix[mask]
    coords = np.argwhere(mask)

    max_val = dtype(off_diags.max())
    max_idx = tuple(coords[off_diags.argmax()])
    mean_val = dtype(off_diags.mean())
    mean_idx = tuple(coords[np.abs(off_diags - off_diags.mean()).argmin()])
    max_pair = (max_val, mol_ids[max_idx[0]], mol_ids[max_idx[1]])
    mean_pair = (mean_val, mol_ids[mean_idx[0]], mol_ids[mean_idx[1]])
    return max_pair, mean_pair


def get_stats_large(
    X,
    sample_size=1000,
    gpu_avail=False,
    random_state=0,
    dtype=np.float32,
):
    """
    Calculate key similarity statistics across sampled subset of full molecular dataset.
    Args:
        X (array): Array of spectral fingerprints for each processed molecule
        sample_size (int): Number of molecules to randomly sample when identifying mean_pair. Default=1000
        gpu_avail (bool): Flag indicating whether a GPU is available. Default=False
        random_state (int): Seed for reproducibility. Default=0
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
    Returns:
        max_pair (tuple): Value and indices of molecules in dataset with highest similarity
        mean_pair (tuple): Value and indices of molecules in sampled dataset with most average similarity
    """

    N, D = X.shape
    index = faiss_index(
        X=X,
        N=N,
        D=D,
        dtype=dtype,
        gpu_avail=gpu_avail,
    )
    max_pair = faiss_max(X=X, index=index, dtype=dtype)
    mean_pair = faiss_mean(
        X=X,
        N=N,
        index=index,
        sample_size=sample_size,
        dtype=dtype,
        random_state=random_state,
    )
    return max_pair, mean_pair, index


def similarity_simple(
    filepaths,
    filetypes=None,
    readstring=False,
    scope="3D",
    reaction=False,
    max_N=1000,
    cutoff=10.0,
    n_eigs=16,
    ignore_Hs=False,
    normalize=True,
    dtype=np.float32,
    verbose=True,
):
    """
    Simple wrapper function for calculating pairwise similarity between two molecules.
    Args:
        filepaths (tuple): Tuple of molecular structures for mol1 and mol2, either paths or strings
        filetypes (tuple): Tuple of filetypes for mol1 and mol2, respectively
        readstring: (bool): Whether to interpret filepath as string. Default=False
        scope (str): Scope of molecular structure, either "2D" or "3D". Default="3D"
        reaction (bool): Whether to treat input as a reaction. Default=False
        max_N (int): Number of atoms beyond which to leverage sparsity. Default=1000
        cutoff (float): Distance beyond which to ignore atomic interactions for sparse matrices. Default=10.0
        n_eigs (int): Number of eigenvalues to return per-channel. Default=16
        ignore_Hs (bool): Whether to ignore hydrogen atoms. Default=False
        normalize (bool): If True, normalize each channel's adjacency matrix by its Frobenius norm. Default=True.
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
    Returns:
        spectra_pair (tuple): Tuple of spectral fingerprints for mol1 and mol2
        similarity (float): Similarity score between two molecules
    """

    # validate and unpack inputs
    assert len(filepaths) == 2, "Must provide exactly two filepaths and two filetypes"
    if filetypes is None:
        filetypes = (None, None)
    elif len(filetypes) != 2:
        raise ValueError("Must provide exactly two filepaths and two filetypes")
    mol1, mol2 = filepaths
    type1, type2 = filetypes

    if reaction:
        print("Reaction mode active. All inputs must be iterables of equal length.")
        if type1 == type2 == None:
            type1 = [type1] * len(mol1)
            type2 = [type2] * len(mol2)
        assert (
            len(mol1) == len(mol2) == len(type1) == len(type2)
        ), "Must provide an equal number of components in filepaths and filetypes"
    else:
        mol1, mol2, type1, type2 = [mol1], [mol2], [type1], [type2]

    # get spectra
    s1_channels, s2_channels = [], []
    s1_full, s2_full = [], []
    for mol1_i, mol2_i, type1_i, type2_i in zip(mol1, mol2, type1, type2):
        s1_i = get_spectrum(
            mol1_i,
            filetype=type1_i,
            readstring=readstring,
            scope=scope,
            max_N=max_N,
            cutoff=cutoff,
            n_eigs=n_eigs,
            ignore_Hs=ignore_Hs,
            normalize=normalize,
            dtype=dtype,
        )
        s1_channels.append(s1_i)
        s1_i = np.concatenate(s1_i).astype(dtype)
        s1_full.append(s1_i)

        s2_i = get_spectrum(
            mol2_i,
            filetype=type2_i,
            readstring=readstring,
            scope=scope,
            max_N=max_N,
            cutoff=cutoff,
            n_eigs=n_eigs,
            ignore_Hs=ignore_Hs,
            normalize=normalize,
            dtype=dtype,
        )
        s2_channels.append(s2_i)
        s2_i = np.concatenate(s2_i).astype(dtype)
        s2_full.append(s2_i)

    # calculate overall similarity
    s1_full = np.concatenate(s1_full).astype(dtype)
    s2_full = np.concatenate(s2_full).astype(dtype)
    dist = np.linalg.norm(s1_full - s2_full)
    similarity = 1.0 / (1.0 + dist)
    spectra_pair = (s1_full, s2_full)

    if verbose:
        print(f"Overall similarity: {similarity:.4f}")
        # calculate per-channel similarities
        channels = ["electrostatic", "dispersion", "bonding", "steric"]
        # channels = ["electrostatic", "bonding", "steric"]
        for channel_idx in range(len(channels)):
            # s1_chan = s1_channels[channel_idx].astype(dtype)
            # s2_chan = s2_channels[channel_idx].astype(dtype)
            s1_chan = np.concatenate(
                [s1_channels[mol_idx][channel_idx] for mol_idx in range(len(s1_channels))]
            ).astype(dtype)
            s2_chan = np.concatenate(
                [s2_channels[mol_idx][channel_idx] for mol_idx in range(len(s2_channels))]
            ).astype(dtype)
            dist_chan = np.linalg.norm(s1_chan - s2_chan)
            sim_chan = 1.0 / (1.0 + dist_chan)
            print(f"{channels[channel_idx]} channel similarity: {sim_chan:.4f}")

    return spectra_pair, similarity


def similarity_score(
    mol_path,
    mol_column=None,
    label_column=None,
    filetype=None,
    readstring=False,
    scope="3D",
    reaction=False,
    max_N=1000,
    cutoff=10.0,
    n_eigs=16,
    ignore_Hs=False,
    normalize=True,
    batch_size=256,
    show_plot=True,
    title="Similarity Matrix",
    figname="similarity_matrix.png",
    large=None,
    sample_size=1000,
    random_state=0,
    dtype=np.float32,
    n_jobs=-1,
):
    """
    Wrapper function to process a directory/file of molecular structures, calculate spectral fingerprints, and plot similarity heatmap.
    Args:
        mol_path (str): Path to molecular structure files, either file or directory
        mol_column (str): For .csv or .xls files, column containing molecular structures. Default=None
        label_column (str): Column holding labels for each molecule. Default=None
        filetype (str): Molecular structure file format. Default=None
        readstring (bool): Whether to interpret filepath as string. Default=False
        scope (str): Scope of molecular structure, either "2D" or "3D". Default="3D"
        reaction (bool): Whether or not dataset is a reaction dataset. Default=False
        max_N (int): Number of atoms beyond which to leverage sparsity. Default=1000
        cutoff (float): Distance beyond which to ignore atomic interactions for sparse matrices. Default=10.0
        n_eigs (int): Number of eigenvalues to return per-channel. Default=16
        ignore_Hs (bool): Whether to ignore hydrogen atoms. Default=False
        normalize (bool): If True, normalize each channel's adjacency matrix by its Frobenius norm. Default=True.
        batch_size (int): Number of molecules to process at once for batched matrix construction. Default=256
        show_plot (bool): Whether to save the similarity heatmap plot. Default=True
        title (str): Title to use for plotting heatmap. Default="Similarity Matrix"
        figname (str): File name to use for saving heatmap. Default="similarity_matrix.png"
        large (bool): Flag to trigger approximations for handling large datasets. Default=None (auto-detect)
        sample_size (int): Number of molecules to randomly sample when plotting heatmap for large==True. Default=1000
        random_state (int): Seed for reproducibility. Default=0
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
        n_jobs (int): Number of parallel jobs to use for processing molecular structures. Default=-1
    Returns:
        mol_ids (list): List of IDs corresponding to processed molecules
        spectra (array): Array of spectral fingerprints for each processed molecule
        similarity_matrix (matrix): Elements of similarity matrix used for plotting
        sample_idx (list): List of indices of molecules used for plotting similarity matrix
    """

    mol_ids, spectra = generate_spectra_from_path(
        mol_path=mol_path,
        mol_column=mol_column,
        label_column=label_column,
        filetype=filetype,
        readstring=readstring,
        scope=scope,
        reaction=reaction,
        max_N=max_N,
        cutoff=cutoff,
        n_eigs=n_eigs,
        ignore_Hs=ignore_Hs,
        normalize=normalize,
        dtype=dtype,
        n_jobs=n_jobs,
    )
    n_molecules = len(spectra)
    if not isinstance(large, bool):
        large = estimate_memory(n_molecules=n_molecules, dtype=dtype)
    if reaction:
        mol_ids = [f"rxn {i}" for i in range(len(spectra))]
    else:
        mol_ids = mol_ids[0]
    similarity_matrix, sample_idx = plot_similarity_heatmap(
        spectra=spectra,
        mol_ids=mol_ids,
        large=large,
        sample_size=sample_size,
        random_state=random_state,
        batch_size=batch_size,
        dtype=dtype,
        show_plot=show_plot,
        title=title,
        figname=figname,
    )

    return mol_ids, spectra, similarity_matrix, sample_idx


def similarity_stats(
    mol_ids,
    spectra,
    n_clusters=None,
    random_state=0,
    dtype=np.float32,
    batch_size=1024,
    threshold=0.0,
    show_plot=True,
    figname="spectral_clusters.png",
    large=None,
    sample_size=1000,
):
    """
    Wrapper function to process dataset of molecules, calculate key similarity statistics, and cluster.
    Args:
        mol_ids (list): List of IDs corresponding to processed molecules
        spectra (array): Array of spectral fingerprints for each processed molecule
        n_clusters (int): Number of clusters in which to group molecules. Default=None
        random_state (int): Seed for reproducibility. Default=0
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
        batch_size (int): Number of molecules to process at once for batched matrix construction. Default=1024
        threshold (float): Similarity threshold for including edges in similarity graph. Default=0.0
        show_plot (bool): Whether to save the cluster plot. Default=True
        figname (str): File name to use for saving cluster plot. Default="spectral_clusters.png"
        large (bool): Flag to trigger approximations for handling large datasets. Default=None (auto-detect)
        sample_size (int): Number of molecules to randomly sample when identifying mean_pair. Default=1000
    Returns:
        summary (dict): Summary key dataset statistics
        labels (list): Cluster assignments for each molecule
        centers (array): Coordinates of each cluster center
        centroid_ids (list): Coordinates of point closest to each cluster center
    """

    n_molecules = len(mol_ids)
    if not isinstance(large, bool):
        large = estimate_memory(n_molecules=n_molecules, dtype=dtype)
    gpu_avail = has_gpu()
    index = None
    if not large:
        similarity_matrix = build_dense_matrix(
            spectra=spectra,
            batch_size=batch_size,
            dtype=dtype,
            gpu_avail=gpu_avail,
        )
        max_pair, mean_pair = get_stats(mol_ids, similarity_matrix=similarity_matrix)
    else:
        max_pair, mean_pair, index = get_stats_large(
            X=spectra,
            sample_size=sample_size,
            gpu_avail=gpu_avail,
            random_state=random_state,
        )
    labels, centers, centroids = get_clusters(
        X=spectra,
        n_clusters=n_clusters,
        large=large,
        batch_size=batch_size,
        index=index,
        threshold=threshold,
        show_plot=show_plot,
        random_state=random_state,
        figname=figname,
        gpu_avail=gpu_avail,
        dtype=dtype,
    )

    summary = {
        "number of molecules": n_molecules,
        "most similar": max_pair,
        "average similarity": mean_pair,
    }
    print("Summary statistics:")
    for k, v in summary.items():
        print(f"{k}: {v}")

    return summary, labels, centers, centroids


def similarity_splits(
    mol_ids, cluster_labels, split_sizes=(0.8, 0.1, 0.1), random_state=0
):
    """
    Create data splits for downstream machine learning workflows based on spectral similarity.
    Molecules identified as similar based on spectral clusters are confined to the same data split.
    Args:
        mol_ids (list): List of IDs corresponding to processed molecules
        cluster_labels (list): Cluster assignments for each molecule
        split_sizes (tuple): Target percentage of data in training, validation, and test splits. Default=(0.8, 0.1, 0.1)
        random_state (int): Seed for reproducibility. Default=0
    Returns:
        splits (dict): Dictionary containing data splits as keys and tuples of molecule IDs and indices as values
    """

    assert sum(split_sizes) == 1.0, "Split sizes must sum to 1.0"
    assert len(split_sizes) == 3, "Split sizes must be a length 3 tuple"
    assert len(mol_ids) == len(
        cluster_labels
    ), "mol_ids and cluster_labels must be the same length"
    mol_ids = np.array(mol_ids)
    cluster_labels = np.array(cluster_labels)
    N = len(mol_ids)

    # split train-val and test
    gss = GroupShuffleSplit(
        n_splits=1,
        test_size=split_sizes[2],
        random_state=random_state,
    )
    train_val_idx, test_idx = next(gss.split(mol_ids, groups=cluster_labels))

    # split train and val
    relative_val_size = split_sizes[1] / (split_sizes[0] + split_sizes[1])
    gss_val = GroupShuffleSplit(
        n_splits=1,
        test_size=relative_val_size,
        random_state=random_state,
    )
    train_idx_rel, val_idx_rel = next(
        gss_val.split(train_val_idx, groups=cluster_labels[train_val_idx])
    )

    # convert relative to global indices
    train_idx = train_val_idx[train_idx_rel]
    val_idx = train_val_idx[val_idx_rel]

    # build final splits
    splits = {
        "train": {"mol_ids": mol_ids[train_idx],
                  "indices": train_idx,
                  "clusters": cluster_labels[train_idx]},
        "val": {"mol_ids": mol_ids[val_idx],
                "indices": val_idx,
                "clusters": cluster_labels[val_idx]},
        "test": {"mol_ids": mol_ids[test_idx],
                 "indices": test_idx,
                 "clusters": cluster_labels[test_idx]},
    }

    # ensure splits are disjoint
    all_indices = np.concatenate([train_idx, val_idx, test_idx])
    assert len(np.unique(all_indices)) == N, "Splits are not disjoint"
    for split_i, splits_j in [("train", "val"), ("train", "test"), ("val", "test")]:
        indices_i = set(splits[split_i]["indices"])
        indices_j = set(splits[splits_j]["indices"])
        assert indices_i.isdisjoint(
            indices_j
        ), f"Splits {split_i} and {splits_j} are not disjoint"

        clusters_i = set(splits[split_i]["clusters"])
        clusters_j = set(splits[splits_j]["clusters"])
        assert clusters_i.isdisjoint(
            clusters_j
        ), f"Splits {split_i} and {splits_j} share clusters"
    
    print("Data split as:")
    for k, v in splits.items():
        print(f"{k}: {len(v['indices'])/N:.2f}")

    return splits
