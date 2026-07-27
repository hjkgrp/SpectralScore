from collections import deque
from spectralscore.globalvars import eps
import numpy as np
from scipy.linalg import eigvalsh
from scipy.sparse import coo_matrix, csr_matrix, diags, issparse
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
from spectralscore.Mol import Mol


def get_distance_mat(
    mol,
    atoms,
    scope,
    N,
    covr_arr,
    max_N=1000,
    cutoff=10.0,
    dtype=np.float32,
):
    """
    Populate distance matrix for molecule. Leverages sparsity for efficient handling of large structures when N>max_N
    Args:
        atoms (list): List of Atom objects
        scope (str): Scope of molecular structure, either "2D" or "3D"
        N (int): Number of atoms
        covr_arr (array): Covalent radius for each atom
        max_N (int): Number of atoms beyond which to leverage sparsity. Default=1000
        cutoff (float): Distance beyond which to ignore atomic interactions for sparse matrices. Default=10.0
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
    Returns:
        distance_mat (matrix): Pairwise distance matrix
    """

    scope = scope.upper()
    sparse = N > max_N
    if scope == "3D":
        atomic_coords = np.asarray([atom.coords for atom in atoms], dtype=dtype)
        distance_mat = squareform(pdist(atomic_coords))
        if sparse:
            tree = cKDTree(atomic_coords)
            pairs = tree.query_ball_tree(tree, r=cutoff)
            rows, cols, data = [], [], []
            for i, neighs in enumerate(pairs):
                for j in neighs:
                    if i == j:
                        continue
                    d = np.linalg.norm(atomic_coords[i] - atomic_coords[j])
                    if d <= cutoff:
                        rows.append(i)
                        cols.append(j)
                        data.append(d)
            if len(data) == 0:
                distance_mat = csr_matrix((N, N), dtype=dtype)
            else:
                distance_mat = coo_matrix(
                    (data, (rows, cols)), shape=(N, N), dtype=dtype
                ).tocsr()
        return distance_mat

    elif scope == "2D":
        # 1. compute shortest-path distances up to max_hops
        # 2. for all atoms along shortest path, set bond_dist=sum of covalent radii
        # 3. if multiple shortest paths exist, use path with smaller sum of covalent radii
        max_hops = 5
        # build adjacency list
        neighbors = [[] for _ in range(N)]
        for b in mol.bonds or []:
            i, j = b[0], b[1]
            neighbors[i].append(j)
            neighbors[j].append(i)

        if not sparse:
            max_distance = 1e6
            bond_dist = np.full((N, N), max_distance, dtype=dtype)
            np.fill_diagonal(bond_dist, 0.0)
            # BFS from each source to compute shortest-path covr sums
            for src in range(N):
                dist = np.full(N, np.inf)
                cost = np.full(N, np.inf)
                dist[src] = 0
                cost[src] = covr_arr[src]
                q = deque([src])
                while q:
                    u = q.popleft()
                    if dist[u] >= max_hops:
                        continue
                    for v in neighbors[u]:
                        nd = dist[u] + 1
                        ncost = cost[u] + covr_arr[v]
                        if dist[v] == np.inf:
                            dist[v] = nd
                            cost[v] = ncost
                            q.append(v)
                        elif nd == dist[v] and ncost < cost[v]:
                            # found equal-length path with smaller covr sum
                            cost[v] = ncost
                            q.append(v)
                mask = (dist <= max_hops) & (dist > 0)
                bond_dist[src, mask] = cost[mask]
            # if A->B and B->A differ (due to cost updates), take the minimum
            bond_dist = np.minimum(bond_dist, bond_dist.T)
            return bond_dist
        else:
            edge_min = {}
            for src in range(N):
                dist = np.full(N, np.inf)
                cost = np.full(N, np.inf)
                dist[src] = 0
                cost[src] = covr_arr[src]
                q = deque([src])
                while q:
                    u = q.popleft()
                    if dist[u] >= max_hops:
                        continue
                    for v in neighbors[u]:
                        nd = dist[u] + 1
                        ncost = cost[u] + covr_arr[v]
                        if dist[v] == np.inf:
                            dist[v] = nd
                            cost[v] = ncost
                            q.append(v)
                        elif nd == dist[v] and ncost < cost[v]:
                            cost[v] = ncost
                            q.append(v)
                mask = (dist <= max_hops) & (dist > 0) & (cost <= cutoff)
                js = np.nonzero(mask)[0]
                for j in js:
                    a, b = (src, j) if src <= j else (j, src)
                    v = float(cost[j])
                    prev = edge_min.get((a, b))
                    if prev is None or v < prev:
                        edge_min[(a, b)] = v
            # build sparse arrays (now edge_min has unique unordered pairs with min cost)
            rows, cols, data = [], [], []
            for (a, b), v in edge_min.items():
                rows.append(a)
                cols.append(b)
                data.append(v)
                if a != b:
                    rows.append(b)
                    cols.append(a)
                    data.append(v)
            if len(data) == 0:
                distance_mat = csr_matrix((N, N), dtype=dtype)
            else:
                distance_mat = coo_matrix(
                    (data, (rows, cols)), shape=(N, N), dtype=dtype
                ).tocsr()
            return distance_mat
    else:
        raise ValueError("scope must be '2D' or '3D'")


def sparse_elementwise_pairs(mat, idx_i, idx_j, default=1e6):
    """
    Helper function to retrieve elementwise pairs from sparse matrices.
    Args:
        mat (matrix): Pairwise distance matrix
        idx_i (int or array): Index of first query atom
        idx_j (int or array): Index of second query atom
        default (float): Distance assigned to atoms considered unbonded. Default=1e6
    Returns:
        out (float): Value of matrix stored at (idx_i, idx_j)
    """

    idx_i = np.asarray(idx_i, dtype=np.int64)
    idx_j = np.asarray(idx_j, dtype=np.int64)
    if idx_i.shape != idx_j.shape:
        raise ValueError(
            "idx_i and idx_j must have the same shape for elementwise extraction"
        )
    if not issparse(mat):
        # return normal ndarray
        arr = np.asarray(mat)
        return arr[idx_i, idx_j]

    # sparse case (csr = compressed sparse row)
    csr = mat.tocsr()
    out = np.full(idx_i.shape, default, dtype=csr.dtype)

    if idx_i.size == 0:
        return out
    # process per-unique-row
    unique_rows, inv = np.unique(idx_i, return_inverse=True)
    # inv maps each position in idx_i to corresponding unique_rows entry
    for u_idx, row in enumerate(unique_rows):
        mask_positions = np.nonzero(inv == u_idx)[
            0
        ]  # indices into idx_i/idx_j for this row
        cols_needed = idx_j[mask_positions]
        start, stop = csr.indptr[row], csr.indptr[row + 1]
        row_cols = csr.indices[start:stop]
        row_data = csr.data[start:stop]
        if row_cols.size == 0:
            continue
        # row_cols are sorted in CSR; binary-search each requested column
        pos = np.searchsorted(row_cols, cols_needed)
        for local_k, out_pos in enumerate(mask_positions):
            p = pos[local_k]
            c = cols_needed[local_k]
            if p < row_cols.size and row_cols[p] == c:
                out[out_pos] = row_data[p]
    return out


def get_eigenvalues(A, n_eigs=16, normalize=True, dtype=np.float32):
    """
    Helper function to build Laplacian and calculate eigenvalues. Target eigenvalues are 2nd smallest (Fiedler) and n_eigs-1 largest.
    Args:
        A (matrix): Adjacency matrix
        n_eigs (int): Number of eigenvalues to return. Default=16
        normalize (bool): If True, divide A by its Frobenius norm before computing eigenvalues,
            equalizing the dynamic range across channels. Default=True.
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
    Returns:
        spectrum (array): length n_eigs array of eigenvalues
    """

    if normalize:
        frob = np.linalg.norm(A)  # Frobenius norm
        if frob > eps:
            A = A / frob

    D = np.sum(A, axis=1)
    N = A.shape[0]
    L = np.diag(D) - A if N <= 1000 else diags(D) - csr_matrix(A)

    # A_* in get_spectrum is built dense, so L has ~N^2 nonzeros regardless of how
    # it's stored. ARPACK eigsh on a dense-in-sparse-format matrix is slower than
    # dense LAPACK eigvalsh at the molecule sizes seen in practice, so go straight
    # to eigvalsh. (For N > 1000 we still build L sparsely to save the np.diag(D)
    # allocation, then densify just before eigvalsh.)
    eigs = np.sort(eigvalsh(L if N <= 1000 else L.toarray()))
    if n_eigs == 1:
        spectrum = np.array([eigs[-1]], dtype=dtype)
        return spectrum.astype(dtype)
    lam2 = eigs[1] if N >= 2 else 0.0
    largest = eigs[2:][::-1] if N > 2 else []
    spectrum = np.concatenate([[lam2], largest])

    # pad with zeros if not enough eigenvalues
    spectrum = spectrum[:n_eigs]
    if len(spectrum) < n_eigs:
        spectrum = np.pad(
            spectrum,
            (0, n_eigs - len(spectrum)),
            mode="constant",
            constant_values=0.0,
        )

    return spectrum


def get_spectrum(
    filepath,
    filetype=None,
    readstring=False,
    scope="3D",
    max_N=1000,
    cutoff=10.0,
    n_eigs=16,
    ignore_Hs=False,
    normalize=True,
    dtype=np.float32,
):
    """
    Generate molecular fingerprints based on spectral graph theory.
    Separate spectra of length n_eigs are returned for each of the four channels: electrostatics, dispersion, covalent bonding, and sterics.
    Spectra includes n_eigs-1 largest eigenvalues and 2nd smallest (AKA Fiedler) eigenvalue.
    Args:
        filepath (str): Molecular structure file
        filetype (str): Molecular structure file format. Default=None
        readstring (bool): Whether to interpret filepath as string. Default=False
        scope (str): Scope of molecular structure, either "2D" or "3D". Default="3D"
        max_N (int): Number of atoms beyond which to leverage sparsity. Default=1000
        cutoff (float): Distance beyond which to ignore atomic interactions for sparse matrices. Default=10.0
        n_eigs (int): Number of eigenvalues to return per-channel. Default=16
        ignore_Hs (bool): Whether to ignore hydrogen atoms. Default=False
        normalize (bool): If True, normalize each channel's adjacency matrix by its Frobenius norm. Default=True.
            before computing eigenvalues, equalizing dynamic range across channels. Default=False.
        dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
    Returns:
        spec_e (array): Array of eigenvalues from electrostatics channel of graph Laplacian
        spec_d (array): Array of eigenvalues from dispersion channel of graph Laplacian
        spec_c (array): Array of eigenvalues from covalent bonding channel of graph Laplacian
        spec_s (array): Array of eigenvalues from sterics channel of graph Laplacian
    """

    # read molecule
    # print(filetype)
    mol = Mol.from_file(filepath, filetype=filetype, readstring=readstring, ignore_Hs=ignore_Hs)
    atoms = mol.atoms
    N = len(atoms)
    if N == 0:
        raise ValueError("Empty molecule")
    elif N == 1:
        # No pairwise interactions exist, so use atomic properties directly
        atom = atoms[0]
        def _single_atom_spectrum(value):
            spec = np.zeros(n_eigs, dtype=dtype)
            spec[0] = dtype(value)
            return spec
        if normalize:
            spec_e = _single_atom_spectrum(atom.nuclear_charge)
            spec_d = _single_atom_spectrum(atom.polarizability)
            spec_c = _single_atom_spectrum(atom.electronegativity)
            spec_s = _single_atom_spectrum(atom.vdw_radius)
        else:
            spec_e = _single_atom_spectrum(atom.nuclear_charge_scaled)
            spec_d = _single_atom_spectrum(atom.polarizability_scaled)
            spec_c = _single_atom_spectrum(atom.electronegativity_scaled)
            spec_s = _single_atom_spectrum(atom.vdw_radius_scaled)
        return spec_e, spec_d, spec_c, spec_s

    # get atomic properties from Atom attributes
    # When normalize=True, use raw physical properties — Frobenius normalization makes
    # channel-to-channel scaling irrelevant, and raw properties restore H's contribution
    # (H has nuclear_charge_scaled=0, valence_scaled=0 due to min-max over periodic table).
    # When normalize=False, use pre-scaled properties.
    if normalize:
        Z_arr = np.array([atom.nuclear_charge for atom in atoms], dtype=dtype)
        pol_arr = np.array([atom.polarizability for atom in atoms], dtype=dtype)
        valence_arr = np.array([atom.valence for atom in atoms], dtype=dtype)
        elec_arr = np.array([atom.electronegativity for atom in atoms], dtype=dtype)
        ip_arr = np.array([atom.ionization_potential for atom in atoms], dtype=dtype)
    else:
        Z_arr = np.array([atom.nuclear_charge_scaled for atom in atoms], dtype=dtype)
        pol_arr = np.array([atom.polarizability_scaled for atom in atoms], dtype=dtype)
        valence_arr = np.array([atom.valence_scaled for atom in atoms], dtype=dtype)
        elec_arr = np.array([atom.electronegativity_scaled for atom in atoms], dtype=dtype)
        ip_arr = np.array([atom.ionization_potential_scaled for atom in atoms], dtype=dtype)
    # covalent_radius and vdw_radius always use raw physical units (Å) — required for
    # distance-matrix construction and steric overlap formula respectively
    covr_arr = np.array([atom.covalent_radius for atom in atoms], dtype=dtype)
    vdw_arr = np.array([atom.vdw_radius for atom in atoms], dtype=dtype)

    # initialize adjacency matrices
    A_elec = np.zeros((N, N), dtype=dtype)
    A_disp = np.zeros((N, N), dtype=dtype)
    A_cov = np.zeros((N, N), dtype=dtype)
    A_ster = np.zeros((N, N), dtype=dtype)

    # construct pairwise distance matrix
    distance_mat = get_distance_mat(
        mol, atoms, scope, N, covr_arr, max_N=max_N, cutoff=cutoff, dtype=dtype
    )

    # vectorized upper triangle iteration for speed
    idx_i, idx_j = np.triu_indices(N, k=1)
    dist_ij = sparse_elementwise_pairs(distance_mat, idx_i, idx_j, default=1e6)
    covr_sum = np.maximum(covr_arr[idx_i] + covr_arr[idx_j], eps)

    # dimensionless distance, scaled by sum of covalent radii
    dist_scaled = dist_ij / covr_sum
    # electrostatics
    A_elec_vals = (Z_arr[idx_i] * Z_arr[idx_j]) / (dist_scaled + eps)
    # dispersion
    A_disp_vals = (
        (ip_arr[idx_i] * ip_arr[idx_j])
        / (np.maximum(ip_arr[idx_i] + ip_arr[idx_j], eps))
        * (pol_arr[idx_i] * pol_arr[idx_j])
        / (np.maximum(dist_scaled, eps) ** 6)
    )
    # covalent bonding
    A_cov_vals = (valence_arr[idx_i] * valence_arr[idx_j]) * np.exp(
        -dist_scaled * abs(elec_arr[idx_i] - elec_arr[idx_j])
    )
    # steric overlap
    vdwr_sum = vdw_arr[idx_i] + vdw_arr[idx_j]
    A_ster_vals = np.maximum(0, (vdwr_sum - dist_ij) / (vdwr_sum + eps))

    # store results
    A_elec[idx_i, idx_j] = A_elec[idx_j, idx_i] = A_elec_vals
    A_disp[idx_i, idx_j] = A_disp[idx_j, idx_i] = A_disp_vals
    A_cov[idx_i, idx_j] = A_cov[idx_j, idx_i] = A_cov_vals
    A_ster[idx_i, idx_j] = A_ster[idx_j, idx_i] = A_ster_vals

    spec_e = get_eigenvalues(A_elec, n_eigs=n_eigs, normalize=normalize, dtype=dtype)
    spec_d = get_eigenvalues(A_disp, n_eigs=n_eigs, normalize=normalize, dtype=dtype)
    spec_c = get_eigenvalues(A_cov, n_eigs=n_eigs, normalize=normalize, dtype=dtype)
    spec_s = get_eigenvalues(A_ster, n_eigs=n_eigs, normalize=normalize, dtype=dtype)

    return spec_e, spec_d, spec_c, spec_s
    # return spec_e, spec_c, spec_s
