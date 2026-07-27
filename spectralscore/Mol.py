from collections import Counter
from molSimplify.Informatics.MOF.PBC_functions import (
#    compute_adj_matrix,
#    compute_distance_matrix,
    fractional2cart,
    mkcell,
    readcif,
#    XYZ_connected,
)
import numpy as np
import os
from rdkit import Chem
from scipy.spatial.distance import pdist, squareform
from spectralscore.Atom import Atom
from spectralscore.globalvars import covalent_radius


class Mol:
    """
    Molecule class, defined in either 2D (graph) or 3D (coordinate) space.
    """

    def __init__(self):
        self.atoms = []
        self.bonds = []
        self.bond_types = []

    @classmethod
    def from_file(cls, filepath, filetype=None, readstring=False, ignore_Hs=False):
        """
        Populate Mol from file.
        Args:
            filepath (str): Molecular structure file
            filetype (str): Molecular structure file format. Default=None
            readstring (bool): Whether to interpret filepath as string. Default=False
            ignore_Hs (bool): Whether to ignore hydrogen atoms. Default=False
        """
        mol = cls()
        mol.readfromfile(
            filepath, filetype=filetype, readstring=readstring, ignore_Hs=ignore_Hs
        )
        return mol

    def readfromfile(self, filepath, filetype=None, readstring=False, ignore_Hs=False):
        """
        Helper function to read molecule from file. Supported file types: .xyz, .mol2, .mol, .sdf, smiles, .cml., .cif
        Args:
            filepath (str): Molecular structure file
            filetype (str): Molecular structure file format. Default=None
            readstring (bool): Whether to interpret filepath as string. Default=False
            ignore_Hs (bool): Whether to ignore hydrogen atoms. Default=False
        """

        if filetype is None:
            if readstring:
                raise ValueError("filetype must be specified when readstring=True")
            _, ext = os.path.splitext(filepath)
            filetype = ext.lower()

        # parse molecular data file
        parsers = {
            ".xyz": self.readxyz,
            ".mol2": self.readmol2,
            ".mol": self.readmolsdf,
            ".sdf": self.readmolsdf,
            ".smi": self.readsmiles,
            "smiles": self.readsmiles,
            ".cml": self.readcml,
            ".cif": self.readcif,
        }
        if filetype not in parsers:
            raise ValueError(f"Unsupported file type: {filetype}")
        parser = parsers[filetype]
        syms, coords, bonds = parser(filepath, readstring=readstring)

        # create Atom objects, dropping hydrogens if necessary
        H_atom_indices = set()
        if ignore_Hs:
            H_atom_indices = set([idx for idx, sym in enumerate(syms) if sym == "H"])
        kept = [i for i in range(len(syms)) if i not in H_atom_indices]
        self.atoms = [Atom(syms[i], coords[i]) for i in kept]
        # remap bond endpoints from original to compacted indices so 2D adjacency
        # built from self.bonds aligns with the new self.atoms positions
        old_to_new = {old: new for new, old in enumerate(kept)}
        self.bonds = [
            (old_to_new[b[0]], old_to_new[b[1]], b[2])
            for b in bonds
            if b[0] not in H_atom_indices and b[1] not in H_atom_indices
        ]

    def readxyz(self, filepath, readstring=False, dtype=np.float32):
        """
        Helper function for reading .xyz files.
        Args:
            filepath (str): Molecular structure file
            readstring (bool): Whether to interpret filepath as string. Default=False
            dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
        Returns:
            syms (list): List of atomic symbols
            coords (np.ndarray): Array of atomic coordinates
            bonds (list): List of bonds as (atom1_idx, atom2_idx, bond_type)
        """

        if readstring:
            molstring = filepath
        else:
            with open(filepath, "r") as f:
                molstring = f.read()
                f.close()
        lines = [line.strip() for line in molstring.splitlines()]
        # parse atom info
        n_atoms, atom_start = int(lines[0]), 2
        atom_lines = lines[atom_start : atom_start + n_atoms]
        syms = [line.split()[0] for line in atom_lines]
        coords = np.asarray([line.split()[1:] for line in atom_lines], dtype=dtype)
        # estimate bonds from sum of covalent radii; only used for scope='2D'
        # vectorized computation of pairwise distances and covalent radius sums
        if n_atoms > 1:
            pair_dists = squareform(pdist(coords))
            covr_arr = np.array([covalent_radius.get(s, 0) for s in syms], dtype=dtype)
            idx_i, idx_j = np.triu_indices(n_atoms, k=1)
            bonded = pair_dists[idx_i, idx_j] <= 1 * (covr_arr[idx_i] + covr_arr[idx_j])
            bonds = [
                (int(i), int(j), "1") for i, j in zip(idx_i[bonded], idx_j[bonded])
            ]
        else:
            bonds = []
        return syms, coords, bonds

    def readmol2(self, filepath, readstring=False, dtype=np.float32):
        """
        Helper function for reading .mol2 files.
        Args:
            filepath (str): Molecular structure file
            readstring (bool): Whether to interpret filepath as string. Default=False
            dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
        Returns:
            syms (list): List of atomic symbols
            coords (np.ndarray): Array of atomic coordinates
            bonds (list): List of bonds as (atom1_idx, atom2_idx, bond_type)
        """

        if readstring:
            molstring = filepath
        else:
            with open(filepath, "r") as f:
                molstring = f.read()
                f.close()
        lines = [line.strip() for line in molstring.splitlines()]
        counts = lines[2].split()
        # parse atom info
        n_atoms, atom_start = int(counts[0]), lines.index("@<TRIPOS>ATOM") + 1
        atom_lines = lines[atom_start : atom_start + n_atoms]
        syms = [line.split()[5].split(".")[0] for line in atom_lines]
        coords = np.array([line.split()[2:5] for line in atom_lines], dtype=dtype)
        # parse bond info
        n_bonds, bond_start = int(counts[1]), lines.index("@<TRIPOS>BOND") + 1
        bond_lines = lines[bond_start : bond_start + n_bonds]
        bonds = [
            (int(line.split()[1]) - 1, int(line.split()[2]) - 1, line.split()[3])
            for line in bond_lines
        ]
        return syms, coords, bonds

    def readmolsdf(self, filepath, readstring=False, dtype=np.float32):
        """
        Helper function for reading .mol and .sdf files.
        For multi-molecule SDF files, only the first molecule is parsed.
        Args:
            filepath (str): Molecular structure file
            readstring (bool): Whether to interpret filepath as string. Default=False
            dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
        Returns:
            syms (list): List of atomic symbols
            coords (np.ndarray): Array of atomic coordinates
            bonds (list): List of bonds as (atom1_idx, atom2_idx, bond_type)
        """

        if readstring:
            molstring = filepath
        else:
            with open(filepath, "r") as f:
                molstring = f.read()
        # multi-molecule SDF: keep only the first record
        if "$$$$" in molstring:
            molstring = molstring.split("$$$$", 1)[0]
        # keep raw lines (no strip) so fixed-width fields parse correctly
        raw_lines = molstring.splitlines()
        # counts line: fixed-width (cols 1-3 = n_atoms, cols 4-6 = n_bonds);
        counts_line = raw_lines[3]
        n_atoms = int(counts_line[0:3])
        n_bonds = int(counts_line[3:6])
        # parse atom info (split is safe here: coord fields are wide enough)
        atom_start = 4
        atom_lines = raw_lines[atom_start : atom_start + n_atoms]
        syms = [line.split()[3] for line in atom_lines]
        coords = np.array([line.split()[0:3] for line in atom_lines], dtype=dtype)
        # parse bond info: fixed-width (cols 1-3 atom1, 4-6 atom2, 7-9 bond_type)
        bond_start = atom_start + n_atoms
        bond_lines = raw_lines[bond_start : bond_start + n_bonds]
        bonds = [
            (int(line[0:3]) - 1, int(line[3:6]) - 1, line[6:9].strip())
            for line in bond_lines
        ]
        return syms, coords, bonds

    def readsmiles(self, filepath, readstring=False):
        """
        Helper function for reading SMILES strings and .smi files.
        Args:
            filepath (str): Molecular structure file
            readstring (bool): Whether to interpret filepath as string. Default=False
        Returns:
            syms (list): List of atomic symbols
            coords (list): List of atomic coordinates (None for SMILES)
            bonds (list): List of bonds as (atom1_idx, atom2_idx, bond_type)
        """

        if readstring:
            molstring = filepath
        else:
            with open(filepath, "r") as f:
                molstring = f.read()
                f.close()
            molstring = molstring.split()[0]
        mol_rdk = Chem.MolFromSmiles(molstring, sanitize=True)
        mol_rdk = Chem.AddHs(mol_rdk)
        # parse atom info
        syms = [atom.GetSymbol() for atom in mol_rdk.GetAtoms()]
        coords = [None] * len(syms)  # no 3D coords from SMILES
        # parse bond info
        bond_map = {
            Chem.rdchem.BondType.SINGLE: "1",
            Chem.rdchem.BondType.DOUBLE: "2",
            Chem.rdchem.BondType.TRIPLE: "3",
            Chem.rdchem.BondType.AROMATIC: "ar",
        }
        bonds = [
            (
                bond.GetBeginAtomIdx(),
                bond.GetEndAtomIdx(),
                bond_map.get(bond.GetBondType(), "0"),
            )
            for bond in mol_rdk.GetBonds()
        ]
        return syms, coords, bonds

    def readcml(self, filepath, readstring=False, dtype=np.float32):
        """
        Helper function for reading .cml files.
        Args:
            filepath (str): Molecular structure file
            readstring (bool): Whether to interpret filepath as string. Default=False
            dtype (type): Floating point precision to use in all numerical operations. Default=np.float32
        Returns:
            syms (list): List of atomic symbols
            coords (np.ndarray): Array of atomic coordinates
            bonds (list): List of bonds as (atom1_idx, atom2_idx, bond_type)
        """

        if readstring:
            molstring = filepath
        else:
            with open(filepath, "r") as f:
                molstring = f.read()
                f.close()
        lines = [line.strip() for line in molstring.splitlines()]
        # parse atom info
        atom_start = lines.index("<atomArray>") + 1
        atom_stop = lines.index("</atomArray>")
        atom_lines = lines[atom_start:atom_stop]
        syms = [
            line.split()[2].split("=")[1].replace('"', "").replace("/>", "")
            for line in atom_lines
        ]
        coords = np.array(
            [
                [
                    dtype(xyz.split("=")[1].replace('"', "").replace("/>", ""))
                    for xyz in line.split()[3:]
                ]
                for line in atom_lines
            ],
            dtype=dtype,
        )
        # parse bond info
        bond_start = lines.index("<bondArray>") + 1
        bond_stop = lines.index("</bondArray>")
        bond_lines = lines[bond_start:bond_stop]
        bonds = [
            (
                int(line.split()[1].split("=")[1].replace('"', "").replace("a", ""))
                - 1,
                int(line.split()[2].replace('"', "").replace("a", "")) - 1,
                line.split()[3].split("=")[1].replace('"', "").replace("/>", ""),
            )
            for line in bond_lines
        ]

        return syms, coords, bonds

    def readcif(self, filepath, readstring=False, dtype=np.float32):
        """
        Helper function for reading .cif files. Leverages molSimplify, so readstring and dtype are unused.
        Args:
            filepath (str): Molecular structure file
        Returns:
            syms (list): List of atomic symbols
            coords (np.ndarray): Array of atomic coordinates
            bonds (list): List of bonds as (None for CIF)
        """

        # parse cif file using molSimplify functions
        cell_params, syms, frac_coords = readcif(name=filepath, readstring=readstring)
        cell = mkcell(cell_params)
        coords = fractional2cart(frac_coords, cell)
        coords = np.asarray(coords, dtype=dtype)

        # bonding information not stored in CIF files
        bonds = []

        return syms, coords, bonds

    def atoms(self):
        """
        Return a list of Atom objects.
        """
        return self.atoms

    def symsdict(self):
        """
        Return a dict of {atomic_symbol: count}.
        """
        return dict(Counter(atom.symbol for atom in self.atoms))
