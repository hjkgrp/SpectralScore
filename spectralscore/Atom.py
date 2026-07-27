from spectralscore.globalvars import (
    nuclear_charge,
    polarizability,
    valence,
    electronegativity,
    ionization_potential,
    covalent_radius,
    vdw_radius,
    nuclear_charge_scaled,
    polarizability_scaled,
    valence_scaled,
    electronegativity_scaled,
    ionization_potential_scaled,
    vdw_radius_scaled,
    supported_elements,
)


class Atom:
    """
    Atom class, holding atomic properties, coordinates, and connectivity.
    """

    def __init__(self, symbol, coords=None, bonds=None):
        if symbol not in supported_elements:
            print(f"Warning: Unsupported element {symbol}, setting properties to zero")
        self.symbol = symbol
        # atomic properties
        self.nuclear_charge = nuclear_charge.get(symbol, 0)
        self.polarizability = polarizability.get(symbol, 0)
        self.valence = valence.get(symbol, 0)
        self.electronegativity = electronegativity.get(symbol, 0)
        self.ionization_potential = ionization_potential.get(symbol, 0)
        self.covalent_radius = covalent_radius.get(symbol, 0)
        self.vdw_radius = vdw_radius.get(symbol, 0)
        # scaled properties
        self.nuclear_charge_scaled = nuclear_charge_scaled.get(symbol, 0)
        self.polarizability_scaled = polarizability_scaled.get(symbol, 0)
        self.valence_scaled = valence_scaled.get(symbol, 0)
        self.electronegativity_scaled = electronegativity_scaled.get(symbol, 0)
        self.ionization_potential_scaled = ionization_potential_scaled.get(symbol, 0)
        self.vdw_radius_scaled = vdw_radius_scaled.get(symbol, 0)
        # coordinates and connectivity
        self.coords = coords
        self.bonds = bonds

    def coords(self):
        """
        Return a list of atomic coordinates.
        """
        return getattr(self, "coords", None)

    def bonds(self):
        """
        Return a list of bonds to/from atom.
        """
        return getattr(self, "bonds", None)
