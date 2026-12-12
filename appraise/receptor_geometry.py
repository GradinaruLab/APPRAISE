"""Protein dimensions using the reduced-atom model in HullRad v8.1."""

import io
import math

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import pdist


# Equivalent side-chain sphere radii in angstroms, from P. J. Fleming's public-domain
# HullRadV8.1.py (https://github.com/fleming12/hullrad.github.io).
_RADII = {
    "ALA": 1.852, "ARG": 3.123, "ASN": 2.422, "ASP": 2.356, "CYS": 2.224,
    "GLN": 2.722, "GLU": 2.676, "GLY": 0.000, "HIS": 2.798, "ILE": 2.957,
    "LEU": 2.957, "LYS": 3.005, "MET": 2.903, "PHE": 3.121, "PRO": 2.453,
    "SER": 1.936, "THR": 2.385, "TRP": 3.422, "TYR": 3.155, "VAL": 2.682,
}
DIMENSIONS = ("dmax_angstrom", "axial_ratio", "rminor_angstrom")


def hullrad_dimensions(residues):
    """Measure a protein from (three-letter residue name, atom-coordinate mapping) pairs."""
    points = []
    for name, atoms in residues:
        try:
            points.extend(atoms[atom] for atom in ("N", "CA", "C", "O"))
            if name != "GLY":
                ca = np.asarray(atoms["CA"], dtype=float)
                direction = np.asarray(atoms["CB"], dtype=float) - ca
                length = np.linalg.norm(direction)
                if length == 0:
                    raise ValueError("The receptor contains overlapping Cα and Cβ atoms.")
                points.append(ca + direction * (_RADII[name] / length))
        except KeyError as exc:
            raise ValueError(f"HullRad requires standard receptor residues with complete backbone and Cβ atoms. "
                             f"Check {name} ({exc.args[0]}).") from None
    xyz = np.asarray(points, dtype=float)
    if len(xyz) < 4 or not np.isfinite(xyz).all():
        raise ValueError("HullRad needs complete, finite coordinates for the receptor.")
    try:
        hull = ConvexHull(xyz)
    except QhullError:
        raise ValueError("HullRad requires a three-dimensional receptor structure.") from None
    diameter = float(pdist(xyz[hull.vertices]).max())
    # HullRad corrects the diagonal of the convex hull by 3 Å on each end.
    major = diameter / 2 - 3
    if major <= 0 or hull.volume <= 0:
        raise ValueError("The receptor is too small for HullRad. Choose Scoring v1.0 or supply dimensions.")
    minor = math.sqrt(3 * hull.volume / (4 * math.pi * major))
    ratio = max(1.0, major / minor)
    # APPRAISE uses the uncorrected diameter for the final depth normalization.
    return dict(dmax_angstrom=diameter, axial_ratio=ratio, rminor_angstrom=diameter / (2 * ratio))


def monomer_dimensions(content, sequence):
    """Validate the modeled receptor construct and measure the uploaded monomer."""
    from Bio.PDB import MMCIFParser, PDBParser
    from Bio.PDB.PDBExceptions import PDBException
    from Bio.SeqUtils import seq1

    if ":" in sequence:
        raise ValueError("A receptor-only monomer file requires a single receptor chain.")
    text = content.decode("utf-8-sig")
    parser = MMCIFParser(QUIET=True) if "_atom_site." in text else PDBParser(QUIET=True, PERMISSIVE=False)
    try:
        structure = parser.get_structure("receptor", io.StringIO(text))
        models = list(structure)
        if len(models) != 1:
            raise ValueError
        chains = [[r for r in chain if r.id[0] == " "] for chain in models[0]]
        protein, = [chain for chain in chains if chain]
    except (PDBException, ValueError, KeyError, TypeError, IndexError, StopIteration, AssertionError):
        raise ValueError("Upload one complete receptor-only model in PDB or mmCIF format.") from None
    if seq1("".join(r.resname for r in protein)) != sequence:
        raise ValueError("The receptor structure must match the complete input receptor sequence.")
    return hullrad_dimensions((r.resname, {atom.name: atom.coord for atom in r}) for r in protein)
