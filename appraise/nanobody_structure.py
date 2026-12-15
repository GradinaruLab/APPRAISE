"""Quantify an ordered competition in an isolated, headless PyMOL process."""

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .nanobody import panel
from .receptor_geometry import hullrad_dimensions


def _competition(left, right):
    spec = panel()
    return {"sequences": [spec["candidates"][left], spec["candidates"][right], spec["receptor"]["sequence"]],
            "anchor": spec["receptor"]["anchor"]}


def identify_chains(cmd, path, left, right, declared, *, competition=None):
    competition = _competition(left, right) if competition is None else competition
    groups = [seq.split(":") for seq in competition["sequences"]]
    expected = [seq for group in groups for seq in group]
    cmd.load(str(path), "inspection")
    if cmd.count_states("inspection") != 1:
        raise ValueError("Expected one model per saved structure.")
    observed = {}
    for chain in cmd.get_chains("inspection"):
        if not chain.isalnum():
            raise ValueError(f"Unsupported chain identifier {chain!r}.")
        selection = f"inspection and chain {chain} and polymer.protein"
        observed[chain] = "".join(cmd.get_fastastr(selection).splitlines()[1:])
        coords = cmd.get_coords(selection)
        if coords is None or not np.isfinite(coords).all():
            raise ValueError(f"Missing or nonfinite coordinates for chain {chain}.")
        atoms = cmd.get_model(selection + " and name CA").atom
        if len(atoms) != len(observed[chain]):
            raise ValueError(f"Residue coordinates are incomplete in chain {chain}.")
        confidence = np.array([atom.b for atom in atoms])
        if not np.isfinite(confidence).all() or (confidence < 0).any() or (confidence > 100).any():
            raise ValueError(f"Invalid native pLDDT on the 0–100 scale for chain {chain}.")
    if len(observed) != len(expected):
        raise ValueError(f"Expected {len(expected)} protein chains in {path.name}, found {list(observed)}.")
    if set(declared) == set(observed) and [observed.get(k) for k in declared] == expected:
        chains = list(declared)
    else:
        if len(set(expected)) < len(expected):
            raise ValueError("Identical protein copies require matching ordered chain IDs from the producer.")
        by_sequence = {sequence: chain for chain, sequence in observed.items()}
        if set(by_sequence) != set(expected):
            raise ValueError("Written chain sequences differ from the declared competition inputs.")
        chains = [by_sequence[seq] for seq in expected]
    anchor = competition["anchor"]
    if isinstance(anchor, int) and len(groups[-1]) == 1:
        residues = cmd.get_model(f"inspection and chain {chains[-1]} and polymer.protein and name CA").atom
        if residues[anchor - 1].resi != str(anchor):
            raise ValueError(f"The modeled receptor must number residue {anchor} according to its supplied sequence.")
    return chains


def measure(path, destination, left, right, declared, *, competition=None):
    from pymol import cmd
    from .pymol_quantify_peptide_binding import quantify_results_folder

    competition = _competition(left, right) if competition is None else competition
    chains = identify_chains(cmd, path, left, right, declared, competition=competition)
    groups = [seq.split(":") for seq in competition["sequences"]]
    chain_plddt = {}
    receptor_coords = []
    projection = {}
    offset = 0
    for role, parts in enumerate(groups):
        residue_number = 0
        for chain in chains[offset:offset + len(parts)]:
            atoms = cmd.get_model(f"inspection and polymer.protein and chain {chain} and name CA").atom
            chain_plddt[chain] = float(np.mean([atom.b for atom in atoms]))
            if role == len(groups) - 1:
                receptor_coords.extend(atom.coord for atom in atoms)
            for atom in atoms:
                residue_number += 1
                projection[(chain, atom.resi)] = (chr(65 + role), str(residue_number), "")
        offset += len(parts)
    radius = None
    dimensions = {}
    if competition.get("dimension_source") == "hullrad":
        receptor = {}
        for chain in chains[-len(groups[-1]):]:
            for atom in cmd.get_model(f"inspection and polymer.protein and chain {chain}").atom:
                key = (chain, atom.resi, atom.resn)
                receptor.setdefault(key, {})[atom.name] = atom.coord
        dimensions = hullrad_dimensions((key[2], atoms) for key, atoms in receptor.items())
    elif competition.get("scoring_mode") == "soluble" and not competition.get("dimension_source"):
        xyz = np.asarray(receptor_coords, dtype=float)
        xyz -= xyz.mean(axis=0)
        radius = float(np.sqrt(5 * max(0., np.linalg.eigvalsh(xyz.T @ xyz / len(xyz))[0])))
        if radius < 1e-4:
            raise ValueError("A three-dimensional receptor is required to estimate its minor radius. Use contacts scoring for this construct.")
    # Give the folder-based quantifier exactly one input, even if a checkpoint holds other files.
    with tempfile.TemporaryDirectory() as model_dir:
        measurement_chains = chains
        if any(len(group) > 1 for group in groups):
            # Keep physical chains for folding and confidence. Represent each binding partner
            # as one atom selection for the existing geometric measurements.
            cmd.remove("inspection and not polymer.protein")
            cmd.alter("inspection", "(chain, resi, segi) = projection[(chain, resi)]", space={"projection": projection})
            cmd.sort("inspection")
            cmd.save(str(Path(model_dir) / (path.stem + ".pdb")), "inspection")
            measurement_chains = list("ABC"[:len(groups)])
        else:
            shutil.copyfile(path, Path(model_dir) / path.name)
        cmd.delete("all")
        quantify_results_folder(
            model_dir, output_path=str(destination.parent), time_stamp=False,
            receptor_chain=measurement_chains[-1], chain_order=measurement_chains, anchor_site=competition["anchor"], glycine_linkers=False,
        )
    produced = destination.parent / "database_APPRAISE_measurements.csv"
    with produced.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [r["peptide_seq"] for r in rows] != ["".join(group) for group in groups[:-1]]:
        raise ValueError("PyMOL did not produce the expected full-length binder perspectives.")
    for row in rows:
        row["model_name"] = path.stem
        row["model_chain_plddt"] = json.dumps(chain_plddt)
        if radius is not None:
            row["model_rminor_angstrom"] = radius
        if dimensions:
            row.update({f"hullrad_{key}": value for key, value in dimensions.items()})
            row["receptor_mean_plddt"] = float(np.average(
                [chain_plddt[c] for c in chains[-len(groups[-1]):]], weights=[len(s) for s in groups[-1]]
            ))
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return chains


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--competition", type=Path)
    parser.add_argument("structure", type=Path)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("declared_chains")
    args = parser.parse_args()
    declared = args.declared_chains.split(",") if args.declared_chains else []
    competition = json.loads(args.competition.read_text()) if args.competition else None
    if args.inspect:
        from pymol import cmd
        chains = identify_chains(cmd, args.structure, args.left, args.right, declared, competition=competition)
        args.measurements.write_text(json.dumps(chains))
    else:
        measure(args.structure, args.measurements, args.left, args.right, declared, competition=competition)
