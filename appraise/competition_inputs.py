"""Read the existing APPRAISE CSV inputs for a custom pairwise competition."""

import csv
import hashlib
import math
import re
from pathlib import Path

from .modeling_backends import discover_structure_files, extract_appraise_job_name
from .receptor_geometry import DIMENSIONS


_RECEPTOR_COLUMNS = {
    "name": ("receptor_name", "Receptor name"),
    "sequence": ("receptor_seq", "Sequence used for modeling"),
    "anchor": ("anchor_site", "Anchor site"),
    "dmax_angstrom": ("dmax_angstrom", "Dmax (Å) (HullRad measurement)"),
    "axial_ratio": ("axial_ratio", "Axial ratio * (HullRad measurement)"),
    "rminor_angstrom": ("rminor_angstrom", "Rminor (Å)"),
}
_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")


def csv_rows(path, columns):
    with Path(path).expanduser().open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(columns) <= set(reader.fieldnames or ()):
            raise ValueError(f"Expected columns {', '.join(columns)} in {Path(path).name}.")
        return [{key: (value or "").strip() for key, value in row.items() if key is not None}
                for row in reader]


def _label(value):
    name = re.sub(r"\s+", "-", value.replace("β", "b").replace("₂", "2"))
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,62}", name)
            or any(separator in name.lower() for separator in
                   ("_and_", "_vs_", "_targeting_peptide_", "_receptor_model", "_relaxed_", "_unrelaxed_"))):
        raise ValueError(f"Use a short APPRAISE-compatible name for {value!r} (letters, numbers, periods, underscores or hyphens).")
    return name


def _sequence(value, name):
    sequence = "".join(value.split()).upper()
    if not sequence or not set(sequence) <= _AMINO_ACIDS:
        raise ValueError(f"Supply an exact protein sequence with standard amino-acid codes for {name!r}.")
    return sequence


def protein_sequence(value, name, *, multichain=True):
    parts = value.split(":")
    if len(parts) > 1 and not multichain:
        raise ValueError("Enable multichain inputs in Advanced to use colon-separated physical chains.")
    return ":".join(_sequence(part, name) for part in parts)


def candidates(path):
    rows = csv_rows(path, ("peptide_name", "peptide_seq"))
    names = [_label(row["peptide_name"]) for row in rows]
    if not names or len({name.casefold() for name in names}) != len(names):
        raise ValueError("Supply one or more distinct candidate names in the candidate CSV.")
    return {name: protein_sequence(row["peptide_seq"], name) for name, row in zip(names, rows)}


def receptor(path, selected_name, known):
    rows = csv_rows(path, ())
    names = _RECEPTOR_COLUMNS["name"]
    if selected_name:
        rows = [row for row in rows if any(row.get(column) == selected_name for column in names)]
    if len(rows) != 1:
        raise ValueError("Supply one receptor row, or select exactly one with --receptor-name.")
    row = rows[0]
    values = {key: next((row[column] for column in columns if row.get(column)), "")
              for key, columns in _RECEPTOR_COLUMNS.items()}
    name = _label(values["name"])
    sequence = protein_sequence(values["sequence"], name)
    geometry = ("anchor", *DIMENSIONS)
    mode = row.get("scoring_mode", "").lower()
    source = row.get("dimension_source", "").lower()
    if mode not in {"", "soluble", "membrane", "contacts", "angle"}:
        raise ValueError("Choose soluble, contacts, angle or membrane receptor scoring.")
    if source and (source not in {"hullrad", "monomer", "manual"} or mode not in {"soluble", "membrane"}):
        raise ValueError("Use hullrad, monomer or manual dimensions with soluble or membrane scoring.")
    if not source and (mode in {"soluble", "contacts"} or
                       (not mode and not any(values[key] for key in geometry) and sequence != known["sequence"])):
        if any(values[key] for key in geometry):
            raise ValueError("Use membrane scoring to supply an anchor and measured receptor dimensions.")
        return dict(name=name, sequence=sequence, anchor="unanchored", scoring_mode=mode or "soluble",
                    dmax_angstrom=None, axial_ratio=None, rminor_angstrom=None)
    if not mode and sequence == known["sequence"] and not any(values[key] for key in geometry):
        return dict(known, name=name)
    if mode == "soluble":
        if values["anchor"]:
            raise ValueError("Choose Scoring v1.2 to use an anchor with pocket depth.")
        anchor = "unanchored"
    else:
        if not values["anchor"]:
            version = "1.1" if mode == "angle" else "1.2"
            raise ValueError(f"Supply the membrane anchor for Scoring v{version} or choose an unanchored score.")
        anchor = _anchor(values["anchor"], sequence)
    if mode == "angle":
        return dict(name=name, sequence=sequence, anchor=anchor, scoring_mode=mode,
                    dmax_angstrom=None, axial_ratio=None, rminor_angstrom=None)
    if source == "hullrad":
        if any(values[key] for key in DIMENSIONS):
            raise ValueError("Leave all three dimensions blank for automatic HullRad measurements.")
        return dict(name=name, sequence=sequence, anchor=anchor, scoring_mode=mode, dimension_source=source,
                    dmax_angstrom=None, axial_ratio=None, rminor_angstrom=None)
    if not all(values[key] for key in DIMENSIONS):
        raise ValueError("Supply dmax_angstrom, axial_ratio and rminor_angstrom for this exact receptor construct.")
    numbers = {}
    for key in DIMENSIONS:
        try:
            number = float(values[key])
        except ValueError:
            number = math.nan
        if not math.isfinite(number) or number <= 0 or (key == "axial_ratio" and number < 1):
            raise ValueError(f"Invalid {key}. Enter a finite positive number, with axial_ratio at least 1.")
        numbers[key] = number
    if source:
        return dict(numbers, name=name, sequence=sequence, anchor=anchor, scoring_mode=mode, dimension_source=source)
    return dict(numbers, name=name, sequence=sequence, anchor=anchor)


def _anchor(value, sequence):
    label = re.sub(r"[\s-]", "", value).lower()
    if label in {"n", "nterm", "nterminus"}:
        return "N-term"
    if label in {"c", "cterm", "cterminus"}:
        return "C-term"
    if value.strip().isdecimal() and 1 <= int(value) <= len(sequence.replace(":", "")):
        return int(value)
    raise ValueError("Choose N-term, C-term, or a residue number in the modeled receptor construct.")


def imported_structures(directory, jobs, predictions):
    """Freeze the ordered files and their byte hashes before measuring any models."""
    directory = Path(directory).expanduser().resolve()
    if not directory.is_dir():
        raise ValueError("Supply an existing directory containing the predicted structures.")
    sources = {job: [] for job in jobs}
    for file in discover_structure_files(str(directory), use_relaxed=False):
        path = Path(file)
        try:
            job = extract_appraise_job_name(path)
        except ValueError:
            continue
        if job not in sources:
            continue
        entry = {"path": str(path.relative_to(directory)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        stems = [path.with_suffix(".confidence.json"), path.with_name(path.stem + "_summary_confidences.json")]
        if "_unrelaxed_rank_" in path.stem:
            stems.append(path.with_name(path.stem.replace("_unrelaxed_rank_", "_scores_rank_") + ".json"))
        sidecar = next((candidate for candidate in stems if candidate.is_file()), None)
        if sidecar is not None:
            entry.update(confidence_path=str(sidecar.relative_to(directory)),
                         confidence_sha256=hashlib.sha256(sidecar.read_bytes()).hexdigest())
        sources[job].append(entry)
    for job, files in sources.items():
        if len(files) != predictions:
            raise ValueError(f"{job}: expected {predictions} saved predictions, found {len(files)}. "
                             "Keep the APPRAISE job name in each filename or parent folder.")
        if len({f["sha256"] for f in files}) != len(files):
            raise ValueError(f"{job}: saved predictions contain duplicate model files.")
    return sources
