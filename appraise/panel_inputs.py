"""Read binder panels and preserve the physical chains in each protein role."""

import csv
import io
import re
from string import ascii_uppercase

from .competition_inputs import _label, protein_sequence


def sequences_from_text(text, *, receptor=False, multichain=False):
    """Return named protein sequences from FASTA, CSV, or a single raw receptor."""
    text = text.lstrip("\ufeff").strip()
    if not text:
        raise ValueError("Add a receptor sequence." if receptor else "Add at least one binder.")
    if text.startswith(">"):
        entries = []
        for block in re.split(r"(?m)^>", text)[1:]:
            header, _, lines = block.partition("\n")
            entries.append((header.strip(), lines))
    elif "," in text.partition("\n")[0]:
        reader = csv.DictReader(io.StringIO(text))
        columns = set(reader.fieldnames or ())
        pairs = (
            ("name", "sequence"),
            ("receptor_name", "receptor_seq") if receptor else ("peptide_name", "peptide_seq"),
        )
        names = next((pair for pair in pairs if set(pair) <= columns), None)
        if not names:
            raise ValueError(
                "Use CSV columns name,sequence or the original APPRAISE name and sequence columns."
            )
        entries = [(row[names[0]], row[names[1]]) for row in reader]
    elif receptor:
        entries = [("Receptor", text)]
    else:
        raise ValueError("Use named multi-FASTA (>name then sequence) or a two-column binder CSV.")
    result = {}
    for name, value in entries:
        name = _label((name or "").strip())
        if name.casefold() in {n.casefold() for n in result}:
            raise ValueError(f"Duplicate protein name {name!r}.")
        result[name] = protein_sequence(value or "", name, multichain=multichain)
    if not result or receptor and len(result) != 1:
        raise ValueError(
            "Supply one named receptor construct." if receptor else "Supply at least one binder."
        )
    return result


def chain_groups(settings, names):
    return [settings["sequences"][n].split(":") for n in names] + [
        settings["receptor"]["sequence"].split(":")
    ]


def chain_ids(count):
    if not 2 <= count <= len(ascii_uppercase):
        raise ValueError("Each modeled complex must contain between 2 and 26 physical protein chains.")
    return list(ascii_uppercase[:count])
