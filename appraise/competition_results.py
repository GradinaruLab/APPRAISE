"""Report physical-chain confidence, observed coverage and per-model competition outcomes."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .panel_inputs import chain_groups
from .run_files import write


def _tm(value):
    return (
        float(value) if type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1 else np.nan
    )


def native_confidence(data, ids):
    """Map native AF3, ColabFold and JapanFold scores by physical chain ID."""
    labels = list(dict.fromkeys(data.get("chain_ids") or data.get("token_chain_ids") or []))
    if set(labels) != set(ids):
        labels = []  # An unlabeled vector cannot be assigned to a physical chain reliably.

    def vector(keys):
        for key in keys:
            value = data.get(key)
            if isinstance(value, dict):
                return {str(c): _tm(v) for c, v in value.items()}
            if isinstance(value, list) and len(value) == len(labels):
                return {c: _tm(v) for c, v in zip(labels, value)}
        return {}

    ptm = vector(("chains_ptm", "chain_ptm", "per_chain_ptm"))
    iptm = vector(("chain_iptm", "chains_iptm"))
    pairs = {}
    raw = data.get("pair_chains_iptm") or data.get("chain_pair_iptm") or data.get("pairwise_iptm") or {}
    if isinstance(raw, list) and len(raw) == len(labels):
        for a, row in zip(labels, raw):
            if isinstance(row, list) and len(row) == len(labels):
                pairs.update({(a, b): _tm(v) for b, v in zip(labels, row) if a != b})
    elif isinstance(raw, dict):
        for a, row in raw.items():
            if isinstance(row, dict):
                pairs.update({(a, b): _tm(v) for b, v in row.items() if a != b})
            elif len(a.split("-")) == 2:
                first, second = a.split("-")
                pairs[first, second] = pairs[second, first] = _tm(row)
    return ptm, iptm, pairs


def _complete_mean(values, weights=None):
    return float(np.average(values, weights=weights)) if values and np.isfinite(values).all() else np.nan


def report(root, scored, settings, samples, ranking):
    details, interfaces, binder_rows, model_rows = [], [], [], []
    spec = settings["receptor"]
    samples_by_model = {
        Path(sample["structure"]).stem: sample for sample in samples.values() if sample.get("structure")
    }
    for model, observations in scored.groupby("model_name", sort=False):
        sample = samples_by_model.get(model, {})
        identity = sample.get("identity", {}).get("chains", [])
        ids = sample.get("observed_chains", [])
        measurements = list(observations.itertuples())
        names = [row.peptide_name for row in measurements]
        if not identity:
            # Archived measurements lack the receptor chain ID and native confidence sidecars.
            ids = [str(row.peptide_chain) for row in measurements] + [None]
            identity = [{"name": n, "role": f"candidate_{i + 1}"} for i, n in enumerate(names)]
            identity.append({"name": spec["name"], "role": "receptor"})
        roles = [c["role"] for c in identity]
        groups = chain_groups(settings, names)
        lengths = [len(seq) for group in groups for seq in group]
        ca_means = getattr(measurements[0], "model_chain_plddt", None)
        ca_means = json.loads(ca_means) if isinstance(ca_means, str) else {}
        confidence = {}
        if sample.get("confidence_sha256") and sample.get("structure"):
            confidence = json.loads((root / sample["structure"]).with_name("confidence.json").read_text())
        ptm, iptm, pairs = native_confidence(confidence, ids)
        receptors = [c for c, role in zip(ids, roles) if role == "receptor"]
        distinct = len(names) == 2 and names[0] != names[1]
        if distinct:
            model_rows.append(
                {
                    "mean_plddt": _complete_mean([ca_means.get(chain, np.nan) for chain in ids], lengths),
                    "complex_ptm": _tm(confidence.get("ptm")),
                    "complex_iptm": _tm(confidence.get("iptm")),
                }
            )
        delta = measurements[0].B_POI - measurements[1].B_POI if distinct else 0
        outcomes = ["single"] if len(names) == 1 else ["self"] * 2 if not distinct else ["tie"] * 2
        if distinct and not math.isclose(delta, 0, abs_tol=1e-6):
            outcomes = ["winner", "loser"] if delta > 0 else ["loser", "winner"]
        role_rows = {}
        for chain, info, length in zip(ids, identity, lengths, strict=True):
            role = info["role"]
            slot = None if role == "receptor" else int(role.split("_")[-1]) - 1
            row = dict(
                model=model,
                chain=chain,
                role=role,
                protein=info["name"],
                residues=length,
                opponent=names[1 - slot] if slot is not None and len(names) == 2 else None,
                outcome="receptor" if slot is None else outcomes[slot],
                APPRAISE_B=measurements[slot].B_POI if slot is not None else np.nan,
                mean_plddt=ca_means.get(chain, np.nan),
                chain_ptm=ptm.get(chain, np.nan),
                chain_iptm=iptm.get(chain, np.nan),
                binder_receptor_iptm=_complete_mean([pairs.get((chain, r), np.nan) for r in receptors])
                if slot is not None
                else np.nan,
                complex_ptm=_tm(confidence.get("ptm")),
                complex_iptm=_tm(confidence.get("iptm")),
            )
            details.append(row)
            role_rows.setdefault(role, []).append(row)
        for (left, right), value in pairs.items():
            if left in ids and right in ids:
                interfaces.append(dict(model=model, from_chain=left, to_chain=right, pair_iptm=value))
        for rows in role_rows.values():
            if rows[0]["outcome"] in {"winner", "loser", "tie", "self", "single"}:
                binder_rows.append(
                    {
                        "model": model,
                        "outcome": rows[0]["outcome"],
                        **{
                            metric: _complete_mean(
                                [r[metric] for r in rows],
                                [r["residues"] for r in rows] if metric == "mean_plddt" else None,
                            )
                            for metric in ("mean_plddt", "chain_ptm", "chain_iptm", "binder_receptor_iptm")
                        },
                    }
                )
    binders = pd.DataFrame(binder_rows)
    summary = []
    for outcome in ("winner", "loser"):
        subset = binders[binders.outcome == outcome]
        for metric in ("mean_plddt", "chain_ptm", "chain_iptm", "binder_receptor_iptm"):
            summary.append(
                dict(
                    outcome=outcome,
                    metric=metric,
                    mean=subset[metric].mean(),
                    models_with_value=int(subset[metric].count()),
                    eligible_models=len(subset),
                )
            )
    metrics = ["mean_plddt", "complex_ptm", "complex_iptm"]
    model_confidence = pd.DataFrame(model_rows, columns=metrics)
    model_summary = pd.DataFrame(
        {
            "metric": metrics,
            "mean": model_confidence.mean().to_numpy(),
            "models_with_value": model_confidence.count().to_numpy(),
            "eligible_models": len(model_rows),
        }
    )
    observed = (
        scored[scored.peptide_name != scored.competitor] if len(settings["names"]) > 1 else scored.iloc[:0]
    )
    coverage = pd.DataFrame(
        {"peptide_name": ranking.peptide_name, "expected_opponents": len(settings["names"]) - 1}
    )
    coverage["observed_opponents"] = (
        coverage.peptide_name.map(observed.groupby("peptide_name").competitor.nunique()).fillna(0).astype(int)
    )
    coverage["competitive_models"] = (
        coverage.peptide_name.map(observed.groupby("peptide_name").model_name.nunique()).fillna(0).astype(int)
    )
    files = {
        "competition_results.csv": pd.DataFrame(details),
        "confidence_summary.csv": pd.DataFrame(summary),
        "model_confidence_summary.csv": model_summary,
        "chain_interfaces.csv": pd.DataFrame(
            interfaces, columns=["model", "from_chain", "to_chain", "pair_iptm"]
        ),
        "coverage.csv": coverage,
    }
    for name, table in files.items():
        write(root / name, table.to_csv(index=False).encode())
    return coverage
