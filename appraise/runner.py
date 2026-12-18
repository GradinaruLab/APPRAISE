"""Run and resume APPRAISE pairwise competitions."""

import contextlib
import fcntl
import gzip
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import __version__
from . import competition_inputs, gpu, japanfold, japanfold_run
from .nanobody import comparison, evaluate, ordered_inputs, panel, reference_measurements, resource
from .nanobody_models import PROTOCOLS, predict, runtime
from .run_files import matches as _current, read_json as _read, sha256 as _hash, write as _write, write_json as _json
from .utilities import SCORE_MATRIX_CMAP
from .panel_inputs import chain_groups, chain_ids
from .receptor_geometry import DIMENSIONS


# These published jobs use identical inference settings and bytes in the generalized adapter.
_RELEASE_132_INFERENCE = "b2ar-structure-v1/1824a0c17d1b82eb403a7b280596c10dec007c59a83b6c9afbad5f35cb29c8e6"
DEFAULT_STARTING_SEED = 42


@dataclass(frozen=True)
class RunConfig:
    example: str = "b2ar-two"
    engine: str = "auto"
    output_dir: str = "runs/b2ar-demo"
    predictions_per_input: int = 5
    seed: int | None = None
    candidates_csv: str | None = None
    receptor_csv: str | None = None
    receptor_name: str | None = None
    structures_dir: str | None = None
    confidence: str | None = None
    model_source: str | None = None
    structure_chains: str | None = None
    japanfold_model: str = "esmfold2-fast"
    japanfold_max_parallel_jobs: int = 1
    japanfold_max_spend_usd: str | float | None = None
    acceleration: str = "auto"

    def __post_init__(self):
        if self.seed is None:
            fixed_samples = self.example in {"b2ar-saved", "b2ar-reference"} or self.structures_dir is not None
            object.__setattr__(self, "seed", 0 if fixed_samples else DEFAULT_STARTING_SEED)


class RunIssue(Exception):
    def __init__(self, code, message, action, status="failed"):
        super().__init__(message)
        self.code, self.action, self.status = code, action, status


def _revision(*modules):
    return _hash(b"".join(Path(__file__).with_name(name + ".py").read_bytes() for name in modules))


def _now():
    return datetime.now(timezone.utc).isoformat()


def _configuration(config):
    spec = panel()
    known = spec["candidates"]
    custom = config.example == "custom"
    if config.example not in {"b2ar-two", "b2ar-saved", "b2ar-reference", "b2ar-six", "b2ar-panel", "custom"}:
        raise ValueError("Choose b2ar-two, b2ar-saved, b2ar-reference, b2ar-six, b2ar-panel or custom.")
    if type(config.predictions_per_input) is not int or not 1 <= config.predictions_per_input <= 5:
        raise ValueError("predictions_per_input must be an integer from 1 through 5.")
    if type(config.seed) is not int or not 0 <= config.seed <= 2**31 - 5:
        raise ValueError("seed must be a nonnegative 31-bit integer with room for five samples.")
    if not custom and any((config.receptor_csv, config.receptor_name, config.structures_dir, config.confidence,
                               config.model_source, config.structure_chains)):
        raise ValueError("Choose custom to supply a receptor or saved predictions.")
    receptor = spec["receptor"]
    sequences = known
    archived = config.example == "b2ar-reference"
    full = config.example == "b2ar-six" or archived
    if full and config.predictions_per_input != 5:
        raise ValueError("The six-nanobody reference and benchmark require five predictions per input.")
    names = list(known) if full else ["Nb6B9", "Nb80"]
    if config.example == "b2ar-panel":
        if not config.candidates_csv:
            raise ValueError("Supply --candidates-csv with peptide_name and peptide_seq columns.")
        rows = competition_inputs.csv_rows(config.candidates_csv, ("peptide_name", "peptide_seq"))
        names = [row.get("peptide_name", "").strip() for row in rows]
        if len(names) < 2 or len(set(names)) != len(names):
            raise ValueError("Select at least two distinct published β₂AR nanobodies.")
        for name, row in zip(names, rows):
            if name not in known or row.get("peptide_seq", "").strip().upper() != known[name]:
                raise ValueError(f"Name or exact published β₂AR sequence mismatch for {name!r}.")
    elif custom:
        if not config.candidates_csv or not config.receptor_csv:
            raise ValueError("Supply --candidates-csv and --receptor-csv for a custom panel.")
        receptor = competition_inputs.receptor(config.receptor_csv, config.receptor_name, receptor)
        sequences = competition_inputs.candidates(config.candidates_csv)
        names = list(sequences)
    elif config.candidates_csv:
        raise ValueError("Choose b2ar-panel or custom to use a candidates CSV.")
    if config.engine not in {"auto", "saved", "reference", "colabfold", "esmfold2-fast", "structures", "japanfold"}:
        raise ValueError("Choose auto, colabfold, esmfold2-fast, japanfold, saved, reference or structures.")
    engine = config.engine
    structure_chains = []
    if custom and config.structures_dir:
        if engine not in {"auto", "structures"} or config.seed != 0:
            raise ValueError("Saved predictions use the structures engine and retain their existing sample identities.")
        if config.confidence != "plddt-100":
            raise ValueError("Use --confidence plddt-100 only for predictions whose B-factor field contains model pLDDT.")
        if not (config.model_source or "").strip():
            raise ValueError("Supply --model-source with the folding engine or checkpoint used for these predictions.")
        if config.structure_chains is not None:
            structure_chains = [chain.strip() for chain in config.structure_chains.split(",")]
            if len(set(structure_chains)) != len(structure_chains) or not all(c.isalnum() for c in structure_chains):
                raise ValueError("Supply distinct physical chain IDs in binder then receptor order.")
        engine = "structures"
    elif engine == "structures" or config.confidence or config.model_source or config.structure_chains:
        raise ValueError("Use a custom panel and --structures to measure saved predictions.")
    if archived or config.example == "b2ar-saved":
        required = "reference" if archived else "saved"
        if engine not in {"auto", required} or config.seed != 0:
            raise ValueError("Archived inputs have a fixed producer and sample identities. Keep the preset engine and seed 0.")
        engine = required
    elif engine in {"saved", "reference"}:
        raise ValueError("Use b2ar-saved for archived structures or b2ar-reference for archived measurements.")
    protocol = PROTOCOLS.get(engine, {"engine": engine, "source": spec["source"]})
    implementation = gpu.implementation(engine, config.acceleration)
    if implementation == "fused":
        protocol = dict(protocol, acceleration="fused", kernel_backend="auto")
    elif implementation == "cuda":
        protocol = dict(gpu.CUDA_PROTOCOL)
    settings = {"example": config.example, "engine": engine, "names": names, "self_pairs": full,
                "sequences": {name: sequences[name] for name in names}, "receptor": receptor,
                "predictions_per_input": config.predictions_per_input, "seed": config.seed, "protocol": protocol}
    if engine == "structures":
        settings["protocol"] = {"engine": "Imported predictions", "source": config.model_source.strip(),
                                "confidence": config.confidence}
        settings["structure_chains"] = structure_chains
    if engine == "japanfold":
        japanfold.limits(config.japanfold_max_parallel_jobs, config.japanfold_max_spend_usd)
        settings["protocol"] = japanfold.protocol(config.japanfold_model)
    elif (config.japanfold_max_spend_usd is not None or config.japanfold_max_parallel_jobs != 1
          or config.japanfold_model != "esmfold2-fast"):
        raise ValueError("Choose the japanfold engine to use JapanFold settings.")
    return settings


def _plan(settings):
    jobs = ordered_inputs(settings["names"], settings["self_pairs"], settings["receptor"]["name"])
    for names in jobs.values():
        n = sum(len(role) for role in chain_groups(settings, names))
        chain_ids(n)
        if settings.get("structure_chains") and len(settings["structure_chains"]) != n:
            raise ValueError("The declared physical chain IDs must match each ordered complex. Omit the list to match unique chains by sequence.")
    count = len(jobs) * settings["predictions_per_input"]
    return jobs, {"expected_jobs": len(jobs), "expected_predictions": count, "expected_measurements": count * min(2, len(settings["names"]))}


def preflight(config):
    hardware = runtime()
    settings, reason = _select_engine(_configuration(config), hardware)
    if config.structures_dir and not Path(config.structures_dir).expanduser().is_dir():
        raise ValueError("Supply an existing directory containing the predicted structures.")
    jobs, counts = _plan(settings)
    receptor_len = len(settings["receptor"]["sequence"].replace(":", ""))
    max_residues = max(receptor_len + sum(len(settings["sequences"][name].replace(":", "")) for name in pair) for pair in jobs.values())
    plan = dict(counts, settings=settings, runtime=hardware, output_dir=str(Path(config.output_dir).expanduser().resolve()),
                max_complex_residues=max_residues, selection_reason=reason)
    if settings["engine"] == "japanfold":
        parallel, cap = japanfold.limits(config.japanfold_max_parallel_jobs, config.japanfold_max_spend_usd)
        plan["japanfold"] = japanfold.quote(japanfold.Client(), config.japanfold_model, max_residues,
                                          counts["expected_predictions"], parallel, cap)
    return plan


def _reason(engine):
    return {
        "auto": "Automatic fresh folding is available for the verified β₂AR panel on a Colab T4 with at least 4 GiB of free GPU memory. Choose an engine explicitly or score saved structures.",
        "reference": "Re-score the published six-nanobody measurements on CPU.",
        "saved": "Re-measure the published reciprocal structures on CPU.",
        "structures": "Measure saved protein predictions with declared model pLDDT on CPU.",
        "colabfold": "Explicit AlphaFold2-multimer v2 validation run with templates.",
        "esmfold2-fast": "Explicit experimental ColabFold2 preview ESMFold2-Fast validation run.",
        "japanfold": "Fold on JapanFold and score on the current machine. JapanFold bills the provider account.",
    }[engine]


def _select_engine(settings, hardware, saved_engine=None):
    if settings["engine"] != "auto":
        reason = _reason(settings["engine"])
        acceleration = settings["protocol"].get("acceleration")
        if acceleration:
            reason = f"{settings['protocol']['engine']} · {gpu.LABELS[acceleration]}. GPU results may differ from original JAX."
        if settings["engine"] == "japanfold":
            reason = f"{settings['protocol']['engine']}. {reason}"
        if settings["example"] == "custom" and settings["engine"] in {"colabfold", "esmfold2-fast"}:
            reason += (" This is a custom input. Measured Colab T4 evidence covers the published 554-residue "
                       "three-chain pair and two shorter Fast runtime controls.")
        return settings, reason
    if settings["example"] == "custom":
        spec = panel()
        receptor = settings["receptor"]
        verified = all(receptor.get(key) == val for key, val in spec["receptor"].items() if key != "name")
        if not verified or not set(settings["sequences"].values()) <= set(spec["candidates"].values()):
            return settings, ("Automatic GPU selection is scoped to the exact published β₂AR nanobody construct and candidates. "
                              "Select an engine explicitly to evaluate your inputs, or score saved model structures.")
    device = hardware.get("gpu") or {}
    free_memory = str(device.get("memory.free", ""))
    if saved_engine == "colabfold":
        reason = "Resuming with the previously selected AlphaFold2-multimer v2 fallback."
    elif (hardware.get("colab_release") and device.get("name") == "Tesla T4"
          and free_memory.isdecimal() and int(free_memory) >= 4096):
        reason = "Selected the validated AlphaFold2-multimer v2 fallback for the β₂AR panel on a Colab T4."
    else:
        return settings, _reason("auto")
    return dict(settings, engine="colabfold", protocol=PROTOCOLS["colabfold"]), reason


def _sample_inputs(job, names, settings, index):
    engine = settings["engine"]
    receptor = settings["receptor"]
    groups = chain_groups(settings, names)
    ids = iter(chain_ids(sum(map(len, groups))))
    chains = []
    for name, role, group in zip([*names, receptor["name"]],
                                 [*(f"candidate_{i+1}" for i in range(len(names))), "receptor"], groups):
        for sequence in group:
            chains.append({"role": role, "input_id": next(ids), "name": name,
                           "sequence_sha256": _hash(sequence.encode())})
    seed = None if engine in {"saved", "structures"} else settings["seed"]
    if engine in {"esmfold2-fast", "japanfold"}:
        seed += index
    return {"job": job, "chains": chains, "checkpoint_model": index + 1 if engine == "colabfold" else None,
            "seed": seed,
            "sample_index": 0 if engine in {"esmfold2-fast", "japanfold"} else index,
            "ordinal": index + 1, "engine": engine, "protocol": settings["protocol"]}


def _worker_environment():
    return {key: value for key, value in os.environ.items() if key != "JAPANFOLD_API_KEY"}


def _worker(args, log):
    with log.open("a", encoding="utf-8") as stream:
        completed = subprocess.run([sys.executable, "-m", "appraise.nanobody_structure", *map(str, args)],
                                   stdout=stream, stderr=subprocess.STDOUT, env=_worker_environment())
    if completed.returncode:
        tail = log.read_bytes()[-3500:].decode(errors="replace").strip().splitlines()
        raise ValueError(tail[-1] if tail else f"PyMOL exited with code {completed.returncode}.")


def _prepare_structure(folder, scratch, job, names, index, settings, record, log, *,
                       source_root=None, competition_args=(), hosted=None, alignment_cache=None):
    engine = settings["engine"]
    source = record["identity"].get("source")
    sequence_list = [*(settings["sequences"][name] for name in names), settings["receptor"]["sequence"]]
    suffix = Path(source["path"]).suffix.lower() if source else (".cif" if engine in {"esmfold2-fast", "japanfold"} else ".pdb")
    target = folder / f"{job}_unrelaxed_model_{index + 1}{suffix}"
    confidence = folder / "confidence.json"
    valid_bytes = (_current(target, record.get("structure_sha256"))
                   and (engine in {"saved", "structures"} or _current(confidence, record.get("confidence_sha256"))))
    expected_chains = chain_ids(len(record["identity"]["chains"]))
    if source and source.get("confidence_path"):
        digest = source["confidence_sha256"]
        if not _current(confidence, digest):
            external = Path(source_root) / source["confidence_path"]
            if not _current(external, digest):
                raise ValueError("Restore the original confidence sidecar before resuming.")
            _write(confidence, external.read_bytes())
        record["confidence_sha256"] = digest
    declared = "B,C,D" if engine == "saved" else ",".join(expected_chains)
    if source is not None:
        declared = ",".join(settings["structure_chains"])
    def validation_key(chains, digest):
        return _hash(json.dumps([_revision("nanobody_structure"), record["fingerprint"], declared, chains, digest]).encode())
    if valid_bytes:
        prior = record.get("observed_chains", [])
        if (len(prior) == len(expected_chains) and len(set(prior)) == len(prior)
                and record.get("chain_validation") == validation_key(prior, record["structure_sha256"])):
            return target
        data = target.read_bytes()
    elif engine == "saved":
        structures = panel()["structures"]
        archived = sorted(n for n in structures if n.startswith(job + "_unrelaxed_"))[index]
        data = gzip.decompress(resource(archived + ".gz").read_bytes())
        if _hash(data) != structures[archived]:
            raise ValueError(f"The bundled structure failed its archive checksum: {archived}")
        record["source_file"] = archived
    elif source is not None:
        original = Path(source_root) / source["path"]
        try:
            data = original.read_bytes()
        except OSError as exc:
            raise ValueError(f"Restore the model file {original} before resuming.") from exc
        if _hash(data) != source["sha256"]:
            raise ValueError(f"Saved prediction changed: {original}. Restore its original bytes or start a new run.")
        record["source_file"] = source["path"]
    elif hosted is not None:
        data = hosted["model"].read_bytes()
        scores = hosted["confidence"].read_bytes()
        if (_hash(data) != hosted["sha256"]["structure.cif"]
                or _hash(scores) != hosted["sha256"]["confidence.json"]):
            raise ValueError("The verified JapanFold output changed on disk. Resume to recover it.")
        _write(confidence, scores)
        record["confidence_sha256"] = _hash(scores)
    else:
        if not runtime()["gpu"]:
            raise RunIssue("gpu_unavailable", "New predictions require an attached NVIDIA GPU.",
                           "Connect a free Colab GPU and resume, or start b2ar-saved in a separate directory.", "blocked")
        distribution = "colabfold" if engine == "colabfold" else "alphafold3-colabfold"
        acceleration = settings["protocol"].get("acceleration")
        if acceleration != "cuda" and distribution not in runtime()["packages"]:
            raise RunIssue("engine_missing", f"The selected engine requires {distribution}.",
                           "Run the candidate notebook setup for the selected engine, then resume.", "blocked")
        model_args = {"sequences": sequence_list} if settings["example"] == "custom" else {}
        if acceleration:
            model_args["acceleration"] = acceleration
        if alignment_cache is not None:
            model_args["alignment_cache"] = alignment_cache
        model, scores, usage = predict(engine, job, names, index, settings["seed"], scratch, log, **model_args)
        record["resources"] = usage
        data = model.read_bytes()
        _write(confidence, scores.read_bytes())
        record["confidence_sha256"] = _hash(confidence.read_bytes())
    # Inspect before publishing an inference checkpoint. Reuse is tied to these exact bytes.
    candidate = scratch / target.name
    candidate.write_bytes(data)
    identity = scratch / "chains.json"
    _worker(["--inspect", candidate, identity, names[0], names[-1] if len(names) == 2 else "", declared, *competition_args], log)
    chains = _read(identity)
    if engine == "japanfold" and chains != expected_chains:
        raise ValueError("JapanFold structure chain IDs do not match the submitted protein chain IDs.")
    if settings["protocol"].get("acceleration") == "cuda" and chains != expected_chains:
        raise ValueError("Native ESMFold2 structure chain IDs do not match the submitted protein chain IDs.")
    if not valid_bytes:
        _write(target, data)
    record.update(structure_sha256=_hash(data), observed_chains=chains, chain_validation=validation_key(chains, _hash(data)),
                  structure=str(target.relative_to(folder.parents[2])),
                  plddt_source=("user-declared model pLDDT, 0-100" if source else "native model confidence, 0-100"),
                  structure_verified_at=_now())
    record.pop("measurement_sha256", None)
    return target


def _report(root, frame, settings, samples):
    # The scorer prints historical diagnostics. Keep CLI stdout exclusively machine-readable.
    with (root / "run.log").open("a", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        scored, matrix, ranking = evaluate(frame, settings["names"], settings["predictions_per_input"],
                                          self_pairs=settings["self_pairs"], historical=settings["engine"] == "reference",
                                          sequences=settings["sequences"], receptor=settings["receptor"])
    order = ranking["peptide_name"].tolist()
    grid = matrix.reindex(index=order, columns=order)
    from .competition_results import report
    coverage = report(root, scored, settings, samples, ranking)
    if settings["example"] == "custom":
        ranking = ranking.merge(coverage, on="peptide_name", validate="one_to_one")
    _write(root / "score_matrix.csv", grid.rename_axis("Binder").to_csv().encode())
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from io import BytesIO
    import numpy as np
    fig = Figure(figsize=(max(4.8, 0.72 * len(order) + 2), max(4, 0.68 * len(order) + 1.5)), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    observed = grid.to_numpy()[grid.notna().to_numpy()]
    limit = max(1.0, np.max(np.abs(observed))) if observed.size else 1.0
    from matplotlib import colormaps
    cmap = colormaps[SCORE_MATRIX_CMAP].with_extremes(bad="#e4e4e4")
    if settings["example"] == "custom":
        import seaborn as sns
        # Same ranked square grid and two-standard-deviation scale as the original APPRAISE heatmap.
        spread = 2 * np.std(observed) if observed.size else 0
        limit = spread if spread > 0 else limit
        ax.set_facecolor("#e4e4e4")
        sns.heatmap(grid, ax=ax, cmap=cmap, center=0, vmin=-limit, vmax=limit, square=True,
                    xticklabels=order, yticklabels=order, cbar_kws={"label": "Mean APPRAISE ΔB"})
        ax.set(xlabel="Competitor binder", ylabel="Binder of interest (POI)", title=settings["receptor"]["name"])
        ax.tick_params(axis="x", labelrotation=90)
        ax.tick_params(axis="y", labelrotation=0)
    else:
        im = ax.imshow(grid.to_numpy(), cmap=cmap, vmin=-limit, vmax=limit)
        title = "β₂AR nanobody competition"
        ax.set(xticks=range(len(order)), xticklabels=order, yticks=range(len(order)), yticklabels=order,
               xlabel="Competitor", ylabel="Candidate", title=title)
        ax.tick_params(axis="x", labelrotation=35)
        for i, j in zip(*np.where(grid.isna())):
            ax.text(j, i, "—", ha="center", va="center")
        fig.colorbar(im, ax=ax, label="Mean APPRAISE ΔB")
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=140)
    _write(root / "heatmap.png", buffer.getvalue())
    for data, filename in [(scored, "measurements.csv"), (ranking, "ranking.csv")]:
        _write(root / filename, data.to_csv(index=False).encode())
    return comparison(ranking) if settings["example"] in {"b2ar-reference", "b2ar-six"} else None


def _execute(root, settings, manifest, result, report_progress, japanfold_api_key):
    jobs, totals = _plan(settings)
    engine = settings["engine"]
    manifest_path = root / "run_manifest.json"
    log = root / "run.log"
    segment_start = time.monotonic()
    def checkpoint(stage, active_input=None):
        result.update(stage=stage, active_input=active_input, elapsed_seconds=round(time.monotonic() - segment_start, 2))
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"{_now()} {stage} {active_input or ''} {result['completed_predictions']}/{totals['expected_predictions']}\n")
        _json(manifest_path, manifest)
        _json(root / "result.json", result)
        if report_progress:
            report_progress(result.copy())

    checkpoint("preflight")
    if engine == "auto":
        raise RunIssue("unqualified_configuration", result["selection_reason"],
                       "Score saved predictions on CPU, or select a fresh prediction engine in a new run directory.", "blocked")
    if engine == "reference":
        frame = reference_measurements()
        result.update(completed_jobs=len(jobs), completed_predictions=frame["model_name"].nunique(), completed_measurements=len(frame))
    else:
        if importlib.util.find_spec("pymol") is None:
            raise RunIssue("pymol_missing", "Headless PyMOL is required to verify and measure structures.",
                           "Install this APPRAISE revision with the structures extra, then resume.", "blocked")
        source_root = manifest["config"].get("structures_dir")
        if source_root is not None and "source_structures" not in manifest:
            checkpoint("saved_predictions")
            manifest["source_structures"] = competition_inputs.imported_structures(
                source_root, jobs, settings["predictions_per_input"]
            )
            checkpoint("saved_predictions")
        hosted_outputs = None
        hosted_issue = None
        if engine == "japanfold":
            with log.open("a", encoding="utf-8") as stream:
                probe = subprocess.run([sys.executable, "-c", "from pymol import cmd"],
                                       stdout=stream, stderr=subprocess.STDOUT, env=_worker_environment())
            if probe.returncode:
                raise RunIssue("pymol_unavailable", "Headless PyMOL could not start.",
                               "Restore the local PyMOL dependencies listed in run.log, then resume.", "blocked")
            config = manifest["config"]
            parallel, cap = japanfold.limits(config["japanfold_max_parallel_jobs"], config["japanfold_max_spend_usd"])

            def hosted_progress(stage, active, state):
                result["japanfold"] = state
                manifest["japanfold"] = state
                checkpoint(stage, active)

            saved_quote = manifest.get("japanfold", {}).get("quote")
            hosted_outputs, hosted_issue = japanfold_run.predict_all(
                root / "japanfold", jobs, settings, manifest["run_id"], japanfold_api_key,
                parallel, cap, saved_quote, hosted_progress
            )
        chunks = []
        quant_revision = manifest["quantification_revision"]
        for job, names in jobs.items():
            job_completed = 0
            # At most one order's features are held in memory, never persisted.
            alignment_cache = ({} if settings["protocol"].get("acceleration") == "fused"
                               and settings["predictions_per_input"] > 1 else None)
            for i in range(settings["predictions_per_input"]):
                key = f"{job}/{i + 1}"
                hosted = None if hosted_outputs is None else hosted_outputs.get(key)
                if hosted_outputs is not None and hosted is None:
                    continue
                identity = _sample_inputs(job, names, settings, i)
                if hosted is not None:
                    identity["japanfold_job_id"] = hosted["job_id"]
                if source_root is not None:
                    identity["source"] = manifest["source_structures"][job][i]
                fingerprint = _hash(json.dumps([identity, manifest["inference_revision"]], sort_keys=True).encode())
                sample = manifest["samples"].setdefault(key, {})
                if sample.get("identity") == identity:
                    for revision in manifest.get("compatible_inference_revisions", []):
                        previous = _hash(json.dumps([identity, revision], sort_keys=True).encode())
                        if sample.get("fingerprint") == previous:
                            sample["fingerprint"] = fingerprint
                            break
                if sample.get("fingerprint") != fingerprint:
                    sample.clear()
                    sample.update(identity=identity, fingerprint=fingerprint)
                folder = root / "models" / job / str(i + 1)
                folder.mkdir(parents=True, exist_ok=True)
                checkpoint("structure", key)
                with tempfile.TemporaryDirectory(prefix="appraise-model-") as scratch:
                    started = time.monotonic()
                    saved_at = sample.get("structure_verified_at")
                    competition_args = []
                    if settings["example"] == "custom":
                        competition = Path(scratch) / "competition.json"
                        _json(competition, {"sequences": [*(settings["sequences"][name] for name in names),
                                                         settings["receptor"]["sequence"]],
                                            "anchor": settings["receptor"]["anchor"],
                                            "dimension_source": settings["receptor"].get("dimension_source"),
                                            "scoring_mode": settings["receptor"].get("scoring_mode", "membrane")})
                        competition_args = ["--competition", competition]
                    structure = _prepare_structure(folder, Path(scratch), job, names, i, settings, sample, log,
                                                   source_root=source_root, competition_args=competition_args,
                                                   hosted=hosted, alignment_cache=alignment_cache)
                    if hosted and settings["protocol"]["model"] in japanfold.MSA_MODELS:
                        # Rebuild the report sidecar from the original verified artifacts
                        # on resume too. Never change JapanFold's archived files or receipts.
                        scores = japanfold_run.chain_confidence(hosted, identity["seed"], sample["observed_chains"])
                        confidence_file = folder / "confidence.json"
                        if _read(confidence_file) != scores:
                            _json(confidence_file, scores)
                            sample["confidence_sha256"] = _hash(confidence_file.read_bytes())
                    if sample.get("structure_verified_at") != saved_at:
                        sample["structure_seconds"] = time.monotonic() - started
                    checkpoint("quantification", key)
                    measurements = folder / "measurements.csv"
                    if sample.get("quantification_revision") != quant_revision or not _current(measurements, sample.get("measurement_sha256")):
                        with tempfile.TemporaryDirectory(prefix="appraise-quant-") as quant:
                            rows = Path(quant) / "rows.csv"
                            _worker([structure, rows, names[0], names[-1] if len(names) == 2 else "",
                                     ",".join(sample["observed_chains"]), *competition_args], log)
                            _write(measurements, rows.read_bytes())
                        sample.update(quantification_revision=quant_revision, measurement_sha256=_hash(measurements.read_bytes()))
                    identity_columns = ("model_name", "receptor_name", "peptide_name", "peptide_chain", "peptide_seq")
                    chunks.append(pd.read_csv(measurements, converters=dict.fromkeys(identity_columns, str)))
                result["completed_predictions"] += 1
                result["completed_measurements"] += len(chunks[-1])
                sample["complete"] = True
                job_completed += 1
                if job_completed == settings["predictions_per_input"]:
                    result["completed_jobs"] += 1
                checkpoint("measured", key)
        if hosted_issue:
            if chunks:
                partial = root / "partial_measurements.csv"
                _write(partial, pd.concat(chunks, ignore_index=True).to_csv(index=False).encode())
                result["paths"][partial.name] = str(partial)
            checkpoint("japanfold_incomplete")
            raise hosted_issue
        frame = pd.concat(chunks, ignore_index=True)
    if settings["receptor"].get("dimension_source") == "hullrad":
        # Use one receptor shape throughout the panel so opponents share the same depth scale.
        best = frame.loc[frame["receptor_mean_plddt"].idxmax()]
        dims = {key: float(best["hullrad_" + key]) for key in DIMENSIONS}
        result["receptor_dimensions"] = dict(dims, source_model=best["model_name"])
        frame["model_rminor_angstrom"] = dims["rminor_angstrom"]
        frame["dimension_source_model"] = best["model_name"]
    checkpoint("ranking")
    scientific = _report(root, frame, settings, manifest["samples"])
    if scientific is not None:
        evidence = {"reference": "published AlphaFold2 measurements", "japanfold": settings["protocol"]["engine"]}
        scientific["evidence"] = evidence.get(engine, "newly generated structures")
        result["comparison"] = scientific
    result["artifacts"] = {name: {"path": str(root / name), "sha256": _hash((root / name).read_bytes())}
                           for name in ("measurements.csv", "ranking.csv", "heatmap.png", "score_matrix.csv", "coverage.csv",
                                        "competition_results.csv", "confidence_summary.csv", "model_confidence_summary.csv", "chain_interfaces.csv")}
    if engine == "japanfold":
        (root / "partial_measurements.csv").unlink(missing_ok=True)
    checkpoint("finished")


def run(config, *, progress=None, japanfold_api_key=None):
    """Execute or resume a run. The optional JapanFold API key is used in memory."""
    root = Path(config.output_dir).expanduser().resolve()
    result = {"schema_version": 1, "run_id": None, "status": "failed", "selected_engine": config.engine,
              "stage": "configuration", "completed_jobs": 0, "completed_predictions": 0, "completed_measurements": 0,
              "paths": {name: str(root / name) for name in ("run_manifest.json", "result.json", "run.log")}}
    manifest = None
    started = time.monotonic()
    lock = None
    try:
        requested = _configuration(config)
        source_root = str(Path(config.structures_dir).expanduser().resolve()) if config.structures_dir else None
        if source_root == str(root) or (source_root and (root in Path(source_root).parents or Path(source_root) in root.parents)):
            raise ValueError("Choose separate directories for saved input structures and the APPRAISE run output.")
        root.mkdir(parents=True, exist_ok=True)
        lock = (root / ".appraise.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RunIssue("run_busy", "Another process is writing this run directory.", "Wait for that process, then resume.", "blocked")
        manifest_path = root / "run_manifest.json"
        existing = None
        if manifest_path.exists():
            existing = _read(manifest_path)
            if (not isinstance(existing, dict) or existing.get("schema_version") != 1 or not isinstance(existing.get("samples"), dict)
                    or not isinstance(existing.get("segments"), list) or not existing.get("run_id")):
                raise RunIssue("invalid_manifest", "The saved run manifest is unreadable or has an unsupported schema.",
                               "Restore its last durable copy, or use a new directory.")
        hardware = runtime()
        saved_engine = None
        if existing is not None and existing["config"].get("engine") == "auto":
            saved_engine = existing["settings"]["engine"]
        settings, reason = _select_engine(requested, hardware, saved_engine)
        _, counts = _plan(settings)
        result.update(counts, selected_engine=settings["engine"], selection_reason=reason)
        if existing is not None:
            if existing["config"].get("structures_dir") != source_root:
                raise RunIssue("config_mismatch", "The saved run uses a different structure source directory.",
                               "Resume the existing run or choose a new output directory.")
            if existing["settings"] != settings:
                unresolved = requested["engine"] == "auto" and existing["settings"] == requested and not existing["samples"]
                if not unresolved:
                    raise RunIssue("config_mismatch", "The saved run uses different inputs or settings.",
                                   "Resume the existing run or choose a new output directory.")
                existing["settings"] = settings
            manifest = existing
        else:
            if any(p.name != ".appraise.lock" for p in root.iterdir()):
                raise ValueError("The output directory already contains other files. Choose a new directory.")
            manifest = {"schema_version": 1, "run_id": str(uuid.uuid4()), "settings": settings,
                        "config": dict(asdict(config), output_dir=str(root), structures_dir=source_root), "samples": {}, "segments": []}
            if config.candidates_csv:
                normalized = pd.DataFrame(list(settings["sequences"].items()), columns=["peptide_name", "peptide_seq"])
                _write(root / "candidates.csv", normalized.to_csv(index=False).encode())
                manifest["config"]["candidates_csv"] = "candidates.csv"
            if config.receptor_csv:
                receptor = settings["receptor"]
                normalized = pd.DataFrame([dict(receptor_name=receptor["name"], receptor_seq=receptor["sequence"],
                                                anchor_site=receptor["anchor"], dmax_angstrom=receptor["dmax_angstrom"],
                                                axial_ratio=receptor["axial_ratio"], rminor_angstrom=receptor["rminor_angstrom"])])
                if "scoring_mode" in receptor:
                    normalized["scoring_mode"] = receptor["scoring_mode"]
                if "dimension_source" in receptor:
                    normalized["dimension_source"] = receptor["dimension_source"]
                if receptor["anchor"] == "unanchored":
                    normalized["anchor_site"] = ""
                _write(root / "receptor.csv", normalized.to_csv(index=False).encode())
                manifest["config"].update(receptor_csv="receptor.csv", receptor_name=None)
        if settings["engine"] == "japanfold":
            # Operational limits can be changed on an explicit resume without changing the scientific inputs.
            _, cap = japanfold.limits(config.japanfold_max_parallel_jobs, config.japanfold_max_spend_usd)
            manifest["config"].update(japanfold_max_parallel_jobs=config.japanfold_max_parallel_jobs,
                                      japanfold_max_spend_usd=f"{cap // 1_000_000}.{cap % 1_000_000:06d}")
        if manifest.get("inference_revision") == _RELEASE_132_INFERENCE:
            manifest["previous_inference_revision"] = _RELEASE_132_INFERENCE
        # Keep validation/quantification edits independent of expensive inference.
        inference_revision = "b2ar-structure-v1/" + _revision("nanobody_models", "_esmfold2_port")
        if settings["protocol"].get("acceleration") == "cuda":
            inference_revision = "ef2-cuda-v1/" + _revision("nanobody_models", "gpu")
        if settings["engine"] == "japanfold":
            inference_revision = "japanfold-structure-v1/" + _revision("japanfold")
        previous = manifest.get("inference_revision")
        compatible = {_RELEASE_132_INFERENCE,
                      "b2ar-structure-v1/6b12a8653d13c798786b7c7198006a819d7204fdf786bec83a7f29f253c935c0",
                      "b2ar-structure-v1/e708894b90035865eb87b6722a56343b32dfda7676827f9ebecc1093a95c544a",
                      "japanfold-structure-v1/bc89228d982ca646883692d585ac012b7686bc703dfec67d204b7fdd19e17e4d",
                      "japanfold-structure-v1/d1169254f649912ac445299c5d163c1159875713320e00fb7cb4d722545e6746",
                      "japanfold-structure-v1/729c3c3cdb8bd10ebb52d7c396fdf59480b1a4edfee797dbfb90c93a742f0af6"}
        if previous in compatible:
            manifest["compatible_inference_revisions"] = sorted(compatible.intersection(
                [*manifest.get("compatible_inference_revisions", []), previous, manifest.get("previous_inference_revision")]))
        manifest.update(inference_revision=inference_revision,
                        quantification_revision=_revision("pymol_quantify_peptide_binding", "nanobody_structure", "receptor_geometry") + "/" + hardware["packages"].get("pymol-open-source", "unknown"),
                        scoring_revision=_revision("nanobody", "score_calculation", "utilities", "competition_results"))
        segment = {"start": _now(), "environment": hardware, "package_version": __version__}
        manifest["segments"].append(segment)
        result.update(run_id=manifest["run_id"], status="interrupted")
        _execute(root, settings, manifest, result, progress, japanfold_api_key)
        result.update(status="complete", failure_code=None, next_action=None)
    except KeyboardInterrupt:
        result.update(status="interrupted", failure_code="interrupted", error="Run interrupted.", next_action="Resume the same run directory.")
    except (RunIssue, japanfold.JapanFoldIssue) as exc:
        result.update(status=exc.status, failure_code=exc.code, error=str(exc), next_action=exc.action)
    except MemoryError as exc:
        result.update(status="failed", failure_code="insufficient_memory", error=str(exc),
                      next_action="Check run.log for the failing memory stage. Resume on a suitable free runtime or score archived structures in a separate run.")
    except (OSError, ValueError, KeyError, ImportError, subprocess.SubprocessError, RuntimeError) as exc:
        stage = result["stage"]
        action = "Check the inputs and output directory." if stage == "configuration" else "Read run.log, correct the reported error and resume the same directory."
        result.update(status="failed", failure_code=f"{stage}_error", error=str(exc), next_action=action)
    finally:
        try:
            result["elapsed_seconds"] = round(time.monotonic() - started, 3)
            if manifest is not None:
                if manifest["segments"]:
                    manifest["segments"][-1].update(end=_now(), status=result["status"])
                manifest["last_status"] = result["status"]
                _json(root / "result.json", result)
                _json(root / "run_manifest.json", manifest)
        except OSError as exc:
            result.update(status="failed", failure_code="persistence_error", error=str(exc),
                          next_action="Restore write access to the destination and resume.")
        finally:
            if lock is not None:
                lock.close()
    return result


def resume(run_dir, *, progress=None, japanfold_api_key=None, japanfold_max_parallel_jobs=None, japanfold_max_spend_usd=None):
    root = Path(run_dir).expanduser().resolve()
    try:
        manifest = _read(root / "run_manifest.json")
        config = manifest["config"]
        config.setdefault("seed", manifest.get("settings", {}).get("seed", 0))
        # Pre-acceleration projects always used the original JAX command.
        config.setdefault("acceleration", "standard")
        config["output_dir"] = str(root)
        if config.get("candidates_csv"):
            config["candidates_csv"] = str(root / "candidates.csv")
        if config.get("receptor_csv"):
            config["receptor_csv"] = str(root / "receptor.csv")
        if japanfold_max_parallel_jobs is not None:
            config["japanfold_max_parallel_jobs"] = japanfold_max_parallel_jobs
        if japanfold_max_spend_usd is not None:
            config["japanfold_max_spend_usd"] = japanfold_max_spend_usd
        return run(RunConfig(**config), progress=progress, japanfold_api_key=japanfold_api_key)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"schema_version": 1, "status": "failed", "failure_code": "invalid_manifest",
                "error": str(exc), "next_action": "Choose the directory containing the original run_manifest.json."}
