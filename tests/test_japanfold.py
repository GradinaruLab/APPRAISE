import gzip
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from appraise import japanfold, japanfold_run, runner
from appraise.nanobody import panel, resource


def archive_for(model, residues, structure=b"native structure fixture", *, seed=None):
    target = "competition"
    zeros = np.zeros((residues, residues), dtype=np.float32)
    arrays = dict(pae=zeros, pde=zeros, contact_probs=zeros, contact_cutoff_A=np.array(8, dtype=np.float32))
    if model == "mol1":
        arrays = dict(pae=zeros, pde=zeros)
    meta = {"model": model, "n_tokens": residues,
            "arrays": {name: {"shape": list(values.shape)} for name, values in arrays.items()}}
    native = io.BytesIO()
    np.savez(native, **arrays)
    row = {"id": target, "status": "ok", "samples": 1, "n_residues": residues,
           "n_chains": 3, "msa": model in {"mol1", "opendde-v2"}, "plddt": 0.8, "iptm": 0.5}
    if row["msa"]:
        row.update(chains_ptm={"0": 0.92, "1": 0.91, "2": 0.90},
                   pair_chains_iptm={"0": {"0": 0.92, "1": 0.15, "2": 0.73},
                                     "1": {"0": 0.15, "1": 0.91, "2": 0.37},
                                     "2": {"0": 0.73, "1": 0.37, "2": 0.90}})
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("results.json", json.dumps([row]))
        bundle.writestr(target + ".cif", structure)
        bundle.writestr(target + "_pae.json", json.dumps(meta))
        bundle.writestr(target + "_pae.npz", native.getvalue())
        if model in {"opendde-v2", "mol1"} and seed is not None:
            prefix = f"competition/seed_{seed}/predictions/competition_"
            bundle.writestr(prefix + "full_data_sample_0.json", "{}")
            bundle.writestr(prefix + "sample_0.cif", b"alternate native output")
            bundle.writestr(prefix + "summary_confidence_sample_0.json", json.dumps({
                "chain_ptm": [0.9200003, 0.91, 0.90], "chain_iptm": [0.4, 0.28, 0.52],
            }))
    return outer.getvalue(), row


class Provider:
    def __init__(self):
        self.submitted = {}
        self.outstanding = set()
        self.max_open = 0
        self.account_id = "original-account-hash"
        self.charge = 1000
        self.ambiguous = False
        self.visible = True
        self.receipt_delay = False
        self.failed = set()
        self.terminal = set()
        self.storage = None
        self.structure = lambda _: b"native structure fixture"

    def account(self):
        return self.account_id, {"currency": "usd", "per_hour": 0.26}

    def catalog(self):
        return {"cost": {"currency": "USD", "price_per_processor_hour": 0.26},
                "limits": {"reference_residues": 1024, "max_runtime_predict_s": 1500}}

    def models(self):
        return {"models": [{"id": model, "kind": "predict", "input_key": "targets", "max_residues": 1664,
                            "typical_cost": {"usd_per_target_p90": 0.002}} for model in japanfold.MODEL_NAMES]}

    def submit(self, encoded, key):
        payload = json.loads(encoded)
        assert isinstance(key, str) and key
        if self.storage is not None:
            intent = self.storage / payload["name"] / "intent.json"
            assert json.loads(intent.read_text())["idempotency_key"] == key
        assert payload["name"] not in (x["name"] for x in self.submitted.values())
        job_id = f"{len(self.submitted) + 1:032x}"
        residues = sum(len(line.split("sequence: ")[1].partition("}")[0])
                       for line in payload["targets"][0]["content"].splitlines() if "sequence: " in line)
        archive, row = archive_for(payload["model"], residues, self.structure(payload), seed=payload["params"]["seed"])
        self.submitted[job_id] = dict(payload, archive=archive, row=row, status_reads=0)
        self.outstanding.add(job_id)
        self.max_open = max(self.max_open, len(self.outstanding))
        if self.ambiguous:
            self.ambiguous = False
            raise japanfold.APIError()
        return self._job(job_id, "queued")

    def _job(self, job_id, status):
        j = self.submitted[job_id]
        return {k: j[k] for k in ("name", "params", "model")} | {"id": job_id, "kind": "predict", "status": status}

    def find_jobs(self, name):
        return [self._job(i, "queued") for i, j in self.submitted.items() if j["name"] == name and self.visible]

    def read_job(self, job_id, resource=""):
        job = self.submitted[job_id]
        if resource == "/input":
            target, = job["targets"]
            return {"id": job_id, "kind": "predict", "model": job["model"],
                    "input": {"files": [dict(target, name=target["name"] + ".yaml")]}}
        if resource == "/usage":
            assert job_id in self.terminal
            if self.receipt_delay:
                self.receipt_delay = False
                raise japanfold.APIError(404)
            self.outstanding.discard(job_id)
            return {"job": job_id, "closed_at": "2026-11-29T12:00:00Z", "amount_micros": self.charge, "currency": "usd"}
        if resource == "/results":
            return {"job_id": job_id, "kind": "predict", "ready": True, "rows": [job["row"]]}
        job["status_reads"] += 1
        if job["status_reads"] == 1:
            return self._job(job_id, "running")
        self.terminal.add(job_id)
        return self._job(job_id, "failed" if job_id in self.failed else "succeeded")

    def archive(self, job_id):
        return self.submitted[job_id]["archive"]

    def notes(self, job_id):
        return b"native provider log"


@pytest.fixture
def provider(monkeypatch):
    fake = Provider()
    monkeypatch.setattr(japanfold, "Client", lambda key=None: fake)
    monkeypatch.setattr(japanfold_run.time, "sleep", lambda seconds: None)
    return fake


def dispatch(tmp_path, cap, *, parallel=2, count=1):
    settings = {"protocol": japanfold.protocol("esmfold2-fast"), "receptor": {"sequence": "TVQ"},
                "sequences": {"a": "ACDE", "b": "FGHIK"}, "seed": 13, "predictions_per_input": count}
    events = []
    jobs = {"receptor_and_a_vs_b": ("a", "b"), "receptor_and_b_vs_a": ("b", "a")}
    outputs, issue = japanfold_run.predict_all(tmp_path, jobs, settings, "c3e67cb8-4bbe-4676-a1c9-349cb531be35",
                                               "fake-secret", parallel, cap, None, lambda *event: events.append(event))
    return outputs, issue, events[-1][2]


def test_parallel_cap_and_receipts_gate_submissions(provider, tmp_path):
    provider.storage = tmp_path
    provider.receipt_delay = True
    results, error, progress = dispatch(tmp_path, 300_000, count=2)
    assert error is None and len(results) == 4
    assert provider.max_open == 2 and len(provider.submitted) == 4
    assert [p["params"]["seed"] for p in provider.submitted.values()] == [13, 14, 13, 14]
    assert progress["settled_micros"] == 4000 and progress["reserved_micros"] == 0


def test_cap_pause_can_resume_without_resubmitting(provider, tmp_path):
    results, error, progress = dispatch(tmp_path, 112_667)
    assert error.code == "japanfold_budget" and len(results) == 1 and len(provider.submitted) == 1
    assert progress["settled_micros"] == 1000
    results, error, progress = dispatch(tmp_path, 200_000)
    assert error is None and len(results) == 2 and len(provider.submitted) == 2
    assert progress["settled_micros"] == 2000


def test_lost_submission_response_holds_reservation_and_recovers_existing_job(provider, tmp_path):
    provider.ambiguous, provider.visible = True, False
    outputs, issue, progress = dispatch(tmp_path, 250_000)
    assert not outputs and issue.code == "japanfold_submission_unknown" and len(provider.submitted) == 1
    assert progress["reserved_micros"] == 112_667
    provider.visible = True
    outputs, issue, progress = dispatch(tmp_path, 250_000)
    assert issue is None and len(outputs) == len(provider.submitted) == 2
    assert progress["settled_micros"] == 2000


def test_changed_account_and_excess_charge_block_new_work(provider, tmp_path):
    _, issue, _ = dispatch(tmp_path, 112_667)
    assert issue.code == "japanfold_budget" and len(provider.submitted) == 1
    provider.account_id = "different-account-hash"
    _, issue, _ = dispatch(tmp_path, 200_000)
    assert issue.code == "japanfold_account" and len(provider.submitted) == 1
    provider.account_id, provider.charge = "original-account-hash", 200_000
    _, issue, state = dispatch(tmp_path, 200_000, count=1)
    assert issue is None and state["over_reserve"] and state["over_cap"]


def test_invalid_archive_and_pending_model_never_look_complete(provider, tmp_path):
    original = provider.archive
    provider.archive = lambda _: b"truncated archive"
    results, error, state = dispatch(tmp_path, 250_000, parallel=1)
    assert not results and error.code == "japanfold_artifacts" and len(provider.submitted) == 1
    assert state["settled_micros"] == 1000
    provider.archive = original
    results, error, _ = dispatch(tmp_path, 250_000, parallel=1)
    assert error is None and len(results) == 2 and len(provider.submitted) == 2


@pytest.mark.parametrize("model", ["esmfold2", "opendde-v2", "mol1"])
def test_finished_remote_predictions_trigger_real_appraise_ranking(provider, tmp_path, monkeypatch, model):
    cmd = pytest.importorskip("pymol").cmd
    spec = panel()
    inputs = {}
    for first, second in (("Nb6B9", "Nb80"), ("Nb80", "Nb6B9")):
        filename = next(name for name in spec["structures"] if name.startswith(f"b2AR_and_{first}_vs_{second}_"))
        pdb, cif = tmp_path / f"{first}.pdb", tmp_path / f"{first}.cif"
        pdb.write_bytes(gzip.decompress(resource(filename + ".gz").read_bytes()))
        cmd.reinitialize()
        cmd.load(str(pdb), "fixture")
        for original, final in zip("BCD", "ABC", strict=True):
            cmd.alter(f"fixture and chain {original}", f"chain={final!r}")
        cmd.save(str(cif), "fixture")
        inputs[spec["candidates"][first]] = cif.read_bytes()
    cmd.reinitialize()
    provider.structure = lambda request: inputs[request["targets"][0]["content"].split("sequence: ", 1)[1].partition("}")[0]]
    cfg = runner.RunConfig(example="b2ar-two", engine="japanfold", predictions_per_input=1,
                           output_dir=tmp_path / "run", japanfold_model=model, japanfold_max_parallel_jobs=2,
                           japanfold_max_spend_usd="0.25")
    secret = "japanfold-test-secret"
    result = runner.run(cfg, japanfold_api_key=secret)
    assert result["status"] == "complete", result
    assert (result["completed_jobs"], result["completed_predictions"], result["completed_measurements"]) == (2, 2, 4)
    assert result["japanfold"]["settled_micros"] == 2000
    measurements = pd.read_csv(cfg.output_dir / "measurements.csv")
    assert len(measurements) == 4 and set(measurements["peptide_chain"]) == {"A", "B"}
    if model in {"mol1", "opendde-v2"}:
        details = pd.read_csv(cfg.output_dir / "competition_results.csv")
        assert len(details) == 6 and details["chain_ptm"].notna().all()
        for _, r in details.iterrows():
            assert r.chain_ptm == {"A": 0.92, "B": 0.91, "C": 0.90}[r.chain]
            assert r.chain_iptm == {"A": 0.4, "B": 0.28, "C": 0.52}[r.chain]
            if r.chain != "C":
                assert r.binder_receptor_iptm == {"A": 0.73, "B": 0.37}[r.chain]
        # Simulate the untouched numeric sidecars saved by 1.8.1.
        manifest = json.loads((cfg.output_dir / "run_manifest.json").read_text())
        for sample in manifest["samples"].values():
            sidecar = (cfg.output_dir / sample["structure"]).with_name("confidence.json")
            old = next((cfg.output_dir / "japanfold").glob("*/confidence.json")).read_bytes()
            sidecar.write_bytes(old)
            sample["confidence_sha256"] = japanfold.sha256(old)
        (cfg.output_dir / "run_manifest.json").write_text(json.dumps(manifest))
    for job in provider.submitted.values():
        assert job["model"] == model
        assert job["params"]["use_msa_server"] is (model != "esmfold2")
        assert job["params"]["diffusion_samples"] == 1 and job["params"]["seed"] == 42
        if model != "esmfold2":
            assert not {"fast", "recycling_steps", "sampling_steps"}.intersection(job["params"])
    for path in cfg.output_dir.rglob("*.json"):
        assert secret not in path.read_text()
    monkeypatch.delenv("JAPANFOLD_API_KEY", raising=False)
    monkeypatch.setattr(japanfold, "Client", lambda *_: pytest.fail("completed runs should resume offline"))
    resumed = runner.resume(cfg.output_dir)
    assert resumed["status"] == "complete" and resumed["run_id"] == result["run_id"]
    assert resumed["artifacts"] == result["artifacts"]


def test_native_chain_iptm_is_never_guessed_if_order_or_seed_differs(tmp_path):
    data, row = archive_for("mol1", 12, seed=17)
    files = {"archive": tmp_path / "archive.zip", "confidence": tmp_path / "confidence.json"}
    files["archive"].write_bytes(data)
    files["confidence"].write_text(json.dumps(row))
    ids = ["A", "B", "C"]
    assert "chain_iptm" not in japanfold_run.chain_confidence(files, 18, ids)
    row["chains_ptm"]["0"], row["chains_ptm"]["1"] = 0.91, 0.92
    files["confidence"].write_text(json.dumps(row))
    assert "chain_iptm" not in japanfold_run.chain_confidence(files, 17, ids)
    row["chains_ptm"].pop("1")
    files["confidence"].write_text(json.dumps(row))
    assert japanfold_run.chain_confidence(files, 17, ids) == row


def test_budget_and_live_price_quote_use_integer_micros(provider):
    preflight = runner.preflight(runner.RunConfig(engine="japanfold", japanfold_max_spend_usd="0.250001"))
    assert preflight["japanfold"]["cap_micros"] == 250_001
    assert preflight["japanfold"]["estimated_total_usd"] == 0.02
    assert preflight["japanfold"]["reserve_micros_per_job"] == 112_667
    with pytest.raises(ValueError, match="spending cap"):
        japanfold.limits(2, "0.0000001")


@pytest.mark.parametrize("model", ["mol1", "opendde-v2"])
def test_native_files_scoped_to_model_seed_and_single_sample(model):
    data, row = archive_for(model, 12, seed=37)
    result = {"job_id": "a" * 32, "kind": "predict", "ready": True, "rows": [row]}

    def read(data, seed):
        return japanfold.unpack_prediction(data, model, 12, result, result["job_id"], seed=seed)

    assert read(data, 37) == (b"native structure fixture", row)
    assert read(archive_for(model, 12)[0], 37) == (b"native structure fixture", row)
    # The native per-seed structure never substitutes for the verified, normalized one.
    missing = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as src, zipfile.ZipFile(missing, "w") as dst:
        for entry in src.namelist():
            if entry != "competition.cif":
                dst.writestr(entry, src.read(entry))
    with pytest.raises(ValueError, match="unexpected files"):
        read(missing.getvalue(), 37)
    with pytest.raises(ValueError, match="unexpected files"):
        read(data, 42)
    for extra in ("competition/seed_37/predictions/competition_sample_1.cif", "../foo", "x.txt"):
        archive = io.BytesIO(data)
        with zipfile.ZipFile(archive, "a") as bundle:
            bundle.writestr(extra, b"unexpected")
        with pytest.raises(ValueError, match="unexpected files"):
            read(archive.getvalue(), 37)


def test_native_zip_rejects_unexpected_paths():
    data, row = archive_for("esmfold2-fast", 12)
    archive = io.BytesIO(data)
    with zipfile.ZipFile(archive, "a") as bundle:
        bundle.writestr("../outside.txt", "fixture")
    result = {"job_id": "a" * 32, "kind": "predict", "ready": True, "rows": [row]}
    with pytest.raises(ValueError, match="unexpected files"):
        japanfold.unpack_prediction(archive.getvalue(), "esmfold2-fast", 12, result, result["job_id"])


def test_partial_provider_failure_retains_other_valid_prediction(provider, tmp_path):
    provider.failed.add(f"{1:032x}")
    outputs, issue, progress = dispatch(tmp_path, 250_000)
    assert issue.code == "japanfold_prediction_failed" and len(outputs) == 1
    assert progress["settled_micros"] == 2000 and progress["reserved_micros"] == 0
    assert {job["status"] for job in progress["jobs"].values()} == {"succeeded", "failed"}


def test_tampered_billing_checkpoint_prevents_new_submissions(provider, tmp_path):
    _, issue, _ = dispatch(tmp_path, 112_667)
    assert issue.code == "japanfold_budget" and len(provider.submitted) == 1
    receipt, = tmp_path.glob("*/usage.json")
    receipt.write_text("{}")
    with pytest.raises(japanfold.JapanFoldIssue, match="billing record"):
        dispatch(tmp_path, 200_000)
    assert len(provider.submitted) == 1


@pytest.mark.parametrize("rate_increases", [False, True])
def test_long_panels_refresh_pricing_under_original_cap(tmp_path, provider, monkeypatch, rate_increases):
    from datetime import datetime, timedelta, timezone

    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    started = now
    quoted_at = []
    catalog = provider.catalog

    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return now

    def next_hour(_seconds):
        nonlocal now
        now += timedelta(minutes=61)

    def current_catalog():
        quoted_at.append(now)
        response = catalog()
        if rate_increases and now > started:
            response["cost"]["price_per_processor_hour"] = 1
        return response

    monkeypatch.setattr(provider, "catalog", current_catalog)
    monkeypatch.setattr(japanfold_run, "datetime", Clock)
    monkeypatch.setattr(japanfold_run.time, "sleep", next_hour)
    outputs, issue, state = dispatch(tmp_path, 250_000, parallel=1, count=2)
    assert len(set(quoted_at)) > 1 and provider.max_open == 1
    assert state["cap_micros"] == 250_000 and state["reserved_micros"] == 0
    if rate_increases:
        assert issue.code == "japanfold_budget"
        assert len(outputs) == len(provider.submitted) == 1
        assert state["settled_micros"] == 1000
    else:
        assert issue is None and len(outputs) == len(provider.submitted) == 4
        assert state["settled_micros"] == 4000


def test_notebook_last_status_line_retains_live_provider_counts(monkeypatch, capsys, tmp_path):
    from appraise import __main__ as cli

    def fake_run(config, progress):
        progress({
            "stage": "japanfold_monitoring", "completed_predictions": 0, "expected_predictions": 10,
            "elapsed_seconds": 72, "japanfold": {
                "ready": 4, "predictions": 10, "running": 2, "queued": 0, "active": 2,
                "parallel_limit": 2, "settled_micros": 5200, "reserved_micros": 225334,
                "cap_micros": 250000, "over_cap": False, "over_reserve": False, "quote": {},
            },
        })
        return {"status": "complete"}

    monkeypatch.setattr(cli, "run", fake_run)
    assert cli.main(["run", "--engine", "japanfold", "--output", str(tmp_path),
                     "--japanfold-max-spend-usd", "0.25"]) == 0
    visible = capsys.readouterr().err.strip().splitlines()[-1]
    assert "4/10 ready" in visible and "0.005200 settled" in visible and "0.250000 cap" in visible
