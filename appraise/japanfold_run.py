"""Submit, monitor, and recover one JapanFold job per APPRAISE prediction."""

import json
import math
import os
import time
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import japanfold
from .japanfold import APIError, JapanFoldIssue
from .run_files import matches, read_json, sha256, write, write_json


_POLL_SECONDS = 5
_WINDOW_SECONDS = 3600
_NO_JOB_HTTP = {400, 401, 402, 403, 429}
_RESUMABLE_REJECTIONS = {401, 402, 403, 429}
_RESUME = "Resume the same APPRAISE run directory to recover the existing JapanFold jobs."


@dataclass(frozen=True)
class Prediction:
    key: str
    directory: Path
    payload: dict
    body: bytes
    residues: int
    chain_count: int = 3


def _predictions(root, jobs, settings, run_id):
    count = settings["predictions_per_input"]
    receptor = settings["receptor"]["sequence"]
    prefix = f"appraise-{uuid.UUID(run_id).hex}"
    result = []
    for job, names in jobs.items():
        sequences = [*(settings["sequences"][name] for name in names), receptor]
        sequences = [chain for role in sequences for chain in role.split(":")]
        for index in range(count):
            name = f"{prefix}-{len(result) + 1}"
            payload = japanfold.request_body(settings["protocol"], name, sequences, settings["seed"] + index)
            body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
            result.append(Prediction(f"{job}/{index + 1}", root / name, payload, body, sum(map(len, sequences)), len(sequences)))
    return result


def _api_issue(error):
    if error.status in {401, 403}:
        return JapanFoldIssue("japanfold_key", "JapanFold rejected the API key.",
                             "Supply an active key for the original JapanFold account, then resume.")
    if error.status == 402:
        return JapanFoldIssue("japanfold_credit", "The JapanFold account lacks credit for the next prediction.", _RESUME)
    if error.status == 404:
        return JapanFoldIssue("japanfold_unavailable_job", "A saved JapanFold job is unavailable to this API key.",
                             "Check the account and JapanFold’s result retention, then resume with the saved files.")
    if error.status == 400:
        return JapanFoldIssue("japanfold_request", "JapanFold rejected the prediction request.",
                             "Check the input and model settings before starting a different run.", "failed")
    return JapanFoldIssue("japanfold_connection", str(error), _RESUME)


def _active(record):
    return "charge_micros" not in record and "rejected_status" not in record


def _snapshot(quote, records, ready, total, max_parallel, cap):
    charged = sum(record.get("charge_micros", 0) for record in records.values())
    reserved = sum(record["reserve_micros"] for record in records.values() if _active(record))
    jobs = {key: {"id": record.get("job_id"), "status": record.get("status"),
                  "stage": record.get("stage"), "charge_micros": record.get("charge_micros")} for key, record in records.items()}
    states = list(jobs.values())
    return {"biller": "JapanFold (ai&)", "currency": "USD", "parallel_limit": max_parallel, "cap_micros": cap,
            "settled_micros": charged, "reserved_micros": reserved, "over_cap": charged > cap,
            "over_reserve": any(r.get("charge_micros", 0) > r["reserve_micros"] for r in records.values()),
            "ready": len(ready), "predictions": total, "active": sum(_active(r) for r in records.values()),
            "queued": sum(j["status"] == "queued" for j in states),
            "running": sum(j["status"] == "running" for j in states),
            "jobs": jobs, "quote": quote}


def _load(predictions):
    records = {}
    for prediction in predictions:
        file = prediction.directory / "intent.json"
        if not file.is_file():
            if any((prediction.directory / name).exists() for name in ("request.json", "job.json", "usage.json", "archive.zip")):
                raise ValueError("A JapanFold intent is missing next to a saved job.")
            continue
        record = read_json(file)
        charge = record.get("charge_micros")
        if (record.get("request_sha256") != sha256(prediction.body)
                or type(record.get("reserve_micros")) is not int or record["reserve_micros"] <= 0
                or ("charge_micros" in record and (type(charge) is not int or charge < 0
                    or not matches(prediction.directory / "usage.json", record.get("usage_sha256"))))
                or ("job_id" in record and not japanfold.valid_job_id(record["job_id"]))):
            raise ValueError("The saved JapanFold intent or billing record could not be verified.")
        if charge is not None:
            receipt = read_json(prediction.directory / "usage.json")
            if receipt.get("amount_micros") != charge or receipt.get("job") != record.get("job_id"):
                raise ValueError("The saved JapanFold charge disagrees with its billing receipt.")
        records[prediction.key] = record
    return records


def _persist(prediction, record):
    write_json(prediction.directory / "intent.json", record)


def _files(prediction, record):
    digests = record.get("artifact_sha256", {})
    paths = {name: prediction.directory / name for name in ("structure.cif", "confidence.json", "archive.zip")}
    if all(matches(path, digests.get(name)) for name, path in paths.items()):
        return {"model": paths["structure.cif"], "confidence": paths["confidence.json"],
                "archive": paths["archive.zip"], "job_id": record["job_id"], "sha256": digests}
    return None


def chain_confidence(hosted, seed, ids):
    """Map the zero-based Mol-1 and OpenDDE v2 output to the verified submission order."""
    row = read_json(hosted["confidence"])
    index = {str(i): chain for i, chain in enumerate(ids)}
    ptm = row.get("chains_ptm")
    if not isinstance(ptm, dict) or ptm.keys() != index.keys():
        return row
    row["chains_ptm"] = {index[i]: score for i, score in ptm.items()}
    pairs = row.get("pair_chains_iptm")
    if (isinstance(pairs, dict) and pairs.keys() == index.keys()
            and all(isinstance(v, dict) and v.keys() == index.keys() for v in pairs.values())):
        row["pair_chains_iptm"] = {
            index[i]: {index[j]: score for j, score in scores.items()} for i, scores in pairs.items()
        }

    # The normalized result has pairwise ipTM. Chain-to-rest ipTM is a different
    # metric, available only in the small, seed-specific native summary.
    member = f"competition/seed_{seed}/predictions/competition_summary_confidence_sample_0.json"
    try:
        with zipfile.ZipFile(hosted["archive"]) as archive:
            info = archive.getinfo(member)
            if info.file_size > 2_000_000:
                return row
            summary = json.loads(archive.read(info))
    except (KeyError, ValueError, zipfile.BadZipFile, RuntimeError, EOFError, RecursionError):
        return row
    if not isinstance(summary, dict):
        return row
    native_ptm, native_iptm = summary.get("chain_ptm"), summary.get("chain_iptm")
    # Require a complete vector and agreement with the normalized per-chain pTM
    # (rounded to six decimals) before assigning an unlabeled vector to chains.
    if (all(isinstance(v, list) and len(v) == len(ids) for v in (native_ptm, native_iptm))
            and all(type(n) in (float, int) and 0 <= n <= 1 for n in (*native_ptm, *native_iptm, *ptm.values()))
            and all(math.isclose(n, ptm[str(i)], abs_tol=1e-6) for i, n in enumerate(native_ptm))):
        row["chain_iptm"] = dict(zip(ids, native_iptm))
    return row


def _bind_account(root, client, records):
    account, rate = client.account()
    path = root / "account.json"
    if path.is_file():
        if read_json(path).get("account_sha256") != account:
            raise JapanFoldIssue("japanfold_account", "This API key belongs to a different JapanFold account.",
                                 "Supply a key for the original JapanFold account, then resume.")
    elif records:
        raise ValueError("The JapanFold account checkpoint is missing. Restore the original run directory.")
    else:
        write_json(path, {"account_sha256": account})
    return rate


def _submit(client, prediction, records, reserve, deadline):
    previous = records.get(prediction.key, {})
    record = {"status": "submission_unknown", "request_sha256": sha256(prediction.body),
              "idempotency_key": str(uuid.uuid4()), "reserve_micros": reserve,
              "sent_at": datetime.now(timezone.utc).isoformat(), "new_starts_before": deadline.isoformat()}
    if "rejected_status" in previous:
        record["rejected_attempts"] = [*previous.get("rejected_attempts", []),
                                       {"status": previous["rejected_status"], "sent_at": previous["sent_at"]}]
    prediction.directory.mkdir(exist_ok=True)
    _persist(prediction, record)
    records[prediction.key] = record
    write(prediction.directory / "request.json", prediction.body)
    try:
        job = client.submit(prediction.body, record["idempotency_key"])
    except APIError as exc:
        if exc.status in _NO_JOB_HTTP:
            record.update(status="rejected", rejected_status=exc.status)
            _persist(prediction, record)
            return _api_issue(exc)
        return _unknown()
    if not japanfold.valid_job_id(job.get("id")):
        return _unknown()
    record["job_id"] = job["id"]
    if job.get("status") in japanfold.STATUSES:
        record["status"] = job["status"]
    _persist(prediction, record)
    if not japanfold.matches_job(job, prediction.payload):
        return _protocol_issue()
    return None


def _unknown():
    return JapanFoldIssue("japanfold_submission_unknown", "JapanFold may have accepted a submission without returning its job ID.",
                         "Check JapanFold’s jobs page and resume the same directory. APPRAISE will look for the original job.")


def _protocol_issue():
    return JapanFoldIssue("japanfold_protocol", "JapanFold returned a different model or prediction protocol.",
                         "Review the provider job and expected settings in the APPRAISE output directory.", "failed")


def _recover(client, prediction, record):
    candidates = client.find_jobs(prediction.payload["name"])
    if len(candidates) == 1 and japanfold.matches_job(candidates[0], prediction.payload):
        job_id = candidates[0]["id"]
        submitted = client.read_job(job_id, "/input")
        if japanfold.matches_input(submitted, job_id, prediction.payload):
            record["job_id"] = job_id
            _persist(prediction, record)


def _collect(client, prediction, record):
    job_id = record["job_id"]
    job = client.read_job(job_id)
    status = job.get("status")
    if job.get("id") != job_id or status not in japanfold.STATUSES:
        raise APIError()
    verified = japanfold.matches_job(job, prediction.payload)
    stage = job.get("stage")
    stage = stage[:120] if isinstance(stage, str) else None
    if record.get("status") != status or record.get("stage") != stage:
        record.update(status=status, stage=stage)
        _persist(prediction, record)
    if status not in japanfold.TERMINAL:
        return None, None if verified else _protocol_issue()

    # Keep the original reservation until the provider supplies a closed USD receipt.
    if "charge_micros" not in record:
        try:
            receipt = client.read_job(job_id, "/usage")
        except APIError as exc:
            if exc.status == 404:
                return None, None
            raise
        if not receipt.get("closed_at"):
            return None, None
        amount = receipt.get("amount_micros")
        if receipt.get("job") != job_id or receipt.get("currency", "").lower() != "usd" or type(amount) is not int or amount < 0:
            raise APIError()
        usage = prediction.directory / "usage.json"
        write_json(usage, receipt)
        record.update(charge_micros=amount, usage_sha256=sha256(usage.read_bytes()))
        _persist(prediction, record)

    write_json(prediction.directory / "job.json", job)
    if not verified:
        return None, _protocol_issue()
    if status != "succeeded" or job.get("partial") or job.get("error"):
        return None, JapanFoldIssue("japanfold_prediction_failed",
                                   f"JapanFold did not deliver the complete prediction for {prediction.key}.",
                                   "Review the saved job in JapanFold. Completed predictions remain available.", "failed")
    remote_results = client.read_job(job_id, "/results")
    if remote_results.get("ready") is False:
        return None, None
    archive = client.archive(job_id)
    try:
        structure, row = japanfold.unpack_prediction(
            archive, prediction.payload["model"], prediction.residues, remote_results, job_id,
            chain_count=prediction.chain_count, seed=prediction.payload["params"]["seed"],
        )
    except ValueError as exc:
        return None, JapanFoldIssue("japanfold_artifacts", str(exc),
                                   "Check the saved JapanFold job and resume to retrieve its existing output.", "failed")
    output = prediction.directory
    write_json(output / "results.json", remote_results)
    write(output / "archive.zip", archive)
    write(output / "structure.cif", structure)
    write_json(output / "confidence.json", row)
    try:
        write(output / "native.log", client.notes(job_id))
    except APIError:
        pass  # The verified result and billing receipt remain useful if the native log is unavailable.
    record["artifact_sha256"] = {name: sha256((output / name).read_bytes())
                                 for name in ("archive.zip", "structure.cif", "confidence.json")}
    _persist(prediction, record)
    return _files(prediction, record), None


def predict_all(root, jobs, settings, run_id, key, max_parallel, cap, saved_quote, checkpoint):
    """Return verified files and any issue preventing a complete ranking."""
    root.mkdir(exist_ok=True)
    predictions = _predictions(root, jobs, settings, run_id)
    quote = dict(saved_quote, cap_micros=cap, parallel_limit=max_parallel) if saved_quote else None
    try:
        records = _load(predictions)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise JapanFoldIssue("japanfold_checkpoint", str(exc), "Restore the original JapanFold run checkpoints.") from None
    ready = {p.key: files for p in predictions if p.key in records and (files := _files(p, records[p.key]))}

    def update(stage, active=None):
        stats = _snapshot(quote, records, ready, len(predictions), max_parallel, cap)
        checkpoint(stage, active, stats)
        return stats

    if len(ready) == len(predictions):
        update("japanfold_ready")
        return ready, None
    key = key if key is not None else os.environ.get("JAPANFOLD_API_KEY")
    if not key:
        update("japanfold_key")
        return ready, JapanFoldIssue("japanfold_key", "A JapanFold API key is required for hosted predictions.",
                                     "Set JAPANFOLD_API_KEY or provide a key to Python, then resume.")
    deadline = datetime.now(timezone.utc) + timedelta(seconds=_WINDOW_SECONDS)
    stopped = None
    try:
        client = japanfold.Client(key)

        def current_quote(rate):
            return japanfold.quote(client, settings["protocol"]["model"], max(p.residues for p in predictions),
                                   len(predictions), max_parallel, cap, account_rate=rate)

        # New submissions use fresh rates. Accepted jobs keep their original reservations.
        rate = _bind_account(root, client, records)
        try:
            quote = current_quote(rate)
        except JapanFoldIssue as exc:
            stopped = exc
        update("japanfold_preflight")
        attempted_now = set()
        while True:
            waiting = False
            unknown = False
            pending = []
            for prediction in predictions:
                case = prediction.key
                if case in ready:
                    continue
                record = records.get(case)
                if record is None or (record.get("rejected_status") in _RESUMABLE_REJECTIONS and case not in attempted_now):
                    pending.append(prediction)
                    continue
                if "rejected_status" in record:
                    stopped = stopped or _api_issue(APIError(record["rejected_status"]))
                    continue
                if "job_id" not in record:
                    _recover(client, prediction, record)
                if "job_id" not in record:
                    unknown = True
                    continue
                files, problem = _collect(client, prediction, record)
                if files is not None:
                    ready[case] = files
                elif problem is None or _active(record):
                    waiting = True
                if problem is not None:
                    stopped = stopped or problem
            state = update("japanfold_monitoring")
            if len(ready) == len(predictions):
                return ready, None
            if state["over_reserve"] or state["over_cap"]:
                stopped = stopped or JapanFoldIssue("japanfold_billing_bound",
                                                   "A JapanFold charge exceeded its reserved amount or the run cap.",
                                                   "Review the settled JapanFold receipts before starting additional predictions.")
            if datetime.now(timezone.utc) >= deadline:
                if stopped or unknown:
                    return ready, stopped or _unknown()
                rate = _bind_account(root, client, records)
                try:
                    quote = current_quote(rate)
                except JapanFoldIssue as exc:
                    stopped = exc
                deadline = datetime.now(timezone.utc) + timedelta(seconds=_WINDOW_SECONDS)
                update("japanfold_preflight")
            if not stopped and not unknown:
                headroom = cap - state["settled_micros"] - state["reserved_micros"]
                reserve = quote["reserve_micros_per_job"]
                slots = min(max_parallel - state["active"], headroom // reserve)
                for prediction in pending[:max(0, slots)]:
                    if datetime.now(timezone.utc) >= deadline:
                        waiting = True  # Reprice before the next submission.
                        break
                    attempted_now.add(prediction.key)
                    problem = _submit(client, prediction, records, reserve, deadline)
                    update("japanfold_submitted", prediction.key)
                    waiting = True
                    if problem:
                        if problem.code != "japanfold_submission_unknown":
                            stopped = problem
                        break
            if unknown and not waiting:
                return ready, _unknown()
            if not waiting:
                if stopped:
                    return ready, stopped
                needed = reserve + state["settled_micros"]
                return ready, JapanFoldIssue("japanfold_budget",
                                            "The JapanFold spending cap cannot cover the next job’s reservation.",
                                            f"Resume the same run with a cap of at least USD {needed / 1_000_000:.6f} to start that job.")
            time.sleep(_POLL_SECONDS)
    except APIError as exc:
        return ready, _api_issue(exc)
    except JapanFoldIssue as exc:
        return ready, exc
    finally:
        update("japanfold_checkpoint")
