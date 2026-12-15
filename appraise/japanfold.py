"""JapanFold API, documented billing estimates, and native result validation."""

import io
import json
import math
import re
import ssl
import stat
import sys
import time
import zipfile
from decimal import Decimal, InvalidOperation
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPSHandler, HTTPRedirectHandler, Request, build_opener

import numpy as np

from .run_files import sha256


MODEL_NAMES = {
    "esmfold2-fast": "ESMFold2-Fast",
    "esmfold2": "ESMFold2 Standard",
    "opendde-v2": "OpenDDE v2",
    "mol1": "Mol-1",
}
MSA_MODELS = {"opendde-v2", "mol1"}
TERMINAL = frozenset({"succeeded", "failed", "canceled"})
STATUSES = TERMINAL | {"queued", "running"}
_ORIGIN = "https://api.japanfold.aiand.com"
_JOB_ID = re.compile(r"[a-f0-9]{32}")
_MICROS = 1_000_000
# Allow time for the provider's watchdog and metering to settle.
_METER_MARGIN_SECONDS = 60
_ARCHIVE_BYTES = 64_000_000


class JapanFoldIssue(Exception):
    def __init__(self, code, message, action, status="blocked"):
        super().__init__(message)
        self.code, self.action, self.status = code, action, status


class APIError(Exception):
    def __init__(self, status=None):
        self.status = status
        super().__init__(f"JapanFold returned HTTP {status}." if status else "JapanFold did not return a valid response.")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Client:
    def __init__(self, key=None):
        if key is not None and (not isinstance(key, str) or not key.strip() or any(c.isspace() for c in key.strip())):
            raise JapanFoldIssue("japanfold_key", "The JapanFold API key is invalid.",
                                 "Set JAPANFOLD_API_KEY or supply a JapanFold API key to the Python runner.")
        self._key = key.strip() if key else None
        tls = ssl.create_default_context()
        if sys.platform == "darwin" and Path("/etc/ssl/cert.pem").is_file():
            tls.load_verify_locations("/etc/ssl/cert.pem")
        self._opener = build_opener(HTTPSHandler(context=tls), _NoRedirect())

    def _fetch(self, path, *, body=None, idempotency_key=None, public=False, limit=8_000_000):
        if not path.startswith("/v1/"):
            raise ValueError("Invalid JapanFold API path.")
        headers = {"Accept": "application/json"}
        if not public and self._key:
            headers["Authorization"] = "Bearer " + self._key
        if body is not None:
            headers.update({"Content-Type": "application/json", "Idempotency-Key": idempotency_key})
        request = Request(_ORIGIN + path, data=body, headers=headers)
        attempts = 1 if body is not None else 3
        for attempt in range(attempts):
            try:
                with self._opener.open(request, timeout=35) as stream:
                    data = stream.read(limit + 1)
                if len(data) > limit:
                    raise APIError()
                return data
            except HTTPError as exc:
                if exc.code not in {429, 500, 502, 503, 504} or attempt + 1 == attempts:
                    raise APIError(exc.code) from None
                retry = exc.headers.get("Retry-After", "")
                delay = min(int(retry), 15) if retry.isdecimal() else 2 ** (attempt + 1)
            except (URLError, OSError, HTTPException):
                if attempt + 1 == attempts:
                    raise APIError() from None
                delay = 2 ** (attempt + 1)
            time.sleep(delay)

    def _json(self, path, **kwargs):
        try:
            obj = json.loads(self._fetch(path, **kwargs))
        except (ValueError, UnicodeError):
            raise APIError() from None
        if not isinstance(obj, dict):
            raise APIError()
        return obj

    def catalog(self):
        return self._json("/v1/catalog", public=True)

    def models(self):
        return self._json("/v1/models", public=True)

    def account(self):
        response = self._json("/v1/account")
        account, rate = response.get("account"), response.get("rate")
        if not isinstance(account, str) or not account or not isinstance(rate, dict):
            raise APIError()
        # Retain neither the provider's account identifier nor account profile information.
        return sha256(account.encode()), rate

    def submit(self, body, key):
        return self._json("/v1/predictions", body=body, idempotency_key=key)

    def read_job(self, job_id, resource=""):
        return self._json(_job_path(job_id) + resource)

    def find_jobs(self, name):
        cursor = None
        seen = set()
        # An inconclusive listing leaves the reservation in place.
        for _ in range(10):
            params = {"limit": 100}
            if cursor is not None:
                params["cursor"] = cursor
            page = self._json("/v1/jobs?" + urlencode(params))
            rows = page.get("data")
            if not isinstance(rows, list):
                raise APIError()
            matches = [row for row in rows if isinstance(row, dict) and row.get("name") == name]
            if matches:
                return matches
            cursor = page.get("next_cursor")
            if not page.get("has_more") or not isinstance(cursor, str) or cursor in seen:
                return []
            seen.add(cursor)
        return []

    def archive(self, job_id):
        return self._fetch(_job_path(job_id) + "/archive", limit=_ARCHIVE_BYTES)

    def notes(self, job_id):
        return self._fetch(_job_path(job_id) + "/logs", limit=1_000_000)


def _job_path(job_id):
    if not valid_job_id(job_id):
        raise APIError()
    return "/v1/jobs/" + job_id


def valid_job_id(value):
    return isinstance(value, str) and _JOB_ID.fullmatch(value) is not None


def dollars_to_micros(value):
    if isinstance(value, bool) or value is None:
        raise ValueError("Set a nonnegative JapanFold spending cap in USD.")
    try:
        usd = Decimal(str(value))
        if not usd.is_finite() or usd < 0 or usd > 1_000_000_000:
            raise ValueError
        micros = usd * _MICROS
        if micros != micros.to_integral_value():
            raise ValueError
    except (InvalidOperation, ValueError):
        raise ValueError("Set a finite, nonnegative JapanFold spending cap with up to six decimal places.") from None
    return int(micros)


def limits(max_parallel_jobs, max_spend_usd):
    if type(max_parallel_jobs) is not int or max_parallel_jobs < 1:
        raise ValueError("Set the JapanFold parallel job limit to a positive integer.")
    return max_parallel_jobs, dollars_to_micros(max_spend_usd)


def protocol(model):
    if model not in MODEL_NAMES:
        raise ValueError("Choose a JapanFold prediction model from " + ", ".join(MODEL_NAMES) + ".")
    params = {"diffusion_samples": 1, "output_format": "cif", "write_pae": True}
    if model in MSA_MODELS:
        # Use each model's native sampling and recycling defaults.
        params["use_msa_server"] = True
    else:
        params.update(fast=True, recycling_steps=10, sampling_steps=15)
    if model == "esmfold2":
        params["use_msa_server"] = False
    return {"engine": "JapanFold " + MODEL_NAMES[model], "model": model, "params": params}


def request_body(protocol, name, sequences, seed):
    from .panel_inputs import chain_ids
    content = "version: 1\nsequences:\n" + "".join(
        f"  - protein: {{id: {chain}, sequence: {sequence}}}\n"
        for chain, sequence in zip(chain_ids(len(sequences)), sequences, strict=True)
    )
    return {"model": protocol["model"], "name": name, "targets": [{"name": "competition", "content": content}],
            "params": dict(protocol["params"], seed=seed)}


def _rate(currency, value):
    if str(currency).lower() != "usd" or isinstance(value, bool):
        raise ValueError
    rate = Decimal(str(value))
    if not rate.is_finite() or rate <= 0:
        raise ValueError
    return rate


def quote(client, model, residues, predictions, max_parallel, cap, *, account_rate=None):
    try:
        catalog, models = client.catalog(), client.models()
        documented = next(entry for entry in models["models"] if entry["id"] == model)
        if documented["kind"] != "predict" or documented["input_key"] != "targets" or documented["max_residues"] < residues:
            raise JapanFoldIssue("japanfold_input_limit", f"{MODEL_NAMES[model]} cannot accept this {residues}-residue input.",
                                 "Choose a supported input and start a new run.")
        cost = catalog["cost"]
        rate = _rate(cost["currency"], cost["price_per_processor_hour"])
        if account_rate is not None:
            rate = max(rate, _rate(account_rate["currency"], account_rate["per_hour"]))
        limits_record = catalog["limits"]
        reference = limits_record["reference_residues"]
        watchdog = limits_record["max_runtime_predict_s"]
        if type(reference) is not int or type(watchdog) is not int or min(reference, watchdog) <= 0:
            raise ValueError
        scale = max(Decimal(1), (Decimal(residues) / reference) ** 3)
        upper_seconds = math.ceil(watchdog * scale) + _METER_MARGIN_SECONDS
        reserve = math.ceil(rate * upper_seconds * _MICROS / 3600)
        typical = documented.get("typical_cost") or {}
        observed = typical.get("usd_per_target_p90")
        estimate = float(Decimal(str(observed)) * predictions) if observed is not None else None
        if estimate is not None and (not math.isfinite(estimate) or estimate < 0):
            raise ValueError
    except (APIError, KeyError, StopIteration, TypeError, InvalidOperation, ValueError, OverflowError):
        raise JapanFoldIssue("japanfold_quote", "APPRAISE could not verify JapanFold pricing and the prediction watchdog.",
                             "Retry preflight when JapanFold’s public catalog is available.") from None
    return {"model": model, "biller": "JapanFold (ai&)", "currency": "USD", "cap_micros": cap,
            "parallel_limit": max_parallel, "predictions": predictions,
            "estimated_total_usd": estimate, "estimate_basis": "Recent JapanFold 90th percentile per prediction",
            "rate_usd_per_processor_hour": float(rate), "reserve_micros_per_job": reserve,
            "reservation_processor_seconds": upper_seconds, "max_residues_per_job": residues}


def matches_job(job, request):
    params = job.get("params")
    return (valid_job_id(job.get("id")) and job.get("kind") == "predict" and job.get("name") == request["name"]
            and job.get("model") == request["model"] and isinstance(params, dict)
            and all(type(params.get(k)) is type(v) and params[k] == v for k, v in request["params"].items()))


def matches_input(document, job_id, request):
    provider_input = document.get("input")
    files = provider_input.get("files") if isinstance(provider_input, dict) else None
    target, = request["targets"]
    return (document.get("id") == job_id and document.get("kind") == "predict"
            and document.get("model") == request["model"] and isinstance(files, list) and len(files) == 1
            and isinstance(files[0], dict) and files[0].get("name") in {target["name"], target["name"] + ".yaml"}
            and files[0].get("content") == target["content"])


def _zip_members(archive, expected, limit, *, optional=frozenset()):
    entries = archive.infolist()
    names = {entry.filename for entry in entries}
    if (len(names) != len(entries) or not expected <= names <= (expected | optional)
            or sum(entry.file_size for entry in entries if entry.filename in expected) > limit
            or sum(entry.file_size for entry in entries if entry.filename in optional) > 128_000_000
            or any(entry.is_dir() or stat.S_ISLNK(entry.external_attr >> 16) for entry in entries)):
        raise ValueError("The JapanFold archive has unexpected files or exceeds its size limit.")


def unpack_prediction(archive, model, residues, remote_results, job_id, *, chain_count=3, seed=None):
    """Return the one native structure and its confidence row after validating the archive."""
    target = "competition"
    native_files = {target + suffix for suffix in (".cif", "_pae.json", "_pae.npz")}
    # Some providers include their original files alongside JapanFold's normalized outputs.
    # Never extract these copies or use them in place of a required top-level file.
    optional = set()
    if model in MSA_MODELS and type(seed) is int and seed >= 0:
        prefix = f"{target}/seed_{seed}/predictions/{target}_"
        optional.update(prefix + name for name in (
            "full_data_sample_0.json", "sample_0.cif", "summary_confidence_sample_0.json",
        ))
    if (remote_results.get("job_id") != job_id or remote_results.get("ready") is not True
            or remote_results.get("kind") != "predict"):
        raise ValueError("JapanFold result identity or readiness could not be verified.")
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
            _zip_members(bundle, native_files | {"results.json"}, _ARCHIVE_BYTES, optional=optional)
            rows = json.loads(bundle.read("results.json"))
            if not isinstance(rows, list) or len(rows) != 1 or rows != remote_results.get("rows"):
                raise ValueError("The JapanFold archive does not match its result manifest.")
            row, = rows
            if (row.get("id") != target or row.get("status") != "ok" or row.get("samples") != 1
                    or row.get("n_residues") != residues or row.get("n_chains") != chain_count
                    or row.get("msa") is not (model in MSA_MODELS)
                    or any(type(row.get(name)) not in (int, float) or not 0 <= row[name] <= 1
                           for name in ("plddt", "iptm"))):
                raise ValueError("JapanFold returned incomplete or incompatible prediction metadata.")
            native = json.loads(bundle.read(target + "_pae.json"))
            _check_confidence(bundle.read(target + "_pae.npz"), native, model, residues)
            structure = bundle.read(target + ".cif")
            if not structure.strip():
                raise ValueError("JapanFold returned an empty mmCIF structure.")
    except (KeyError, TypeError, AttributeError, OSError, zipfile.BadZipFile, RuntimeError, EOFError) as exc:
        raise ValueError("The JapanFold archive or native confidence data could not be read.") from exc
    return structure, row


def _check_confidence(data, metadata, model, residues):
    shapes = dict.fromkeys(("pae", "pde"), (residues, residues))
    if model != "mol1":
        shapes.update(contact_probs=(residues, residues), contact_cutoff_A=())
    if metadata.get("model") != model or metadata.get("n_tokens") != residues:
        raise ValueError("The JapanFold confidence metadata does not match the prediction.")
    with zipfile.ZipFile(io.BytesIO(data)) as inner:
        _zip_members(inner, {f"{name}.npy" for name in shapes}, residues * residues * 24 + 65_536)
        for name, expected_shape in shapes.items():
            filename = name + ".npy"
            with inner.open(filename) as stream:
                version = np.lib.format.read_magic(stream)
                readers = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
                if version not in readers:
                    raise ValueError(f"Unsupported JapanFold {name} array format.")
                shape, _, dtype = readers[version](stream)
                if (shape != expected_shape or dtype.kind != "f" or dtype.itemsize > 8
                        or math.prod(shape) * dtype.itemsize != inner.getinfo(filename).file_size - stream.tell()):
                    raise ValueError(f"Invalid JapanFold {name} array header.")
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        for name, shape in shapes.items():
            value = arrays[name]
            if (value.shape != shape or metadata.get("arrays", {}).get(name, {}).get("shape") != list(shape)
                    or value.dtype.kind != "f" or not np.isfinite(value).all() or (value < 0).any()
                    or (name == "contact_probs" and (value > 1).any())):
                raise ValueError(f"Invalid JapanFold {name} values or shape.")
