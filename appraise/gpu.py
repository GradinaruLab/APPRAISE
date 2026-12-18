"""Optional local folding accelerators. Preview and import never build or download."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from .panel_inputs import chain_ids


CUDA_REV = "7ce5b8da10208c9011771d6c12215987fa8bc6e8"
CPP_REV = "91d4bfdeab41d32eeb5e4798eeeaf1fad01453e8"
# The CUDA repository uses a separate, pinned submodule for the input reader and weight loader.
_SOURCES = (
    ("colabfold-cuda", CUDA_REV, "dfe287314dc28091b2f0dee25e552b8c3b3d880eab0a39a41672272ffc39e317", "."),
    ("colabfold-cpp", CPP_REV, "db38c53b175fd5fb077456d669db1c9dfcf02993977c8d4c44d5e02408a03b83", "cpp"),
)
CUDA_PROTOCOL = {
    "engine": "ESMFold2-Fast", "acceleration": "cuda", "model": "ef2-fast",
    "implementation": CUDA_REV, "featuriser": CPP_REV,
    "weights_repo": "sokrypton/af3-any-model", "weights_revision": "3c26c53945b62a0ad3d02b2cd9ee2f94560f033d",
    "tower": "esmc", "tower_revision": "6527d516857d9006063536809505951e2c30df9f",
    "weight_storage": "int8", "fp8": False, "recycles": 10, "sampling_steps": 15, "samples_per_seed": 1,
}
LABELS = {"fused": "ColabFold fused kernels (automatic GPU selection)",
          "cuda": "Native CUDA · ESMFold2-Fast 6B (experimental)", None: "Original JAX"}


def implementation(engine, mode):
    if mode not in {"auto", "fast", "standard"}:
        raise ValueError("Choose auto, fast or standard for GPU acceleration.")
    if engine == "colabfold" and mode != "standard":
        return "fused"
    if mode == "fast":
        if engine != "esmfold2-fast":
            raise ValueError("Choose colabfold or esmfold2-fast explicitly to request GPU acceleration.")
        return "cuda"
    return None


def _ef2_build_script(source):
    # The pinned build.sh always compiles two standalone input tools, even for
    # "build.sh ef2". On a two-core T4 VM these compete with nvcc for minutes.
    # Keep the linked standalone.o and the upstream GPU compiler/linker flags.
    start = source.index('\nfbin="$here/cpp/featurise/featurise"')
    link = source.index('\nsobj="$here/cpp/featurise/standalone.o"', start)
    tools = source.index("\nfor name in af3-featurise ", link)
    ports = source.index("\n# (no GPU: the featurisers still build", tools)
    script = source[:start] + source[link:tools] + source[ports:]
    # Avoid colliding with other users' builds via the upstream shared /tmp log.
    return script.replace("/tmp/localfold-cuda-build", '"$here"/build')


def _build(cache, env, log):
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        root = Path(tmp)
        for repo, revision, digest, subdir in _SOURCES:
            archive = root / f"{repo}.tar.gz"
            subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "180", "-o", str(archive),
                            f"https://codeload.github.com/sokrypton/{repo}/tar.gz/{revision}"],
                           check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Source checksum mismatch for {repo}. Refusing to build.")
            (root / subdir).mkdir(exist_ok=True)
            subprocess.run(["tar", "-xzf", str(archive), "--strip-components=1", "-C", str(root / subdir)],
                           check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
        script = root / "build.sh"
        script.write_text(_ef2_build_script(script.read_text()))
        subprocess.run(["bash", "build.sh", "ef2"], cwd=root, env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
        (root / "cf-ef2").replace(cache / "cf-ef2")


def _binary(capability, env, log):
    if (sys.platform != "linux" or not re.fullmatch(r"\d+\.\d", capability)
            or float(capability) < 7.5):
        raise ValueError("Native ESMFold2 requires Linux and an NVIDIA T4 or newer. "
                         "Use standard acceleration in a new project for JAX.")
    cache = Path.home() / ".cache" / "appraise" / CUDA_REV / f"sm_{capability.replace('.', '')}"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    binary = cache / "cf-ef2"
    with (cache / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not binary.is_file():
            missing = [cmd for cmd in ("nvcc", "g++", "bash", "curl", "gzip", "tar") if not shutil.which(cmd)]
            if missing:
                raise ValueError(f"Missing CUDA build tools ({', '.join(missing)}). "
                                 "Install them or choose standard acceleration in a new project.")
            with log.open("a") as stream:
                try:
                    print("Building ESMFold2-Fast for this GPU. First use can take several minutes.",
                          file=sys.stderr, flush=True)
                    _build(cache, env, stream)
                except subprocess.CalledProcessError as exc:
                    raise RuntimeError("Native ESMFold2 setup failed. See run.log or select standard "
                                       "acceleration in a new project.") from exc
    return binary


def _confidence(work, labels, sequences):
    # The summary stores arrays without chain labels. Verify the token order before
    # attaching IDs, including repeated proteins and multi-chain candidates.
    tokens = json.loads((work / "fold_confidences.json").read_text())
    expected = [label for label, seq in zip(labels, sequences) for _ in seq]
    if not isinstance(tokens, dict) or tokens.get("token_chain_ids") != expected:
        raise ValueError("Native ESMFold2 confidence chain order or length does not match the input.")
    path = work / "fold_summary_confidences.json"
    scores = json.loads(path.read_text())

    def valid(value):
        return type(value) in (float, int) and 0 <= value <= 1

    def vector(values):
        return (isinstance(values, list) and len(values) == len(labels)
                and all(v is None or valid(v) for v in values))

    pairs = scores.get("chain_pair_iptm") if isinstance(scores, dict) else None
    if not (isinstance(pairs, list) and len(pairs) == len(labels) and all(map(vector, pairs))
            and all(vector(scores.get(key)) for key in ("chain_ptm", "chain_iptm"))
            and all(valid(scores.get(key)) for key in ("ptm", "iptm"))):
        raise ValueError("Invalid native ESMFold2 multichain confidence.")
    scores["chain_ids"] = labels
    path.write_text(json.dumps(scores, allow_nan=False))
    return path


def predict_cuda(sequences, seed, work, log, capability, checked_command):
    start = time.monotonic()
    env = {k: v for k, v in os.environ.items() if k != "JAPANFOLD_API_KEY"}
    binary = _binary(capability, env, log)
    setup = time.monotonic() - start
    seqs = [chain for role in sequences for chain in role.split(":")]
    labels = chain_ids(len(seqs))
    job = work / "input.json"
    job.write_text(json.dumps({
        "name": "appraise", "dialect": "alphafold3", "version": 1, "modelSeeds": [seed],
        "sequences": [{"protein": {"id": label, "sequence": seq}} for label, seq in zip(labels, seqs)],
    }))
    model = work / "fold.cif"
    # cf-ef2 defaults to a different 600M model. Its pass count includes the initial pass.
    protocol = CUDA_PROTOCOL
    command = [str(binary), f"--job={job}", f"--out={model}", f"--weights-dir={binary.parent.parent / 'weights'}",
               f"--model={protocol['model']}", f"--seed={seed}", f"--passes={protocol['recycles'] + 1}",
               f"--steps={protocol['sampling_steps']}", "--no-fp8"]
    usage = checked_command(command, log, env)
    usage["build_seconds"] = round(setup, 3)
    if not model.is_file() or not model.stat().st_size:
        raise ValueError("Native ESMFold2 did not produce a structure.")
    return model, _confidence(work, labels, seqs), usage
