"""Install the selected modeling backend apart from the notebook kernel."""

import json
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from . import __version__
from .nanobody_models import COLABFOLD_REV, PORT_VERSION


def prepare(engine, folder, *, acceleration=None):
    root = Path("/content") if Path("/content").is_dir() else Path(folder)
    native = engine == "esmfold2-fast" and acceleration == "cuda"
    backend = f"{engine}-cuda" if native else engine
    env = root / f"appraise-{__version__}-{backend}-py{sys.version_info.major}{sys.version_info.minor}"
    python = env / "bin/python"
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / f"install-{engine}.log"

    def checked(args):
        with log.open("a") as stream:
            proc = subprocess.run(list(map(str, args)), stdout=stream, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f"Setup failed. {log.read_text(errors='replace')[-1500:]}")

    if engine in {"colabfold", "esmfold2-fast"} and not shutil.which("nvidia-smi"):
        raise ValueError(
            "Select a GPU under Runtime → Change runtime type, or choose JapanFold on a CPU runtime."
        )
    if not python.exists():
        if shutil.which("uv"):
            checked(["uv", "venv", "--seed", "--system-site-packages", "--python", sys.executable, env])
        else:
            checked([sys.executable, "-m", "venv", "--system-site-packages", env])
    checked(
        [
            python,
            "-m",
            "pip",
            "install",
            "--quiet",
            "--no-cache-dir",
            "--index-url",
            "https://pypi.org/simple",
            f"appraise[structures]=={__version__}",
        ]
    )
    if engine in {"colabfold", "esmfold2-fast"} and not native:
        constraints = env / "colab-jax.txt"
        constraints.write_text("".join(f"{n}=={version(n)}\n" for n in ("jax", "jaxlib")))
        install = [python, "-m", "pip", "install", "--quiet", "-c", constraints]
        if engine == "colabfold":
            checked(
                install
                + [
                    f"colabfold[alphafold-minus-jax,openmm] @ git+https://github.com/sokrypton/ColabFold.git@{COLABFOLD_REV}"
                ]
            )
            checked(
                [
                    python,
                    "-c",
                    "from colabfold.batch import _tool_path; import shutil; assert all(shutil.which(_tool_path(n)) for n in ('hhsearch','kalign'))",
                ]
            )
        else:
            if sys.version_info < (3, 12):
                raise ValueError("Local ESMFold2 requires a Colab Python 3.12 or newer runtime.")
            checked(
                install
                + [
                    f"alphafold3-colabfold=={PORT_VERSION}",
                    "dm-haiku==0.0.17",
                    "rdkit==2025.9.4",
                    "tokamax==0.0.11",
                    "huggingface_hub",
                    "zstandard",
                ]
            )
        checked([python, "-c", "import jax; assert jax.default_backend() == 'gpu'"])
    probe = "from importlib.metadata import distribution; import json; d=distribution('appraise'); from pymol import cmd; print(json.dumps([d.version, d.read_text('direct_url.json') is None]))"
    actual = json.loads(subprocess.check_output([python, "-c", probe], text=True))
    if actual != [__version__, True]:
        raise RuntimeError("The isolated environment does not contain the expected APPRAISE PyPI release.")
    return python
