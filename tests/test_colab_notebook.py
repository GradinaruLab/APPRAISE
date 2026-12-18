import contextlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from appraise import __version__, colab_runtime, colab_ui


ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "Colab_APPRAISE.ipynb"


def test_readme_opens_the_single_public_notebook():
    url = "https://colab.research.google.com/github/xz-ding/APPRAISE/blob/main/Colab_APPRAISE.ipynb"
    assert f"[Open Colab-APPRAISE]({url})" in (ROOT / "README.md").read_text()
    assert list(ROOT.rglob("Colab_APPRAISE.ipynb")) == [BOOK]


def test_public_entry_opens_empty_form_from_exact_pypi_release(monkeypatch):
    book = json.loads(BOOK.read_text())
    assert len(book["cells"]) == 2
    intro = "".join(book["cells"][0]["source"])
    assert intro.splitlines()[0] == "# APPRAISE ·\u00a0Rank binders by structure modeling"
    for link in (
        "https://www.cell.com/molecular-therapy-family/molecular-therapy/fulltext/S1525-0016(24)00219-3",
        "https://github.com/xz-ding/APPRAISE", "https://github.com/xz-ding/APPRAISE/issues/new",
        "mailto:xding@caltech.edu", "mailto:dingxiaozhe@gmail.com", "https://twitter.com/dingxiaozhe?lang=en",
    ):
        assert "(" + link + ")" in intro
    assert "Xiaozhe Ding" in intro
    code = book["cells"][1]
    assert code["metadata"]["cellView"] == "form" and code["outputs"] == []
    assert "nanobody" not in BOOK.read_text().lower() and "b2ar" not in BOOK.read_text().lower()
    enable = Mock()
    monkeypatch.setitem(
        sys.modules,
        "google.colab",
        SimpleNamespace(output=SimpleNamespace(enable_custom_widget_manager=enable)),
    )
    # The source package can be a release ahead of the launcher during publication.
    # Isolate any kernel reload, and exercise the actual form in both cases.
    with (
        patch.dict(sys.modules),
        patch("IPython.display.display") as display,
        patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0)) as install,
    ):
        namespace = {}
        exec(compile("".join(code["source"]), "public notebook", "exec"), namespace)
    command = install.call_args.args[0]
    assert re.fullmatch(r"appraise\[colab\]==\d+\.\d+\.\d+", command[-1])
    assert "--no-cache-dir" in command and "https://pypi.org/simple" in command
    form = namespace["form"]
    assert not form.receptor.value and not form.binders.value
    assert form.example.value == "" and form.launch.disabled
    assert form.provider in display.call_args.args[0].children and enable.call_count == 1


def test_notebook_loads_pinned_form_in_a_kernel_with_an_older_release():
    code = "".join(json.loads(BOOK.read_text())["cells"][1]["source"])
    prior = SimpleNamespace(__version__="1.6.2")
    google_colab = SimpleNamespace(output=SimpleNamespace(enable_custom_widget_manager=Mock()))
    with (
        patch.dict(sys.modules, {"appraise": prior, "appraise.old_form": prior, "google.colab": google_colab}),
        patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0)),
        patch("IPython.display.display"),
    ):
        namespace = {}
        exec(compile(code, "reconnected notebook", "exec"), namespace)
        assert "appraise.old_form" not in sys.modules
        assert sys.modules["appraise"].__version__ == __version__
        assert namespace["form"].seed.value == 42 and namespace["form"].example.value == ""


def test_cpu_hosted_runtime_installs_scoring_without_folding(tmp_path):
    with (
        patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0)) as calls,
        patch("subprocess.check_output", return_value=json.dumps([__version__, True])),
    ):
        python = colab_runtime.prepare("japanfold", tmp_path)
    args = [str(arg) for call in calls.call_args_list for arg in call.args[0]]
    assert python.name == "python" and f"appraise[structures]=={__version__}" in args
    assert not any("sokrypton" in s or "jax" in s or "alphafold3-colabfold" in s for s in args)


def test_native_setup_skips_the_python_folding_stack(tmp_path, monkeypatch):
    monkeypatch.setattr(colab_runtime.shutil, "which", lambda name: name)
    with (
        patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0)) as calls,
        patch("subprocess.check_output", return_value=json.dumps([__version__, True])),
    ):
        python = colab_runtime.prepare("esmfold2-fast", tmp_path, acceleration="cuda")
    args = [str(arg) for call in calls.call_args_list for arg in call.args[0]]
    assert "cuda" in str(python) and f"appraise[structures]=={__version__}" in args
    assert not any("jax" in arg or "alphafold3-colabfold" in arg for arg in args)


def test_local_gpu_preview_launch_and_resume(monkeypatch, tmp_path, capsys):
    form = colab_ui.RankingForm()
    form.receptor.value = "ACDE"
    form.binders.value = ">Alpha\nMKA\n>Beta\nGGG"
    form.engine.value = "colabfold"
    assert form.acceleration.options == tuple(colab_ui.GPU_IMPLEMENTATIONS["colabfold"])
    form.preview()
    assert form.plan["acceleration"] == "fused" and "fused kernels" in capsys.readouterr().out
    form.engine.value = "esmfold2-fast"
    assert form.acceleration.options == tuple(colab_ui.GPU_IMPLEMENTATIONS["esmfold2-fast"])
    form.preview()
    assert form.plan["acceleration"] is None
    monkeypatch.setattr(colab_ui, "COLAB_PROJECTS", tmp_path)
    monkeypatch.setattr(colab_ui, "_results", lambda *args: None)
    setup = Mock(return_value=sys.executable)
    run = Mock(return_value={"completed_predictions": 2, "completed_measurements": 4})
    monkeypatch.setattr(colab_ui, "prepare", setup)
    monkeypatch.setattr(colab_ui, "run_command", run)
    form.run()
    original = run.call_args.args[1]
    assert original[original.index("--acceleration") + 1] == "standard"
    form.acceleration.value = "fast"
    form.example.value = "b2ar-saved"
    assert form.acceleration.value == "standard" and form.acceleration.layout.display == "none"
    form.example.value = ""
    assert form.acceleration.value == "fast" and form.engine.value == "esmfold2-fast"
    assert form.plan is None and form.launch.disabled
    form.preview()
    assert form.plan["acceleration"] == "cuda" and "6.5 GB" in capsys.readouterr().out
    form.run()
    accelerated = run.call_args.args[1]
    assert accelerated[accelerated.index("--acceleration") + 1] == "fast"
    assert setup.call_args.kwargs["acceleration"] == "cuda"
    folder = Path(accelerated[accelerated.index("--output") + 1])
    assert str(folder) != original[original.index("--output") + 1]
    folder.mkdir(exist_ok=True)
    settings = {"engine": "esmfold2-fast", "protocol": {"acceleration": "cuda"}, "sequences": {"Alpha": "MKA"}}
    (folder / "run_manifest.json").write_text(json.dumps({"settings": settings}))
    form.acceleration.value = "standard"
    form.provider.value = "japanfold"
    assert form.acceleration.layout.display == "none"
    form.saved.value = str(folder)
    form.preview()
    form.run()
    assert run.call_args.args[1] == ["resume", "--run-dir", str(folder)]
    assert setup.call_args.kwargs == {"acceleration": "cuda"}


def test_only_native_local_estimates_use_the_cuda_timing():
    args = dict(binders={"alpha": "AC", "beta": "EK"}, receptor="A" * 550, repeats=5,
                backend="esmfold2-fast", parallel=1, cap="0", quote_hosted=False)
    original = colab_ui.estimates(**args)
    native = colab_ui.estimates(**args, acceleration="cuda")
    assert native["predictions"] == original["predictions"] == 10
    assert 10 / 60 < native["local_hours"][0] < original["local_hours"][0]
    assert native["gpus"][0]["compute_units"][1] < original["gpus"][0]["compute_units"][1]
    assert native["hosted_quote"] is original["hosted_quote"] is None


def test_form_uses_shared_worker_and_resumes_real_run(tmp_path):
    root = tmp_path / "reference"
    first = colab_ui.run_command(
        sys.executable, ["score", "--example", "b2ar-reference", "--output", str(root)], None, lambda _: None
    )
    again = colab_ui.run_command(sys.executable, ["resume", "--run-dir", str(root)], None, lambda _: None)
    assert first["completed_measurements"] == 360
    assert again["run_id"] == first["run_id"] and again["artifacts"] == first["artifacts"]


def test_notebook_reports_charges_even_when_download_validation_fails():
    def worker(command, *, stdout, **kwargs):
        json.dump({"status": "failed", "error": "Invalid archive", "next_action": "Resume.",
                   "japanfold": {"settled_micros": 36009, "reserved_micros": 112667}}, stdout)
        return contextlib.nullcontext(SimpleNamespace(stderr=(), returncode=1))

    with patch("subprocess.Popen", worker), pytest.raises(RuntimeError) as exc:
        colab_ui.run_command(sys.executable, ["resume"], None, lambda _: None)
    assert "Invalid archive" in str(exc.value) and "Resume." in str(exc.value)
    assert "USD 0.036009" in str(exc.value) and "reservations USD 0.112667" in str(exc.value)


def test_colab_secret_transport_error_does_not_expose_provider_details(monkeypatch):
    userdata = SimpleNamespace(
        get=Mock(side_effect=RuntimeError("private diagnostic")),
        SecretNotFoundError=KeyError,
        NotebookAccessError=PermissionError,
    )
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(userdata=userdata))
    monkeypatch.delenv("JAPANFOLD_API_KEY", raising=False)
    with pytest.raises(ValueError, match="same project") as exc:
        colab_ui._key()
    assert "private diagnostic" not in str(exc.value)


def test_hosted_worker_key_only_reaches_child_environment(monkeypatch):
    token = "widget-test-token"
    userdata = SimpleNamespace(
        get=lambda name: token if name == "JAPANFOLD_API_KEY" else None,
        SecretNotFoundError=KeyError,
        NotebookAccessError=PermissionError,
    )
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(userdata=userdata))
    monkeypatch.delenv("JAPANFOLD_API_KEY", raising=False)

    def worker(command, *, stdout, stderr, text, env):
        assert token not in repr(command) and env["JAPANFOLD_API_KEY"] == token
        assert "JAPANFOLD_API_KEY" not in os.environ
        assert "--japanfold-max-spend-usd" in command and "--japanfold-max-parallel-jobs" in command
        json.dump({"status": "complete"}, stdout)
        return contextlib.nullcontext(SimpleNamespace(stderr=(), returncode=0))

    with patch("subprocess.Popen", worker):
        assert (
            colab_ui.run_command(
                sys.executable,
                ["run", "--japanfold-max-spend-usd", ".25", "--japanfold-max-parallel-jobs", "2"],
                colab_ui._key(),
                lambda _: None,
            )["status"]
            == "complete"
        )


def test_public_results_show_exports_and_shortlist(tmp_path, monkeypatch):
    from appraise.runner import RunConfig, run
    from appraise.nanobody import panel
    from ipywidgets import Button, SelectMultiple

    root = tmp_path / "run"
    result = run(RunConfig(example="b2ar-saved", output_dir=root, predictions_per_input=1))
    assert result["status"] == "complete", result
    rendered = []
    collector = lambda *items: rendered.extend(items)
    download = Mock()
    monkeypatch.setitem(
        sys.modules, "google.colab", SimpleNamespace(files=SimpleNamespace(download=download))
    )
    with patch("IPython.display.display", collector):
        colab_ui._results(root, panel()["candidates"])
    (selection,) = [item for item in rendered if isinstance(item, SelectMultiple)]
    (export,) = [
        item
        for item in rendered
        if isinstance(item, Button) and item.description == "Download selected binders"
    ]
    assert export.disabled
    selection.value = ("Nb80",)
    export.click()
    download.assert_called_once_with(str(root / "selected_binders.csv"))
    import csv

    with (root / "selected_binders.csv").open() as stream:
        (selected,) = list(csv.DictReader(stream))
    assert selected["peptide_name"] == "Nb80" and selected["sequence"] == panel()["candidates"]["Nb80"]
