import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from appraise import gpu, nanobody_models, runner
from appraise.competition_results import native_confidence
from appraise.nanobody import comparison, evaluate, panel, reference_measurements, resource
from appraise.utilities import plot_heatmap, rank_tournament_results


def read(path):
    return json.loads(path.read_text())


def test_reference_cli_and_python_reproduce_published_result(tmp_path, monkeypatch):
    from matplotlib.axes import Axes

    rendered = []
    original_imshow = Axes.imshow

    def inspect_colors(axis, *args, **kwargs):
        image = original_imshow(axis, *args, **kwargs)
        rendered.append(image)
        return image

    monkeypatch.setattr(Axes, "imshow", inspect_colors)
    result = runner.run(runner.RunConfig(example="b2ar-reference", output_dir=tmp_path / "api"))
    assert result["status"] == "complete", result
    assert (result["completed_jobs"], result["completed_predictions"], result["completed_measurements"]) == (36, 180, 360)
    assert result["comparison"]["spearman_rho"] == pytest.approx(31 / 35)
    assert result["comparison"]["meets_ranking_criterion"]
    assert pd.read_csv(tmp_path / "api/ranking.csv").peptide_name.tolist() == panel()["historical_order"]
    image, = rendered
    red, neutral, blue = image.to_rgba(np.array([image.norm.vmin, 0, image.norm.vmax]))[:, :3]
    assert red[0] > red[2] and blue[2] > blue[0]
    assert np.ptp(neutral) < 0.03
    proc = subprocess.run([sys.executable, "-m", "appraise", "score", "--example", "b2ar-reference",
                           "--output", str(tmp_path / "cli")], capture_output=True, text=True, check=True)
    cli = json.loads(proc.stdout)
    assert result["comparison"] == cli["comparison"]
    assert result["artifacts"]["ranking.csv"]["sha256"] == cli["artifacts"]["ranking.csv"]["sha256"]


@pytest.mark.parametrize("vmin,vmax", [(-2, 8), (1, 8)])
def test_legacy_score_matrix_keeps_color_sign_with_manual_bounds(vmin, vmax):
    from matplotlib import pyplot as plt, rc_context

    scores = pd.DataFrame({
        "peptide_name": ["A", "A", "B", "B"],
        "competitor": ["A", "B", "A", "B"],
        "Delta_B": [0.0, 7.0, -2.0, 0.0],
    })
    with rc_context():
        figure, axis = plt.subplots()
        try:
            plot_heatmap(scores, save_figure=False, rank_by_tournament=False, vmin=vmin, vmax=vmax)
            mesh, = axis.collections
            red, neutral, blue = mesh.to_rgba(np.array([-2.0, 0.0, 7.0]))[:, :3]
            assert red[0] > red[2] and blue[2] > blue[0]
            assert np.ptp(neutral) < 0.03
        finally:
            plt.close(figure)


def test_missing_duplicate_and_displaced_perspectives():
    source = reference_measurements()
    names = list(panel()["candidates"])
    for data in (source.iloc[1:], pd.concat([source, source.tail(1)]),
                 source.assign(peptide_seq=source.peptide_seq.str[:-1])):
        with pytest.raises(ValueError):
            evaluate(data, names, 5, self_pairs=True, historical=True)


def test_gate_boundary_and_tied_endpoints():
    names = panel()["experimental_order"]
    ranks = pd.DataFrame({"peptide_name": names, "rank": [1, 3, 4, 2, 5, 6]})
    assert comparison(ranks)["spearman_rho"] == pytest.approx(29 / 35)
    assert comparison(ranks)["meets_ranking_criterion"]
    ranks["rank"] = [1.5, 1.5, 3, 4, 5, 6]
    assert not comparison(ranks)["meets_ranking_criterion"]
    ranks["rank"] = [1, 2, 3, 4, 5.5, 5.5]
    assert not comparison(ranks)["meets_ranking_criterion"]
    ranks["rank"] = [3.5] * 6
    assert comparison(ranks)["spearman_rho"] is None


def test_tie_break_interval_includes_both_ends():
    frame = pd.DataFrame({"peptide_name": list("ABC"), "value": [-2., 0., 2.]})
    rank_tournament_results(frame, "value", tie_threshold=1, points=[3, 2, 0], number_of_repeats=2)
    assert frame["match_points"].tolist() == [0, 2, 3]
    assert frame["match_points_tie_breaker"].tolist() == [2, 2, 2]


def test_partial_saved_run_recovers_by_identity(tmp_path, monkeypatch):
    pytest.importorskip("pymol")
    config = runner.RunConfig(example="b2ar-saved", output_dir=str(tmp_path / "saved"), predictions_per_input=1)
    def interrupt(event):
        if event["stage"] == "measured" and event["completed_predictions"] == 1:
            raise KeyboardInterrupt
    result = runner.run(config, progress=interrupt)
    assert result["status"] == "interrupted", result
    root = Path(config.output_dir)
    first_file = next(root.glob("models/*/*/*.pdb"))
    first_mtime = first_file.stat().st_mtime_ns
    first_measure = first_file.with_name("measurements.csv")
    measurement_time = first_measure.stat().st_mtime_ns
    resumed = runner.resume(root)
    assert resumed["status"] == "complete", resumed
    assert (resumed["completed_jobs"], resumed["completed_predictions"], resumed["completed_measurements"]) == (2, 2, 4)
    assert first_file.stat().st_mtime_ns == first_mtime
    assert first_measure.stat().st_mtime_ns == measurement_time
    rows = pd.read_csv(root / "measurements.csv")
    assert rows["peptide_seq"].str.len().eq(120).all()
    assert not rows.duplicated(["model_name", "peptide_chain"]).any()
    _, grid, ranking = evaluate(rows, ["Nb6B9", "Nb80"], 1, self_pairs=False)
    assert np.isnan(np.diag(grid)).all()
    assert ranking["win_fraction"].between(0, 1).all()
    before = (root / "result.json").read_bytes()
    wrong = runner.run(runner.RunConfig(example="b2ar-reference", output_dir=str(root)))
    assert wrong["failure_code"] == "config_mismatch" and (root / "result.json").read_bytes() == before
    first_measure.write_text("corrupt")
    assert runner.resume(root)["status"] == "complete"
    assert first_file.stat().st_mtime_ns == first_mtime
    assert pd.read_csv(first_measure).shape[0] == 2
    manifest_path = root / "run_manifest.json"
    manifest = read(manifest_path)
    manifest["samples"]["b2AR_and_Nb6B9_vs_Nb80/1"]["observed_chains"] = ["C", "C", "D"]
    manifest_path.write_text(json.dumps(manifest))
    assert runner.resume(root)["status"] == "complete"
    assert read(manifest_path)["samples"]["b2AR_and_Nb6B9_vs_Nb80/1"]["observed_chains"] == ["B", "C", "D"]
    assert first_file.stat().st_mtime_ns == first_mtime
    second_file = next(p for p in root.glob("models/*/*/*.pdb") if p != first_file)
    second_mtime = second_file.stat().st_mtime_ns
    first_file.write_text("broken PDB")
    assert runner.resume(root)["status"] == "complete"
    assert first_file.stat().st_size > 100000 and second_file.stat().st_mtime_ns == second_mtime
    assert (root / "ranking.csv").read_bytes() and (root / "heatmap.png").read_bytes().startswith(b"\x89PNG")


def test_chain_identity_in_pdb_and_mmcif(tmp_path):
    cmd = pytest.importorskip("pymol").cmd
    from appraise.nanobody_structure import identify_chains
    source_name = next(iter(panel()["structures"]))
    pdb = tmp_path / source_name
    pdb.write_bytes(gzip.decompress(resource(source_name + ".gz").read_bytes()))
    cmd.reinitialize()
    assert identify_chains(cmd, pdb, "Nb80", "Nb6B9", ["B", "C", "D"]) == ["C", "B", "D"]
    cif = tmp_path / "three_chains.cif"
    cmd.save(str(cif), "inspection")
    cmd.reinitialize()
    assert identify_chains(cmd, cif, "Nb6B9", "Nb80", []) == ["B", "C", "D"]
    cmd.reinitialize()
    with pytest.raises(ValueError, match="Identical"):
        identify_chains(cmd, pdb, "Nb80", "Nb80", [])
    cmd.reinitialize()


def test_unqualified_default_and_missing_gpu_return_actionable_status(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "runtime", lambda: {"gpu": None, "packages": {}})
    result = runner.run(runner.RunConfig(output_dir=str(tmp_path / "auto")))
    assert result["failure_code"] == "unqualified_configuration"
    assert result["expected_predictions"] == 10 and result["completed_predictions"] == 0
    result = runner.run(runner.RunConfig(output_dir=str(tmp_path / "fresh"), engine="esmfold2-fast"))
    assert result["status"] == "blocked" and result["failure_code"] in {"gpu_unavailable", "pymol_missing"}
    assert "resume" in result["next_action"]
    invalid = subprocess.run([sys.executable, "-m", "appraise", "score", "--predictions-per-input", "0",
                              "--output", str(tmp_path / "invalid")], capture_output=True, text=True)
    assert invalid.returncode == 1 and json.loads(invalid.stdout)["failure_code"] == "configuration_error"


def test_auto_selects_and_pins_t4_fallback_on_resume(tmp_path, monkeypatch):
    pytest.importorskip("pymol")
    hardware = {"colab_release": "test-image", "gpu": {"name": "Tesla T4", "memory.free": "[N/A]"}, "packages": {}}
    monkeypatch.setattr(runner, "runtime", lambda: hardware)
    config = runner.RunConfig(output_dir=tmp_path / "fallback")
    assert runner.preflight(config)["settings"]["engine"] == "auto"
    hardware["gpu"]["memory.free"] = "4095"
    blocked = runner.run(config)
    assert blocked["failure_code"] == "unqualified_configuration"

    hardware["gpu"]["memory.free"] = "4096"
    assert runner.preflight(config)["settings"]["protocol"] == nanobody_models.PROTOCOLS["colabfold"]
    events = []
    resolved = runner.resume(config.output_dir, progress=events.append)
    assert resolved["run_id"] == blocked["run_id"]
    assert resolved["selected_engine"] == "colabfold" and resolved["failure_code"] == "engine_missing"
    assert events[0]["stage"] == "preflight" and "fallback" in events[0]["selection_reason"]

    hardware["gpu"] = None
    later = runner.resume(config.output_dir)
    assert later["run_id"] == blocked["run_id"]
    assert later["selected_engine"] == "colabfold" and later["failure_code"] == "gpu_unavailable"


def test_cli_keeps_library_diagnostics_out_of_result_json(monkeypatch, capsys):
    from appraise import __main__

    def noisy_run(config, progress):
        print("Fetched chemical component tables")
        return {"status": "complete"}

    monkeypatch.setattr(__main__, "run", noisy_run)
    assert __main__.main(["run", "--output", "unused"]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == {"status": "complete"}
    assert "Fetched chemical component tables" in output.err


def test_inference_records_host_oom_after_sigkill(tmp_path, monkeypatch):
    import signal

    class Monitor:
        def terminate(self):
            pass

        def wait(self, timeout):
            pass

    def kill(command, stdout, stderr, check, env):
        assert env["PYTHONUNBUFFERED"] == "1"
        stdout.write("Loading the ESM-C tower\n")
        stdout.flush()
        raise subprocess.CalledProcessError(-signal.SIGKILL, command)

    events = iter([3, 4])
    monkeypatch.setattr(nanobody_models, "_host_oom_kills", lambda: next(events))
    monkeypatch.setattr(nanobody_models.subprocess, "Popen", lambda *args, **kwargs: Monitor())
    monkeypatch.setattr(nanobody_models.subprocess, "run", kill)
    with pytest.raises(MemoryError, match="host out-of-memory.*ESM-C tower"):
        nanobody_models._checked_command(["python", "-m", "model"], tmp_path / "model.log")


def test_csv_exact_panel_and_freeze_sample_counts(tmp_path):
    path = tmp_path / "panel.csv"
    spec = panel()
    names = ["Nb80", "Nb6B9", "Nb6A9"]
    table = pd.DataFrame([(n, spec["candidates"][n]) for n in names], columns=["peptide_name", "peptide_seq"])
    table.to_csv(path, index=False)
    cfg = runner.RunConfig(example="b2ar-panel", candidates_csv=str(path), engine="esmfold2-fast", seed=17)
    pre = runner.preflight(cfg)
    assert pre["expected_jobs"] == 6 and pre["expected_predictions"] == 30
    samples = [runner._sample_inputs("job", names[:2], pre["settings"], i) for i in range(5)]
    assert [m["seed"] for m in samples] == list(range(17, 22))
    assert {m["sample_index"] for m in samples} == {0}
    table.loc[0, "peptide_seq"] = spec["candidates"]["Nb6B9"]
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="mismatch"):
        runner.preflight(cfg)


@pytest.mark.parametrize("engine,acceleration", [("colabfold", None), ("colabfold", "fused"), ("esmfold2-fast", None)])
def test_backend_requests_one_identifiable_sample_on_resume(tmp_path, monkeypatch, engine, acceleration):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
    monkeypatch.setattr(nanobody_models.metadata, "version", lambda name: "1.6.3" if name == "colabfold" else "3.1.20")
    monkeypatch.setattr(nanobody_models, "runtime", lambda: {"gpu": {"compute_cap": "7.5"}})
    monkeypatch.setattr(nanobody_models, "_ported_files", lambda path: tmp_path / "entry.py")
    job = "b2AR_and_Nb80_vs_Nb80"
    work = tmp_path / "work"
    def fake_command(cmd, log, env=None):
        if engine == "colabfold":
            assert cmd[cmd.index("--model-type") + 1] == "alphafold2_multimer_v2"
            assert "--templates" in cmd and cmd[cmd.index("--num-recycle") + 1] == "3"
            assert "--calc-extra-ptm" in cmd and cmd[cmd.index("--msa-mode") + 1] == "mmseqs2_uniref_env"
            assert ("--use-fast-kernels" in cmd) == (acceleration == "fused")
            if acceleration:
                assert cmd[cmd.index("--kernel-backend") + 1] == "auto"
                assert Path(env["JAX_COMPILATION_CACHE_DIR"]).is_dir()
            assert cmd[cmd.index("--model-order") + 1] == "4"
            assert cmd[cmd.index("--random-seed") + 1] == "17"
            assert cmd[cmd.index("--num-models") + 1] == cmd[cmd.index("--num-seeds") + 1] == "1"
            folder = work / "output"
            model = job + "_unrelaxed_rank_001_alphafold2_multimer_v2_model_4_seed_017.pdb"
            conf = job + "_scores_rank_001_alphafold2_multimer_v2_model_4_seed_017.json"
        else:
            request = read(work / "input.json")
            assert request["modelSeeds"] == [20]
            assert [p["protein"]["id"] for p in request["sequences"]] == [["A", "B"], "C"]
            assert "--use_esm_embeddings" in cmd and "--num_diffusion_samples=1" in cmd
            folder = work / "output" / job.lower() / "seed-20_sample-0"
            model, conf = "native_model.cif", "native_summary_confidences.json"
        folder.mkdir(parents=True)
        (folder / model).write_text("format fixture")
        (folder / conf).write_text(json.dumps({"iptm": 0.5}))
        return {"elapsed_seconds": 1}
    monkeypatch.setattr(nanobody_models, "_checked_command", fake_command)
    model, conf, usage = nanobody_models.predict(engine, job, ["Nb80", "Nb80"], 3, 17, work, tmp_path / "log",
                                                acceleration=acceleration)
    assert model.is_file() and read(conf)["iptm"] == 0.5 and usage["elapsed_seconds"] == 1


def test_colabfold_reuses_only_matching_alignment_and_template_features(monkeypatch, tmp_path):
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", "custom-cache")
    monkeypatch.setattr(nanobody_models.metadata, "version", lambda name: "1.6.3")
    preparations = []
    def checked(cmd, log, env):
        assert env["JAX_COMPILATION_CACHE_DIR"] == "custom-cache"
        fasta, out = Path(cmd[3]), Path(cmd[4])
        out.mkdir(exist_ok=True)
        generated = out / "test.pickle"
        if "--msa-only" in cmd:
            assert "--templates" in cmd
            preparations.append(fasta.read_bytes())
            generated.write_bytes(preparations[-1])
        else:
            assert generated.read_bytes() == fasta.read_bytes()
            index = cmd[cmd.index("--model-order") + 1]
            (out / f"test_unrelaxed_rank_001_multimer_v2_model_{index}_seed_042.pdb").write_text("fixture")
            (out / "test_scores_rank_001.json").write_text('{"iptm":0.6}')
        return {"elapsed_seconds": 1}
    monkeypatch.setattr(nanobody_models, "_checked_command", checked)
    cache = {}
    for i, seqs in enumerate([["AA", "CC"], ["AA", "CC"], ["CC", "AA"]]):
        _, _, usage = nanobody_models.predict("colabfold", "test", [], i, 42, tmp_path / str(i),
                                              tmp_path / "log", sequences=seqs, acceleration="fused",
                                              alignment_cache=cache)
        assert usage["alignment_reused"] == (i == 1)
    assert len(preparations) == 2


def test_implementation_identity_and_legacy_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "runtime", lambda: {"gpu": None, "packages": {}})
    def protocol(engine, mode):
        return runner.preflight(runner.RunConfig(engine=engine, acceleration=mode))["settings"]["protocol"]
    assert protocol("colabfold", "auto") == dict(nanobody_models.PROTOCOLS["colabfold"],
                                                acceleration="fused", kernel_backend="auto")
    assert protocol("esmfold2-fast", "auto") == nanobody_models.PROTOCOLS["esmfold2-fast"]
    assert protocol("esmfold2-fast", "fast") == gpu.CUDA_PROTOCOL
    with pytest.raises(ValueError, match="explicitly"):
        protocol("japanfold", "fast")
    with pytest.raises(ValueError, match="acceleration"):
        protocol("colabfold", "unknown")
    assert not list(tmp_path.iterdir())  # Preview is offline.
    pytest.importorskip("pymol")
    root = tmp_path / "legacy"
    old = runner.run(runner.RunConfig(engine="colabfold", acceleration="standard", output_dir=root))
    assert old["failure_code"] == "gpu_unavailable"
    path = root / "run_manifest.json"
    manifest = read(path)
    del manifest["config"]["acceleration"]
    path.write_text(json.dumps(manifest))
    assert runner.resume(root)["run_id"] == old["run_id"]
    assert read(path)["settings"]["protocol"] == nanobody_models.PROTOCOLS["colabfold"]
    changed = runner.run(runner.RunConfig(engine="colabfold", output_dir=root))
    assert changed["failure_code"] == "config_mismatch"


def test_native_esmfold2_contract_and_confidence(tmp_path, monkeypatch):
    monkeypatch.setenv("JAPANFOLD_API_KEY", "private")
    monkeypatch.setattr(nanobody_models, "runtime", lambda: {"gpu": {"compute_cap": "7.5"}})
    monkeypatch.setattr(gpu, "_binary", lambda *a: tmp_path / "bin/cf-ef2")
    work = tmp_path / "work"
    expected = ["AA", "C", "AA", "GG"]
    labels = list("ABCD")
    def execute(command, log, env):
        assert "JAPANFOLD_API_KEY" not in env
        assert {"--model=ef2-fast", "--seed=45", "--passes=11", "--steps=15", "--no-fp8"} <= set(command)
        job = read(work / "input.json")
        assert job["modelSeeds"] == [45]
        assert [s["protein"] for s in job["sequences"]] == [
            {"id": k, "sequence": v} for k, v in zip(labels, expected)]
        (work / "fold.cif").write_text("fixture")
        (work / "fold_confidences.json").write_text(json.dumps({"token_chain_ids": list("AABCCDD")}))
        data = {"ptm": .7, "iptm": .6, "chain_ptm": [.8, .7, .6, .5], "chain_iptm": [.2, .3, .4, .5],
                "chain_pair_iptm": [[None if i == j else .1 for i in labels] for j in labels]}
        (work / "fold_summary_confidences.json").write_text(json.dumps(data))
        return {"elapsed_seconds": 1}
    monkeypatch.setattr(nanobody_models, "_checked_command", execute)
    model, conf, usage = nanobody_models.predict(
        "esmfold2-fast", "fixture", ["a", "b"], 3, 42, work, tmp_path / "log",
        sequences=["AA:C", "AA", "GG"], acceleration="cuda")
    assert model.name == "fold.cif" and usage["elapsed_seconds"] == 1
    ptm, iptm, pairs = native_confidence(read(conf), labels)
    assert (ptm["B"], iptm["C"], pairs["B", "D"]) == (.7, .4, .1)
    valid = read(conf)
    for key, invalid in [("ptm", True), ("iptm", 1.1), ("chain_ptm", []), ("chain_pair_iptm", [[]])]:
        conf.write_text(json.dumps(dict(valid, **{key: invalid})))
        with pytest.raises(ValueError, match="confidence"):
            gpu._confidence(work, labels, expected)
    (work / "fold_confidences.json").write_text(json.dumps({"token_chain_ids": list("BAACCDD")}))
    with pytest.raises(ValueError, match="chain order"):
        gpu._confidence(work, labels, expected)


def test_cuda_setup_checks_hardware_and_archive_before_build(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("HOME", str(tmp_path))
    log = tmp_path / "run.log"
    with pytest.raises(ValueError, match="T4"):
        gpu._binary("7.0", {}, log)
    monkeypatch.setattr(gpu.shutil, "which", lambda cmd: None if cmd == "nvcc" else cmd)
    with pytest.raises(ValueError, match="nvcc"):
        gpu._binary("7.5", {}, log)
    monkeypatch.setattr(gpu.shutil, "which", lambda cmd: cmd)
    def corrupt(command, **kw):
        assert command[0] == "curl"
        Path(command[command.index("-o") + 1]).write_bytes(b"untrusted archive")
    monkeypatch.setattr(subprocess, "run", corrupt)
    with pytest.raises(ValueError, match="checksum"):
        gpu._binary("7.5", {}, log)
    assert not list(tmp_path.rglob("cf-ef2"))


def test_custom_saved_panel_scores_resumes_and_records_exact_inputs(tmp_path):
    pytest.importorskip("pymol")
    from csv import writer

    spec = panel()
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    paths = {}
    for left, right, published_left, published_right in (
        ("01", "Beta", "Nb6B9", "Nb80"), ("Beta", "01", "Nb80", "Nb6B9"),
    ):
        original = next(name for name in spec["structures"] if name.startswith(f"b2AR_and_{published_left}_vs_{published_right}_"))
        target = source_dir / f"receptor-example_and_{left}_vs_{right}_unrelaxed_model_1.pdb"
        target.write_bytes(gzip.decompress(resource(original + ".gz").read_bytes()))
        paths[left] = target
    (source_dir / "notes.txt").write_text("Unrelated file")
    csv_path = tmp_path / "candidates.csv"
    with csv_path.open("w", newline="") as stream:
        writer(stream).writerows([["peptide_name", "peptide_seq"],
                                 ["01", spec["candidates"]["Nb6B9"]], ["Beta", spec["candidates"]["Nb80"]]])
    receptor = tmp_path / "construct.csv"
    with receptor.open("w", encoding="utf-8-sig", newline="") as stream:
        writer(stream).writerows([
            ["Receptor name", "Sequence used for modeling", "Anchor site", "Dmax (Å) (HullRad measurement)",
             "Axial ratio * (HullRad measurement)", "Rminor (Å)"],
            ["receptor example", spec["receptor"]["sequence"], "N-terminus", 93.8, 2.23, 21.0],
        ])
    directory = tmp_path / "run"
    cmd = [sys.executable, "-m", "appraise", "score", "--example", "custom",
           "--candidates-csv", str(csv_path), "--receptor-csv", str(receptor), "--structures", str(source_dir),
           "--predictions-per-input", "1", "--output", str(directory)]
    missing_confidence = subprocess.run(cmd + ["--preview"], capture_output=True, text=True)
    assert missing_confidence.returncode == 1 and "pLDDT" in json.loads(missing_confidence.stdout)["error"]
    command = cmd + ["--confidence", "plddt-100", "--model-source", "AlphaFold2-multimer", "--structure-chains", "B,C,D"]
    preview = subprocess.run(command + ["--preview"], capture_output=True, text=True, check=True)
    assert json.loads(preview.stdout)["expected_predictions"] == 2
    response = subprocess.run(command, capture_output=True, text=True)
    assert response.returncode == 0, response.stdout + response.stderr
    result = json.loads(response.stdout)
    assert result["selected_engine"] == "structures" and result["completed_measurements"] == 4
    assert pd.read_csv(directory / "ranking.csv").peptide_name.tolist() == ["01", "Beta"]
    manifest = read(directory / "run_manifest.json")
    assert manifest["settings"]["protocol"]["source"] == "AlphaFold2-multimer"
    assert manifest["settings"]["receptor"]["anchor"] == "N-term"
    assert manifest["settings"]["receptor"]["rminor_angstrom"] == 21.0
    assert all(entry["observed_chains"] == ["B", "C", "D"] for entry in manifest["samples"].values())
    original_bytes = paths["01"].read_bytes()
    paths["01"].write_bytes(b"changed")
    reused = runner.resume(directory)
    assert reused["status"] == "complete" and reused["run_id"] == result["run_id"]
    assert reused["artifacts"] == result["artifacts"]
    retained = directory / manifest["samples"]["receptor-example_and_01_vs_Beta/1"]["structure"]
    retained.write_text("unexpected change")
    assert runner.resume(directory)["status"] == "failed"
    paths["01"].write_bytes(original_bytes)
    assert runner.resume(directory)["status"] == "complete"


def test_custom_preflight_uses_exact_construct_and_established_engine_policy(tmp_path, monkeypatch):
    from csv import writer

    spec = panel()
    hardware = {"colab_release": "test-image", "gpu": {"name": "Tesla T4", "memory.free": "15100"}, "packages": {}}
    monkeypatch.setattr(runner, "runtime", lambda: hardware)
    candidates = tmp_path / "panel.csv"
    candidates.write_text("peptide_name,peptide_seq\nChignolin,GYDPETGTWG\nTC5b,NLYIQWLKDGGPSSGRPPPS\n")
    receptor = tmp_path / "receptor.csv"
    def write_receptor(sequence):
        with receptor.open("w", newline="") as stream:
            writer(stream).writerows([["receptor_name", "receptor_seq"], ["b2AR", sequence]])
    write_receptor(spec["receptor"]["sequence"])
    config = runner.RunConfig(example="custom", candidates_csv=candidates, receptor_csv=receptor, predictions_per_input=1)
    preview = runner.preflight(config)
    assert preview["settings"]["engine"] == "auto"
    assert preview["max_complex_residues"] == 344
    assert preview["expected_predictions"] == 2
    assert preview["settings"]["receptor"] == spec["receptor"]
    write_receptor(spec["receptor"]["sequence"][:-1])
    settings = runner.preflight(config)["settings"]["receptor"]
    assert settings["scoring_mode"] == "soluble" and settings["anchor"] == "unanchored"
    assert settings["rminor_angstrom"] is None
