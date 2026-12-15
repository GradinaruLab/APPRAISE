import gzip
import json
import sys

import pandas as pd
import pytest

from appraise import colab_ui, japanfold
from appraise.competition_results import native_confidence
from appraise.compute_preview import estimates
from appraise.nanobody import evaluate, panel, reference_measurements, resource
from appraise.panel_inputs import sequences_from_text
from appraise.receptor_geometry import monomer_dimensions
from appraise.runner import RunConfig, resume, run
from appraise.score_calculation import calculate_scores


def test_sequence_inputs_and_advanced_chains():
    assert sequences_from_text(" AcD\n E ", receptor=True) == {"Receptor": "ACDE"}
    assert sequences_from_text(">First\nACD\nEF\n>Second\nMQS") == {"First": "ACDEF", "Second": "MQS"}
    assert sequences_from_text("name,sequence\n01,acde\nNA,mqs") == {"01": "ACDE", "NA": "MQS"}
    with pytest.raises(ValueError, match="Duplicate"):
        sequences_from_text(">one\nACD\n>ONE\nMMD")
    with pytest.raises(ValueError, match="Advanced"):
        sequences_from_text(">Complex\nAC:DE")
    assert sequences_from_text(">Complex\nAC:DE", multichain=True) == {"Complex": "AC:DE"}
    for invalid in (">", ">x\nAX", ">x\nACD\n>"):
        with pytest.raises(ValueError):
            sequences_from_text(invalid)


@pytest.mark.parametrize("n,comparisons,models", [
    (1, 0, 5), (10, 45, 450), (11, 55, 550), (50, 1225, 12250), (51, 1275, 12750),
])
def test_preview_counts_rates_and_provider(n, comparisons, models, monkeypatch):
    def quote(client, model, length, count, parallel, cap):
        assert length == (12 if n == 1 else 15) and count == models
        return dict(
            estimated_total_usd=count * 0.002,
            reserve_micros_per_job=100_000,
            rate_usd_per_processor_hour=0.26,
            cap_micros=cap,
        )

    monkeypatch.setattr(japanfold, "quote", quote)
    plan = estimates(
        {str(i): "A:CD" for i in range(n)},
        "ACDEFGHIK",
        5,
        backend="colabfold",
        parallel=5,
        cap=".25",
        quote_client=object(),
    )
    assert (plan["comparisons"], plan["predictions"], plan["effective_parallel"]) == (comparisons, models, 2)
    assert plan["hosted_hours"][1] > plan["hosted_hours"][0] > 0
    for row in plan["gpus"]:
        assert row["compute_units"][1] == pytest.approx(row["hours"][1] * row["cu_per_hour"])


def test_first_run_advice_does_not_limit_the_input_panel(capsys):
    form = colab_ui.RankingForm()
    form.receptor.value = "ACDE"
    form.binders.value = "\n".join(f">binder{i}\n{'A' * i}CD" for i in range(51))
    form.engine.value = "colabfold"
    form.preview()
    assert len(form.plan["binders"]) == 51 and not form.launch.disabled
    assert "12,750 models" in capsys.readouterr().out


def test_native_sidecars_keep_chain_and_pair_confidence_separate():
    ids = list("ABC")
    hosted = {
        "chains_ptm": {"B": 0.6},
        "pair_chains_iptm": {"B": {"C": 0.7}, "C": {"B": 0.2}},
        "ptm": 0.8,
        "iptm": 0.9,
    }
    assert native_confidence(hosted, ids) == ({"B": 0.6}, {}, {("B", "C"): 0.7, ("C", "B"): 0.2})
    local = {
        "chain_ids": ["C", "C", "A", "B"],
        "chain_ptm": [0.8, 0.5, 0.4],
        "chain_iptm": [0.9, 0.6, 0.5],
        "chain_pair_iptm": [[1, 0.4, 0.8], [0.1, 1, 0.2], [0.3, 0.4, 1]],
    }
    ptm, iptm, pairs = native_confidence(local, ids)
    assert (ptm["C"], iptm["C"], pairs["C", "A"], pairs["A", "C"]) == (0.8, 0.9, 0.4, 0.1)
    ptm, iptm, pairs = native_confidence({"per_chain_ptm": {"A": 0.8}, "pairwise_iptm": {"A-B": 0.5}}, ids)
    assert (ptm, iptm, pairs) == ({"A": 0.8}, {}, {("A", "B"): 0.5, ("B", "A"): 0.5})


def test_hullrad_matches_v81_on_the_same_receptor_and_checks_the_construct():
    import io
    from Bio.PDB import MMCIFIO, PDBParser

    template = "b2AR_and_Nb6B9_vs_Nb80_unrelaxed_rank_1_model_1.pdb.gz"
    pdb = gzip.decompress(resource(template).read_bytes())
    monomer = b"".join(line for line in pdb.splitlines(keepends=True) if line.startswith(b"ATOM") and line[21:22] == b"D")
    sequence = panel()["receptor"]["sequence"]
    # Reference values measured with Fleming's HullRadV8.1.py on chain D of this structure.
    values = monomer_dimensions(monomer, sequence)
    assert values["dmax_angstrom"] == pytest.approx(93.3908534)
    assert values["axial_ratio"] == pytest.approx(2.1775883)
    assert values["rminor_angstrom"] == pytest.approx(21.4436433)
    writer = MMCIFIO()
    writer.set_structure(PDBParser(QUIET=True).get_structure("receptor", io.StringIO(monomer.decode())))
    buf = io.StringIO()
    writer.save(buf)
    assert monomer_dimensions(buf.getvalue().encode(), sequence) == pytest.approx(values)
    with pytest.raises(ValueError, match="complete input receptor"):
        monomer_dimensions(monomer, sequence[1:])
    with pytest.raises(ValueError, match="receptor-only"):
        monomer_dimensions(pdb, sequence)


def test_visible_required_models_and_contextual_options(monkeypatch, capsys):
    form = colab_ui.RankingForm()
    assert [key for _, key in form.provider.options] == ["japanfold", "colab"]
    assert form.provider.value == "colab" and form.engine.layout.display == ""
    assert form.checkpoint.layout.display == "none" and form.hosted.layout.display == "none"
    assert all(word in form.gpu_help.value for word in ("Change runtime type", "T4", "L4", "A100"))
    children = form.advanced.children[1].children
    assert form.engine not in children and form.checkpoint not in children
    assert form.engine.description == "Colab prediction model"
    assert form.checkpoint.description == "JapanFold prediction model"
    form.provider.value = "japanfold"
    assert form.checkpoint.layout.display == "" and form.engine.layout.display == "none"
    assert form.gpu_help.layout.display == "none"
    form.receptor.value, form.binders.value = "MACD", ">One\nMKN\n>Two\nAAA"
    form.preview()
    assert form.plan is None and "Choose a prediction model" in capsys.readouterr().out
    form.anchor.value = "residue"
    assert form.scoring.value == "membrane" and form.anchor_residue.layout.display == ""
    form.anchor_residue.value = 5
    with pytest.raises(ValueError, match="residue number"):
        form.inputs()
    form.anchor.value = ""
    assert form.anchor_residue.layout.display == "none" and form.scoring.value == "soluble"
    assert "anchor_site" not in form.inputs()[0]
    form.scoring.value = "angle"
    assert form.anchor_help.layout.display == "" and form.dimensions.layout.display == "none"
    form.anchor.value = "C-term"
    assert form.anchor_help.layout.display == "none" and form.inputs()[0]["anchor_site"] == "C-term"
    form.scoring.value = "soluble"
    form.imported.value = True
    assert all(widget.layout.display == "none" for widget in
               (form.provider, form.engine, form.checkpoint, form.hosted, form.gpu_help, form.seed))
    form.imported.value = False
    form.saved.value = "/content/old"
    assert form.provider.layout.display == form.scoring.layout.display == form.repeats.layout.display == "none"
    form.saved.value = ""
    monkeypatch.setattr(japanfold, "Client", lambda: object())

    def quote(client, model, residues, predictions, parallel, cap):
        return dict(estimated_total_usd=0.01, reserve_micros_per_job=100_000, cap_micros=cap,
                    rate_usd_per_processor_hour=0.26)

    monkeypatch.setattr(japanfold, "quote", quote)
    for model, label in [("opendde-v2", "OpenDDE v2"), ("mol1", "Mol-1")]:
        form.checkpoint.value = model
        form.cap.value = "0"
        form.preview()
        assert form.launch.disabled
        form.cap.value = "0.25"
        form.preview()
        output = capsys.readouterr().out
        assert label in output and "Paid Colab estimates" not in output
        assert form.plan["engine"] == "japanfold" and not form.launch.disabled


@pytest.mark.parametrize("single,split,mode", [
    (True, False, "soluble"), (False, True, "soluble"), (False, False, "angle"), (False, False, "membrane"),
])
def test_real_saved_models_from_sequence_inputs(tmp_path, single, split, mode):
    pytest.importorskip("pymol")
    spec = panel()
    names = ["Nb6B9"] if single else ["Nb6B9", "Nb80"]
    receptor = tmp_path / "receptor.csv"
    binders = tmp_path / "binders.csv"
    seq = spec["receptor"]["sequence"]
    receptor_row = dict(receptor_name="Construct", receptor_seq=seq, scoring_mode=mode)
    if mode in {"angle", "membrane"}:
        receptor_row["anchor_site"] = "N-term"
    if mode == "membrane":
        receptor_row["dimension_source"] = "hullrad"
    colab_ui._write_csv(receptor, [receptor_row])
    sequences = {name: spec["candidates"][name] for name in names}
    if split:
        candidate = sequences["Nb6B9"]
        sequences["Nb6B9"] = candidate[:60] + ":" + candidate[60:]
    colab_ui._write_csv(binders, [dict(peptide_name=n, peptide_seq=s) for n, s in sequences.items()])
    source = tmp_path / "structures"
    source.mkdir()
    orders = [("Nb6B9", "Nb80")] if single else [("Nb6B9", "Nb80"), ("Nb80", "Nb6B9")]
    for left, right in orders:
        job = f"Construct_and_{left}" if single else f"Construct_and_{left}_vs_{right}"
        target = source / (job + "_unrelaxed_model_1.pdb")
        template = f"b2AR_and_{left}_vs_{right}_unrelaxed_rank_1_model_1.pdb.gz"
        atoms = []
        for line in gzip.decompress(resource(template).read_bytes()).decode().splitlines():
            if not line.startswith("ATOM") or (single and line[21] == "C"):
                continue
            if split and line[21] == ("B" if left == "Nb6B9" else "C") and int(line[22:26]) > 60:
                line = line[:21] + "E" + line[22:]
            atoms.append(line)
        target.write_text("\n".join([*atoms, "END", ""]))
        ids = sorted({line[21] for line in atoms})
        sidecar = dict(
            chains_ptm={c: 0.7 for c in ids},
            pair_chains_iptm={c: {d: 0.6 for d in ids if c != d} for c in ids},
            ptm=0.8,
            iptm=0.9,
        )
        target.with_suffix(".confidence.json").write_text(json.dumps(sidecar))
    folder = tmp_path / "rank"
    result = run(
        RunConfig(
            example="custom",
            engine="structures",
            candidates_csv=binders,
            receptor_csv=receptor,
            structures_dir=source,
            confidence="plddt-100",
            model_source="AF2",
            predictions_per_input=1,
            output_dir=folder,
        )
    )
    assert result["status"] == "complete", result
    assert resume(folder)["artifacts"] == result["artifacts"]
    if mode == "membrane":
        measurements = pd.read_csv(folder / "measurements.csv")
        best = measurements.loc[measurements.receptor_mean_plddt.idxmax()]
        assert result["receptor_dimensions"]["source_model"] == best.model_name
        assert measurements.receptor_Rminor.nunique() == 1
        assert measurements.receptor_Rminor.iloc[0] == pytest.approx(best.hullrad_rminor_angstrom)
        assert best.hullrad_rminor_angstrom == pytest.approx(best.hullrad_dmax_angstrom / best.hullrad_axial_ratio / 2)
    if mode == "angle":
        assert pd.read_csv(folder / "receptor.csv").anchor_site.tolist() == ["N-term"]
    ranks = pd.read_csv(folder / "ranking.csv")
    detail = pd.read_csv(folder / "competition_results.csv")
    stats = pd.read_csv(folder / "confidence_summary.csv")
    overall = pd.read_csv(folder / "model_confidence_summary.csv").set_index("metric")
    assert overall.eligible_models.eq(0 if single else 2).all()
    if not single:
        assert overall.loc["complex_ptm", "mean"] == pytest.approx(0.8)
    assert len(detail) == (2 if single else 8 if split else 6) and detail.mean_plddt.between(0, 100).all()
    assert detail.chain_iptm.isna().all() and (detail.chain_ptm == 0.7).all()
    assert detail[detail.role != "receptor"].binder_receptor_iptm.eq(0.6).all()
    if single:
        assert ranks["rank"].isna().all() and ranks.observed_opponents.tolist() == [0]
        assert ranks.mean_B_POI.notna().all() and stats.eligible_models.eq(0).all()
    else:
        assert set(detail.chain) == (set("BCDE") if split else set("BCD"))
        if split:
            assert detail.loc[detail.chain == "E", "protein"].eq("Nb6B9").all()
        assert ranks.observed_opponents.eq(1).all() and ranks.competitive_models.eq(2).all()
        if mode == "angle":
            assert set(detail.outcome) == {"tie", "receptor"}
            assert stats.eligible_models.eq(0).all()
        else:
            assert set(detail.outcome) == {"winner", "loser", "receptor"}
            assert stats[stats.metric == "chain_iptm"].models_with_value.eq(0).all()
            assert stats[stats.metric == "chain_ptm"].models_with_value.eq(2).all()


def test_form_defaults_preview_invalidates_and_recommends_for_larger_inputs(monkeypatch, capsys):
    form = colab_ui.RankingForm()
    toggle, body = form.advanced.children
    assert not toggle.value and body.layout.display == "none"
    assert not form.multichain.value and form.launch.disabled
    toggle.value = True
    assert body.layout.display == "" and form.multichain in body.children
    toggle.value = False
    assert body.layout.display == "none"
    form.receptor.value = "ACDE"
    form.binders.value = "\n".join(f">Binder{i}\nMKA" for i in range(11))

    monkeypatch.setattr(japanfold, "Client", lambda: pytest.fail("Colab GPU requested a JapanFold quote"))
    form.preview()
    assert form.launch.disabled and "Choose a prediction model" in capsys.readouterr().out
    form.engine.value = "esmfold2-fast"
    form.preview()
    assert "Strongly recommended for speed" in capsys.readouterr().out
    assert form.plan["engine"] == "esmfold2-fast" and not form.launch.disabled
    assert form.storage.layout.display == "" and not form.disk.value
    form.status.value = "Complete · previously ranked panel"
    form.results_output.append_stdout("Previously ranked binders")
    form.binders.value = ">Single\nMKA"
    assert form.status.value.startswith("Complete")
    assert form.results_output.outputs[-1]["text"] == "Previously ranked binders"
    assert form.launch.disabled and form.plan is None
    form.engine.value = "colabfold"
    form.preview()
    assert form.plan["engine"] == "colabfold"


def test_widget_uploads_feed_the_same_validated_sequences():
    text = b"name,sequence\n01,ACDE\nBinder-2,MMN\n"
    upload = {"content": memoryview(text)}
    for value in ({"binders.csv": upload}, (upload,)):
        parsed = sequences_from_text(colab_ui._upload_text(value))
        assert parsed == {"01": "ACDE", "Binder-2": "MMN"}
    form = colab_ui.RankingForm()
    import ipywidgets

    if ipywidgets.__version__.startswith("7."):
        form.binder_file.set_state(
            {
                "metadata": [{"name": "binders.csv", "type": "text/csv", "size": len(text)}],
                "data": [memoryview(text)],
                "_counter": 1,
            }
        )
    else:
        from datetime import datetime, timezone

        form.binder_file.value = (
            dict(
                name="binders.csv",
                type="text/csv",
                size=len(text),
                content=memoryview(text),
                last_modified=datetime.now(timezone.utc),
            ),
        )
    form.receptor.value = "MKLG"
    _, binders = form.inputs()
    assert binders == {"01": "ACDE", "Binder-2": "MMN"}
    form.scoring.value, form.anchor.value, form.seed.value = "angle", "C-term", 91
    form.provider.value, form.cap.value = "japanfold", ".50"
    form.example.value = "b2ar-saved"
    assert list(form.inputs()[1]) == ["Nb6B9", "Nb80"]
    form.example.value = "b2ar-reference"
    assert len(form.inputs()[1]) == 6 and form.seed.value == 42
    form.example.value = ""
    assert form.inputs()[1] == binders and form.receptor.value == "MKLG"
    assert (form.scoring.value, form.anchor.value, form.seed.value) == ("angle", "C-term", 91)
    assert form.provider.value == "japanfold" and form.cap.value == ".50"
    assert form.receptor_file.layout.display == "" and form.launch.disabled


def test_scoring_options_match_published_implementations_and_geometry():
    form = colab_ui.RankingForm()
    assert form.scoring.value == "soluble"
    assert [(label.split(" · ")[0], mode) for label, mode in form.scoring.options[1:]] == [
        ("Scoring v1.0", "contacts"), ("Scoring v1.1", "angle"), ("Scoring v1.2", "membrane")
    ]
    form.receptor.value, form.binders.value = "MADE", ">One\nMAG"
    form.scoring.value = "angle"
    with pytest.raises(ValueError, match="anchor for Scoring v1.1"):
        form.inputs()
    form.anchor.value = "residue"
    form.anchor_residue.value = 2
    assert form.geometry.layout.display == "" and form.dimensions.layout.display == "none"
    assert form.inputs()[0]["anchor_site"] == 2
    form.scoring.value = "membrane"
    assert form.dimensions.layout.display == ""
    assert form.inputs()[0]["dimension_source"] == "hullrad"
    form.dimension_mode.value = "manual"
    with pytest.raises(ValueError, match="rminor_angstrom"):
        form.inputs()
    spec = panel()
    names = ["Nb6B9", "Nb80"]
    frame = reference_measurements()
    frame = frame[frame.model_name.str.startswith(("b2AR_and_Nb6B9_vs_Nb80_", "b2AR_and_Nb80_vs_Nb6B9_"))]
    for mode, version in [("contacts", 1.0), ("angle", 1.1), ("membrane", 1.2)]:
        receptor = dict(spec["receptor"], scoring_mode=mode)
        scored, _, _ = evaluate(frame, names, 5, self_pairs=False, historical=True, receptor=receptor)
        expected = calculate_scores(frame.assign(receptor_Rminor=receptor["rminor_angstrom"]), version=version)
        columns = ["B_POI", "B_competitor", "Delta_B"]
        pd.testing.assert_frame_equal(scored[columns], expected[columns])


@pytest.mark.parametrize("example,n,models", [("b2ar-saved", 2, 10), ("b2ar-reference", 6, 180)])
def test_published_example_buttons_rank_and_fresh_preview(monkeypatch, tmp_path, capsys, example, n, models):
    if n == 2:
        pytest.importorskip("pymol")
    form = colab_ui.RankingForm()
    assert form.example.value == "" and form.provider.value == "colab"
    assert not form.receptor.value and not form.binders.value and form.seed.value == 42
    monkeypatch.setattr(colab_ui, "COLAB_PROJECTS", tmp_path)
    monkeypatch.setattr(colab_ui, "prepare", lambda engine, root: sys.executable)
    results = []
    monkeypatch.setattr(colab_ui, "_results", lambda folder, binders: results.append(folder))
    monkeypatch.setattr(colab_ui, "_key", lambda: pytest.fail("An archived example requested a key"))
    monkeypatch.setattr(colab_ui, "estimates", lambda *a, **k: estimates(*a, **dict(k, quote_hosted=False)))
    form.example.value = example
    assert form.launch.disabled and form.reuse.value and form.provider.layout.display == "none"
    assert len(form.inputs()[1]) == n and form.scoring.value == "membrane"
    form.preview_button.click()
    assert form.plan["example"] == example and not form.launch.disabled
    assert "JapanFold charge: USD 0" in capsys.readouterr().out
    form.launch.click()
    assert results, form.status.value
    manifest = json.loads((results[0] / "run_manifest.json").read_text())
    assert manifest["settings"]["seed"] == 0 and "japanfold" not in manifest
    ranking = pd.read_csv(results[0] / "ranking.csv").peptide_name.tolist()
    assert ranking == (["Nb6B9", "Nb80"] if n == 2 else panel()["historical_order"])
    assert str(models) in form.status.value and f"{2 * models} " in form.status.value
    form.reuse.value = False
    form.preview_button.click()
    assert form.plan["example"] == ("b2ar-two" if n == 2 else "b2ar-six")
    assert f"{models} models" in capsys.readouterr().out and form.seed.value == 42
    form.binders.value = form.binders.value.replace(">Nb80", ">Renamed")
    form.reuse.value = True
    form.preview_button.click()
    assert form.plan is None and "original sequences" in capsys.readouterr().out
    form.reuse.value = False
    form.preview_button.click()
    assert form.plan["example"] == "custom"
    assert f"{n * (n - 1) * 5} models" in capsys.readouterr().out


def test_starting_seed_cli_and_optional_japanfold_help(capsys):
    from appraise.__main__ import main

    for args, seed in [(["run"], 42), (["run", "--seed", "0"], 0), (["run", "--seed", "17"], 17), (["score"], 0)]:
        assert main([*args, "--preview", "--output", "unused"]) == 0
        assert json.loads(capsys.readouterr().out)["settings"]["seed"] == seed
    form = colab_ui.RankingForm()
    assert form.hosted.layout.display == "none"
    form.provider.value = "japanfold"
    toggle, body = form.key_help.children
    assert form.hosted.layout.display == "" and body.layout.display == "none"
    toggle.value = True
    assert body.layout.display == ""
    guide = body.children[0].value
    for text in ("account/token", "six-digit", "shows once", "JAPANFOLD_API_KEY", "Add new secret", "Notebook access"):
        assert text in guide
