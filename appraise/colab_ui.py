"""The interactive Colab entry point for ranking a user's own protein binders."""

import csv
import hashlib
import json
import os
import subprocess
import tempfile
from html import escape
from pathlib import Path

from . import gpu
from .colab_runtime import prepare
from .competition_inputs import receptor as read_receptor
from .compute_preview import duration, estimates
from .japanfold import MODEL_NAMES, MSA_MODELS
from .nanobody import panel
from .panel_inputs import chain_ids, sequences_from_text
from .receptor_geometry import DIMENSIONS, monomer_dimensions
from .runner import DEFAULT_STARTING_SEED, RunConfig, preflight


COLAB_PROJECTS = Path("/content/APPRAISE")
FOLDING_PROVIDERS = (("JapanFold (paid)", "japanfold"), ("Colab GPU", "colab"))
COLAB_MODELS = {"colabfold": "AlphaFold2-multimer v2", "esmfold2-fast": "ESMFold2-Fast"}
GPU_IMPLEMENTATIONS = {
    "colabfold": [("Fused kernels · automatic GPU selection", "auto"), ("Original JAX", "standard")],
    "esmfold2-fast": [("Original JAX", "standard"), ("Native CUDA · experimental", "fast")],
}
DIMENSION_OPTIONS = (
    ("Automatic · HullRad from competition models", "hullrad"),
    ("Upload a receptor-only model · HullRad (paper method)", "monomer"),
    ("Enter dimensions manually", "manual"),
)
FIT_OPTION = ("Fit each modeled receptor from Cα coordinates", "fit")


def _widgets():
    import ipywidgets as widgets

    return widgets


def _disclosure(label, children):
    """Colab supports the checkbox and box widgets across its hosted frontends."""
    w = _widgets()
    toggle = w.Checkbox(description=label, value=False, indent=False, layout=w.Layout(width="98%"))
    body = w.VBox(children)
    body.layout.display = "none"
    toggle.observe(
        lambda change: setattr(body.layout, "display", "" if change["new"] else "none"), names="value"
    )
    return w.VBox([toggle, body])


def _upload_bytes(upload):
    items = list(upload.values()) if isinstance(upload, dict) else list(upload)
    return bytes(items[0]["content"]) if items else b""


def _upload_text(upload):
    return _upload_bytes(upload).decode("utf-8-sig")


def _dimensions_text(values):
    return (
        f"Maximum dimension {values['dmax_angstrom']:.2f} Å · axial ratio {values['axial_ratio']:.3f} · "
        f"minor radius {values['rminor_angstrom']:.2f} Å"
    )


def _write_csv(path, rows):
    import io
    from .run_files import write

    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
    write(path, stream.getvalue().encode())


def run_command(python, args, key, progress):
    env = dict(os.environ)
    if key:
        env["JAPANFOLD_API_KEY"] = key
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as result:
        with subprocess.Popen(
            [str(python), "-m", "appraise", *args], env=env, text=True, stdout=result, stderr=subprocess.PIPE
        ) as child:
            for line in child.stderr:
                if line.strip():
                    progress(line.strip())
        result.seek(0)
        try:
            status = json.load(result)
        except ValueError as exc:
            raise RuntimeError(
                f"The worker exited with code {child.returncode}. See run.log in the run folder."
            ) from exc
    if status["status"] != "complete":
        message = f"{status.get('error', status['status'])} {status.get('next_action', '')}"
        billing = status.get("japanfold") or {}
        if "settled_micros" in billing:
            message += f" JapanFold charges settled so far USD {billing['settled_micros'] / 1e6:.6f}."
            if billing.get("reserved_micros"):
                message += f" Remaining reservations USD {billing['reserved_micros'] / 1e6:.6f}."
        raise RuntimeError(message)
    return status


def _key():
    if os.environ.get("JAPANFOLD_API_KEY"):
        return os.environ["JAPANFOLD_API_KEY"]
    from google.colab import userdata

    try:
        return userdata.get("JAPANFOLD_API_KEY")
    except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
        raise ValueError(
            "Enable notebook access for JAPANFOLD_API_KEY in the Colab Secrets sidebar."
        ) from None
    except Exception:
        # Keep Colab transport errors and any credential details out of notebook output.
        raise ValueError(
            "Colab could not read the JapanFold key. Check the runtime connection and retry with the "
            "same project. This attempt stopped before contacting JapanFold."
        ) from None


def _results(folder, binders):
    from IPython.display import Image, display
    import pandas as pd
    from google.colab import files

    w = _widgets()
    rank = pd.read_csv(folder / "ranking.csv", keep_default_na=False, dtype={"peptide_name": str})
    coverage = pd.read_csv(folder / "coverage.csv", keep_default_na=False, dtype={"peptide_name": str})
    ranks = rank.merge(coverage, on="peptide_name", suffixes=("", "_coverage"))
    if len(ranks) == 1:
        columns = ["peptide_name", "mean_B_POI", "observed_opponents"]
        display(
            w.HTML(
                "<h3>Single-binder assessment</h3><p>A second binder is needed for a competitive rank.</p>"
            )
        )
    else:
        columns = [
            "rank",
            "peptide_name",
            "Delta_B",
            "observed_opponents",
            "expected_opponents",
            "competitive_models",
        ]
        display(w.HTML("<h3>Binder ranking</h3>"))
    display(
        ranks[columns]
        .rename(
            columns={
                "peptide_name": "Binder",
                "rank": "Rank",
                "Delta_B": "Mean ΔB",
                "mean_B_POI": "Mean individual B",
                "observed_opponents": "Opponents compared",
                "expected_opponents": "Opponents planned",
                "competitive_models": "Models per binder",
            }
        )
        .style.hide(axis="index")
        .format({"Rank": "{:.0f}", "Mean ΔB": "{:+.2f}", "Mean individual B": "{:.2f}"})
    )
    if len(ranks) > 1:
        display(Image(filename=str(folder / "heatmap.png"), width=min(920, 410 + len(ranks) * 13)))
        display(
            w.HTML("Blue is positive for the row binder. Red is negative. Gray marks an untested comparison.")
        )

    def download(name, label):
        button = w.Button(description=label, layout=w.Layout(width="auto"))
        button.on_click(lambda _: files.download(str(folder / name)))
        return button

    display(
        w.HBox(
            [
                download("ranking.csv", "Ranking CSV"),
                download("score_matrix.csv", "Score matrix CSV"),
                download("heatmap.png", "Heatmap PNG"),
            ]
        )
    )
    selection = w.SelectMultiple(
        options=list(rank.peptide_name),
        description="Binders",
        rows=min(7, len(rank)),
        layout=w.Layout(width="95%"),
    )
    export = w.Button(description="Download selected binders", layout=w.Layout(width="auto"))

    def export_selected(_):
        if selection.value:
            chosen = rank[rank.peptide_name.isin(selection.value)].copy()
            chosen["sequence"] = chosen.peptide_name.map(binders)
            chosen.to_csv(folder / "selected_binders.csv", index=False)
            files.download(str(folder / "selected_binders.csv"))

    export.on_click(export_selected)
    selection.observe(lambda e: setattr(export, "disabled", not e["new"]), names="value")
    export.disabled = True
    display(w.HTML("<h4>Select binders for follow-up</h4>"), selection, export)
    models = pd.read_csv(folder / "model_confidence_summary.csv")
    if models.eligible_models.any():
        labels = {"mean_plddt": "Mean pLDDT", "complex_ptm": "Mean pTM", "complex_iptm": "Mean ipTM"}
        lines = []
        for row in models.itertuples():
            value = f"{row.mean:.3f}" if pd.notna(row.mean) else "Unavailable"
            lines.append(
                f"{labels[row.metric]} <b>{value}</b> ({row.models_with_value}/{row.eligible_models} models)"
            )
        display(w.HTML("<h4>Whole-complex confidence</h4>" + " &nbsp; · &nbsp; ".join(lines)))
    stats = pd.read_csv(folder / "confidence_summary.csv")
    stats["observed / eligible"] = (
        stats.models_with_value.astype(str) + " / " + stats.eligible_models.astype(str)
    )
    table = stats.pivot(index="metric", columns="outcome", values=["mean", "observed / eligible"])
    display(
        w.HTML("<h4>Confidence across competitive models</h4>"),
        table.rename(
            index={
                "mean_plddt": "Mean binder pLDDT (0–100)",
                "chain_ptm": "Chain pTM",
                "chain_iptm": "Chain-to-rest ipTM",
                "binder_receptor_iptm": "Binder–receptor pair ipTM",
            }
        ).style.format(precision=3, na_rep="Unavailable"),
    )
    display(
        w.HTML(
            "Each model contributes once per outcome. Ties, self-comparisons and single-binder models are excluded. Counts show how many eligible models supplied each metric."
        )
    )
    detail = pd.read_csv(
        folder / "competition_results.csv",
        keep_default_na=False,
        dtype={"model": str, "chain": str, "protein": str},
    )
    lookup = w.Text(placeholder="Filter by binder, chain, or model name", layout=w.Layout(width="95%"))
    out = w.Output()

    def filter_rows(change=None):
        term = lookup.value.strip().casefold()
        selected = (
            detail
            if not term
            else detail[
                detail[["protein", "chain", "model"]]
                .apply(lambda col: col.str.casefold().str.contains(term, regex=False))
                .any(axis=1)
            ]
        )
        with out:
            out.clear_output(wait=True)
            display(selected.head(50).replace("", "—").style.hide(axis="index"))
            print(f"Showing {min(50, len(selected))} of {len(selected)} chain rows.")

    lookup.observe(filter_rows, names="value")
    extras = _disclosure(
        "Detailed competition results and downloads",
        [
            lookup,
            out,
            download("competition_results.csv", "All chain results CSV"),
            download("chain_interfaces.csv", "Individual chain interfaces CSV"),
            download("confidence_summary.csv", "Binder confidence statistics CSV"),
            download("model_confidence_summary.csv", "Whole-complex statistics CSV"),
            download("measurements.csv", "All APPRAISE measurements CSV"),
        ],
    )
    display(extras)
    filter_rows()


class RankingForm:
    def __init__(self):
        w = _widgets()
        wide = w.Layout(width="98%")

        def text(**kw):
            return w.Text(layout=w.Layout(width="98%"), style={"description_width": "initial"}, **kw)

        def choice(**kw):
            return w.Dropdown(layout=w.Layout(width="98%"), style={"description_width": "initial"}, **kw)

        def checkbox(label):
            return w.Checkbox(description=label, indent=False, layout=w.Layout(width="98%"))

        self.receptor = w.Textarea(
            placeholder="Paste a receptor sequence or a named FASTA record", layout=wide
        )
        self.binders = w.Textarea(
            rows=4, placeholder="Paste named multi-FASTA or a CSV with name,sequence columns", layout=wide
        )
        self.receptor_file = w.FileUpload(
            accept=".fa,.faa,.fasta,.txt,.csv", description="Upload receptor", layout=w.Layout(width="175px")
        )
        self.binder_file = w.FileUpload(
            accept=".fa,.faa,.fasta,.txt,.csv", description="Upload binders", layout=w.Layout(width="175px")
        )
        self.example = choice(
            description="Load an example",
            options=[("My own sequences", ""), ("2 nanobodies · starter", "b2ar-saved"),
                     ("6 nanobodies · paper benchmark", "b2ar-reference")],
        )
        self._published = None
        self._own_inputs = {}
        self._loading_example = False
        self._resume_engine = None
        self.reuse = checkbox("Use the paper’s saved predictions")
        self.example_info = w.HTML()
        self.example_fields = w.VBox([self.reuse, self.example_info])
        self.provider = w.ToggleButtons(options=FOLDING_PROVIDERS, value="colab")
        self.engine = choice(
            options=[("Choose a prediction model", ""), *((label, key) for key, label in COLAB_MODELS.items())],
            description="Colab prediction model",
        )
        self.acceleration = choice(options=GPU_IMPLEMENTATIONS["colabfold"], description="GPU implementation")
        self.checkpoint = choice(
            options=[("Choose a prediction model", ""), *((label, key) for key, label in MODEL_NAMES.items())],
            description="JapanFold prediction model",
        )
        self.gpu_help = w.HTML(
            "<b>Choose a GPU</b> in <b>Runtime → Change runtime type → Hardware accelerator</b>. "
            "Select a GPU and click <b>Save</b>, then run <b>Start APPRAISE</b> again. "
            "Changing runtime can clear session files and inputs.<br>"
            "<b>T4</b> for small complexes · <b>L4</b> for more memory · <b>A100</b> for long complexes "
            "or the paper’s AlphaFold setup. Availability varies. "
            'For longer runs, consider a <a href="https://colab.research.google.com/signup" '
            'target="_blank" rel="noopener noreferrer">paid Colab plan</a>.'
        )
        self.model_help = w.HTML()
        self.parallel = w.BoundedIntText(
            value=2, min=1, max=10000, description="Parallel jobs", style={"description_width": "initial"}
        )
        self.cap = text(value="0", description="JapanFold cap (USD)")
        self.key_help = _disclosure("How to set up a JapanFold API key", [w.HTML(
            '<ol><li>Open the <a href="https://japanfold.aiand.com/account/token" target="_blank" '
            'rel="noopener noreferrer">JapanFold account page</a>. Enter your email and the six-digit code '
            'JapanFold sends you. Your first sign-in creates your account.</li>'
            '<li>Copy the API key JapanFold shows once. If you already have an account, you can create '
            'a new key on the same page and name it <b>APPRAISE Colab</b>.</li>'
            '<li>In this Colab notebook, open <b>Secrets</b> (the key icon on the left) and click '
            '<b>Add new secret</b>. Enter <code>JAPANFOLD_API_KEY</code> as the <b>Name</b> and paste '
            'the key into <b>Value</b>.</li>'
            '<li>Switch on <b>Notebook access</b> for that secret. Back in the form, set your parallel '
            'job limit and spending cap, then click <b>Preview run</b>.</li></ol>'
            '<a href="https://japanfold.aiand.com/docs/authentication/" target="_blank" '
            'rel="noopener noreferrer">JapanFold authentication guide</a>'
        )])
        self.hosted = w.VBox(
            [
                w.HTML(
                    "JapanFold bills processor time. Enable <code>JAPANFOLD_API_KEY</code> in Colab Secrets."
                ),
                self.key_help,
                self.parallel,
                self.cap,
            ]
        )
        self.multichain = checkbox("Allow physical chains separated by a colon within a protein")
        self.scoring = choice(
            options=[
                ("Sequence only · energetic score + pocket depth", "soluble"),
                ("Scoring v1.0 · energetic score (contacts and clashes)", "contacts"),
                ("Scoring v1.1 · energetic score + binding angle", "angle"),
                ("Scoring v1.2 · energetic score + binding angle + pocket depth", "membrane"),
            ],
            description="Receptor scoring",
        )
        self.anchor = choice(
            options=[("Do not consider anchor (default)", ""), ("C-term", "C-term"),
                     ("N-term", "N-term"), ("Specific residue", "residue")],
            description="Anchor",
        )
        self.anchor_residue = w.IntText(
            value=1, description="Anchor residue (1-based)", style={"description_width": "initial"}
        )
        self.anchor_help = w.HTML(
            "Choose a terminus or a specific residue to include the binding angle. "
            "For scoring without an anchor, choose Sequence only or Scoring v1.0."
        )
        self.dimension_mode = choice(
            options=(FIT_OPTION, *DIMENSION_OPTIONS), description="Receptor dimensions",
        )
        self.monomer = w.FileUpload(
            description="Upload receptor structure", accept=".pdb,.cif,.mmcif",
            layout=w.Layout(width="255px"),
        )
        self.dimension_help = w.HTML()
        self.dmax = text(description="Maximum dimension (Å)")
        self.axial = text(description="Axial ratio")
        self.radius = text(description="Minor radius (Å)")
        self.manual = w.VBox([self.dmax, self.axial, self.radius])
        self.dimensions = w.VBox([self.dimension_mode, self.dimension_help, self.monomer, self.manual])
        self.geometry = w.VBox([self.anchor, self.anchor_help, self.anchor_residue, self.dimensions])
        self.repeats = w.BoundedIntText(
            value=5, min=1, max=5, description="Predictions per order", style={"description_width": "initial"}
        )
        self.seed = w.BoundedIntText(
            value=DEFAULT_STARTING_SEED, min=0, max=2**31 - 5, description="Starting seed",
            style={"description_width": "initial"}
        )
        self.imported = checkbox("Score existing structure files on CPU")
        self.structures = text(description="Structure folder")
        self.producer = text(description="Folding method")
        self.chain_order = text(
            description="Physical chain IDs",
            placeholder="Optional, comma-separated in binder then receptor order",
        )
        self.confirm_plddt = checkbox("The structure B-factors are model pLDDT on a 0–100 scale")
        self.import_fields = w.VBox([self.structures, self.producer, self.chain_order, self.confirm_plddt])
        self.saved = text(
            description="Resume project",
            placeholder="Optional existing APPRAISE run folder in Drive or /content",
        )
        self.disk = w.Checkbox(value=False, description="Save resumable project in Google Drive")
        self.storage = w.VBox([self.disk])
        self.preview_button = w.Button(description="Preview run", button_style="primary")
        self.launch = w.Button(description="Rank binders", button_style="success", disabled=True)
        self.preview_output = w.Output()
        self.results_output = w.Output()
        self.status = w.HTML()
        self.plan = None
        self.preview_button.on_click(self.preview)
        self.launch.on_click(self.run)
        self.advanced = _disclosure(
            "Advanced settings and saved projects",
            [
                self.multichain,
                self.scoring,
                self.geometry,
                self.repeats,
                self.seed,
                self.acceleration,
                self.imported,
                self.import_fields,
                self.saved,
            ],
        )
        controls = [
            self.receptor,
            self.binders,
            self.receptor_file,
            self.binder_file,
            self.provider,
            self.reuse,
            self.parallel,
            self.cap,
            self.multichain,
            self.scoring,
            self.anchor,
            self.anchor_residue,
            self.dimension_mode,
            self.monomer,
            self.dmax,
            self.axial,
            self.radius,
            self.engine,
            self.acceleration,
            self.checkpoint,
            self.repeats,
            self.seed,
            self.imported,
            self.structures,
            self.producer,
            self.chain_order,
            self.confirm_plddt,
            self.saved,
        ]
        self.anchor.observe(self._anchor_changed, names="value")
        self.scoring.observe(self._scoring_changed, names="value")
        self.engine.observe(self._engine_changed, names="value")
        for widget in controls:
            widget.observe(self.invalidate, names="value")
        self.example.observe(self._load_example, names="value")
        self.invalidate()

    def _engine_changed(self, change):
        options = GPU_IMPLEMENTATIONS.get(change["new"], GPU_IMPLEMENTATIONS["colabfold"])
        self.acceleration.options = options
        self.acceleration.value = options[0][1]

    def _anchor_changed(self, change):
        if self._loading_example:
            return
        # Keep the depth choice when adding or removing the angle term.
        modes = {"soluble": "membrane", "contacts": "angle"}
        if not change["new"]:
            modes = {"membrane": "soluble", "angle": "contacts"}
        self.scoring.value = modes.get(self.scoring.value, self.scoring.value)

    def _scoring_changed(self, change):
        if change["new"] in {"contacts", "soluble"}:
            self.anchor.value = ""
        current = self.dimension_mode.value
        options = DIMENSION_OPTIONS if change["new"] == "membrane" else (FIT_OPTION, *DIMENSION_OPTIONS)
        self.dimension_mode.options = options
        if current in dict(options).values():
            self.dimension_mode.value = current

    def _load_example(self, change):
        fields = ("receptor", "binders", "scoring", "anchor", "anchor_residue", "dimension_mode",
                  "dmax", "axial", "radius", "multichain",
                  "repeats", "seed", "engine", "acceleration", "checkpoint", "saved", "imported", "provider")
        self._loading_example = True
        try:
            if not change["old"]:
                self._own_inputs = {name: getattr(self, name).value for name in fields}
            if not change["new"]:
                self._published = None
                self.reuse.value = False
                for name, value in self._own_inputs.items():
                    getattr(self, name).value = value
                self._own_inputs.clear()
                return
            self._published = preflight(RunConfig(example=change["new"]))
            settings = self._published["settings"]
            receptor = settings["receptor"]
            self.receptor.value = f">{receptor['name']}\n{receptor['sequence']}"
            self.binders.value = "\n".join(f">{name}\n{seq}" for name, seq in settings["sequences"].items())
            self.multichain.value = self.imported.value = False
            self.saved.value = ""
            self.scoring.value = "membrane"
            self.anchor.value = str(receptor["anchor"])
            self.dimension_mode.value = "manual"
            self.dmax.value = str(receptor["dmax_angstrom"])
            self.axial.value = str(receptor["axial_ratio"])
            self.radius.value = str(receptor["rminor_angstrom"])
            self.repeats.value = settings["predictions_per_input"]
            self.seed.value = DEFAULT_STARTING_SEED
            self.provider.value, self.engine.value, self.checkpoint.value = "colab", "colabfold", ""
            self.acceleration.value = "standard"
            self.reuse.value = True
            self.example_info.value = (
                "The paper used <b>V100 (16 GB)</b> or <b>A100 (40 GB)</b> GPUs for AlphaFold-Multimer v2. "
                "APPRAISE can reanalyze the saved data on a CPU. To predict again, clear the box above, "
                "choose <b>Colab GPU → AlphaFold2-multimer v2</b> and select an A100 if available."
            )
        finally:
            self._loading_example = False
            self.invalidate()

    def invalidate(self, change=None):
        if self._loading_example:
            return
        self.plan = None
        self.launch.disabled = True
        if change and change["owner"] is self.saved:
            self._resume_engine = None
        resume = bool(self.saved.value.strip())
        archived = self._published is not None and self.reuse.value
        configurable = not resume and not archived
        fresh = configurable and not self.imported.value
        hosted = fresh and self.provider.value == "japanfold"
        local = fresh and self.provider.value == "colab"

        def show(widget, visible):
            widget.layout.display = "" if visible else "none"

        show(self.example_fields, self._published is not None and not resume)
        show(self.receptor_file, not self._published and not resume)
        show(self.binder_file, not self._published and not resume)
        show(self.provider, fresh)
        show(self.engine, local)
        show(self.acceleration, local and self.engine.value in COLAB_MODELS)
        show(self.checkpoint, hosted)
        show(self.hosted, hosted or (resume and self._resume_engine == "japanfold"))
        show(self.gpu_help, local)
        show(self.model_help, fresh)
        self.model_help.value = (
            "For more than 10 binders, we strongly recommend ESMFold2-Fast for speed. "
            "Its ranking accuracy is experimental."
        )
        if hosted and self.checkpoint.value in MSA_MODELS:
            self.model_help.value += " This model uses JapanFold’s multiple sequence alignment service."
        for widget in (self.scoring, self.multichain, self.geometry, self.repeats, self.imported):
            show(widget, configurable)
        show(self.anchor_residue, self.anchor.value == "residue")
        show(self.anchor_help, self.scoring.value in {"angle", "membrane"} and not self.anchor.value)
        show(self.dimensions, self.scoring.value in {"soluble", "membrane"})
        show(self.manual, self.dimension_mode.value == "manual")
        show(self.monomer, self.dimension_mode.value == "monomer")
        self.dimension_help.value = {
            "hullrad": "Use the receptor with the highest mean pLDDT across the competition models. "
                       "One set of HullRad dimensions is shared across the panel.",
            "monomer": "Upload the top-ranked ColabFold receptor-only PDB or mmCIF. "
                       "APPRAISE calculates all three dimensions with the HullRad v8.1 method.",
        }.get(self.dimension_mode.value, "")
        show(self.dimension_help, bool(self.dimension_help.value))
        show(self.seed, fresh)
        show(self.import_fields, configurable and self.imported.value)
        self.storage.layout.display = "none"
        self.preview_output.clear_output()

    def show(self):
        from IPython.display import display

        w = _widgets()
        display(
            w.VBox(
                [
                    w.HTML("<h3>1. Add your sequences</h3><b>Receptor</b>"),
                    self.receptor,
                    self.receptor_file,
                    w.HTML("<b>Binders</b> · one named entry per candidate. For your first run, we recommend "
                           "50 binders or fewer."),
                    self.binders,
                    self.binder_file,
                    self.example,
                    self.example_fields,
                    w.HTML("<h3>2. Review compute and rank</h3>"),
                    self.provider,
                    self.checkpoint,
                    self.engine,
                    self.model_help,
                    self.gpu_help,
                    self.hosted,
                    self.advanced,
                    self.preview_button,
                    self.preview_output,
                    self.storage,
                    self.launch,
                    self.status,
                    self.results_output,
                ]
            )
        )

    def inputs(self):
        receptor, binders, _ = self._inputs_and_geometry()
        return receptor, binders

    def _inputs_and_geometry(self):
        def read(field, upload, receptor=False):
            # The original upload widgets retain the user's files while an example is open.
            uploaded = "" if self._published else _upload_text(upload.value)
            if uploaded and field.value.strip():
                raise ValueError(
                    "Use either upload or paste for each input. Clear the other input before preview."
                )
            return sequences_from_text(
                uploaded or field.value, receptor=receptor, multichain=self.multichain.value
            )

        binders = read(self.binders, self.binder_file)
        name, seq = next(iter(read(self.receptor, self.receptor_file, True).items()))
        receptor = dict(receptor_name=name, receptor_seq=seq, scoring_mode=self.scoring.value)
        if self.scoring.value in {"angle", "membrane"}:
            receptor["anchor_site"] = self.anchor_residue.value if self.anchor.value == "residue" else self.anchor.value
        if self.scoring.value in {"soluble", "membrane"}:
            source = self.dimension_mode.value
            if source == "monomer":
                content = _upload_bytes(self.monomer.value)
                if not content:
                    raise ValueError("Upload a receptor-only PDB or mmCIF under Receptor dimensions.")
                receptor.update(monomer_dimensions(content, seq), dimension_source="monomer")
            elif source == "hullrad":
                receptor["dimension_source"] = source
            elif source == "manual":
                receptor.update(dmax_angstrom=self.dmax.value, axial_ratio=self.axial.value,
                                rminor_angstrom=self.radius.value)
                if self.scoring.value == "soluble":
                    receptor["dimension_source"] = "manual"
        with tempfile.TemporaryDirectory() as tmp:
            test = Path(tmp) / "receptor.csv"
            _write_csv(test, [receptor])
            geometry = read_receptor(test, None, panel()["receptor"])
        sizes = sorted([len(s.split(":")) for s in binders.values()], reverse=True)
        chain_ids(sum(sizes[:2]) + len(seq.split(":")))
        return receptor, binders, geometry

    def preview(self, _=None):
        from IPython.display import display
        import pandas as pd

        self.invalidate()
        with self.preview_output:
            try:
                if self.saved.value.strip():
                    path = Path(self.saved.value.strip()).expanduser()
                    if (
                        str(path).startswith("/content/drive/")
                        and not Path("/content/drive/MyDrive").is_dir()
                    ):
                        from google.colab import drive

                        drive.mount("/content/drive")
                    manifest = json.loads((path / "run_manifest.json").read_text())
                    self.plan = dict(
                        resume=path,
                        engine=manifest["settings"]["engine"],
                        acceleration=manifest["settings"].get("protocol", {}).get("acceleration"),
                        binders=manifest["settings"]["sequences"],
                    )
                    self._resume_engine = self.plan["engine"]
                    print(
                        f"Resume {path.name} · {len(self.plan['binders'])} binders · {self.plan['engine']}."
                    )
                    if self.plan["engine"] in COLAB_MODELS:
                        print(f"GPU implementation · {gpu.LABELS[self.plan['acceleration']]}")
                    if self.plan["engine"] == "japanfold":
                        self.hosted.layout.display = ""
                        print(
                            f"JapanFold cap on resume USD {self.cap.value}. Parallel jobs {self.parallel.value}."
                        )
                    self.launch.disabled = False
                    return
                receptor, binders, geometry = self._inputs_and_geometry()
                n = len(binders)
                published = self._published
                settings = published["settings"] if published else None
                matches = False
                if settings:
                    original = settings["receptor"]
                    matches = (
                        geometry == original
                        and list(binders.items()) == list(settings["sequences"].items())
                        and self.repeats.value == settings["predictions_per_input"]
                    )
                    if (
                        geometry["sequence"] != original["sequence"]
                        and self.scoring.value == "membrane"
                        and all(geometry[k] == original[k] for k in ("anchor", *DIMENSIONS))
                    ):
                        raise ValueError("The loaded membrane dimensions belong to the example receptor. "
                                         "Choose sequence-only scoring or enter geometry for your receptor in Advanced.")
                if published and self.reuse.value:
                    if not matches:
                        raise ValueError("Published data use the original sequences, Scoring v1.2 geometry and five "
                                         "predictions per order. Clear “Use the paper’s saved predictions” to fold edited inputs.")
                    engine = settings["engine"]
                    if engine == "saved":
                        print(f"APPRAISE will measure {published['expected_predictions']} published AlphaFold2-multimer "
                              f"structures in {published['expected_jobs']} chain orders, then rank the two binders.")
                    else:
                        print(f"APPRAISE will rank the six binders from {published['expected_measurements']} published "
                              f"measurements of {published['expected_predictions']} models in {published['expected_jobs']} "
                              "chain orders, including six self-comparisons.")
                    print("Scoring v1.2 · published membrane anchor and pocket geometry. Runs on a standard CPU. "
                          "New folding jobs: 0. JapanFold charge: USD 0.")
                    self.plan = dict(receptor=receptor, binders=binders, engine=engine, example=self.example.value)
                    self.storage.layout.display = ""
                    self.launch.disabled = False
                    return
                example = "custom"
                if matches and not self.imported.value:
                    example = "b2ar-six" if settings["self_pairs"] else "b2ar-two"
                local = self.engine.value
                engine = (
                    "structures"
                    if self.imported.value
                    else (local if self.provider.value == "colab" else "japanfold")
                )
                if not engine or (engine == "japanfold" and not self.checkpoint.value):
                    raise ValueError("Choose a prediction model for the selected provider, then preview again.")
                if engine == "structures" and not (
                    Path(self.structures.value).is_dir()
                    and self.structures.value.strip()
                    and self.confirm_plddt.value
                    and self.producer.value.strip()
                ):
                    raise ValueError(
                        "Choose an existing structure folder, enter its folding method and confirm model pLDDT."
                    )
                acceleration = gpu.implementation(engine, self.acceleration.value) if engine in COLAB_MODELS else None
                plan = estimates(
                    binders,
                    receptor["receptor_seq"],
                    self.repeats.value,
                    backend=local,
                    acceleration=acceleration,
                    parallel=self.parallel.value,
                    cap=self.cap.value if engine == "japanfold" else "0",
                    hosted_model=self.checkpoint.value,
                    quote_hosted=engine == "japanfold",
                    self_pairs=example == "b2ar-six",
                )
                print(
                    f"{n} binder(s) · {plan['comparisons']} distinct comparisons · {plan['jobs']} chain orders · {plan['predictions']:,} models · up to {plan['max_residues']} residues per complex."
                )
                if n == 1:
                    print(
                        "Single-binder assessment. A second binder is needed for an opponent, winner, or relative rank."
                    )
                if example == "b2ar-six":
                    print("The paper benchmark also includes six self-comparisons.")
                if n > 10 and engine != "structures":
                    print(
                        "Strongly recommended for speed: ESMFold2-Fast. Its ranking accuracy is experimental."
                    )
                print(
                    {
                        "soluble": "The unanchored score uses energetic contacts, clashes and pocket depth.",
                        "contacts": "Scoring v1.0 (ΔB₀) uses energetic contacts and clashes.",
                        "angle": "Scoring v1.1 (ΔB₁) adds the binding angle relative to the membrane anchor.",
                        "membrane": "Scoring v1.2 (ΔB₂) uses energetic contacts, binding angle and pocket depth.",
                    }[self.scoring.value]
                )
                if geometry.get("dimension_source") == "hullrad":
                    print("HullRad will measure the highest-confidence modeled receptor and use it for the whole panel.")
                elif geometry["rminor_angstrom"] is not None:
                    print(_dimensions_text(geometry))
                can_launch = True
                if engine != "structures":
                    print(f"Starting seed {self.seed.value}.")
                if engine in COLAB_MODELS:
                    print(f"GPU implementation · {gpu.LABELS[acceleration]}")
                    if acceleration:
                        print("Accelerated predictions and rankings can differ from Original JAX.")
                    if acceleration == "cuda":
                        print("First use builds the CUDA program and downloads about 6.5 GB of weights. "
                              "The estimate includes setup. Choose Original JAX if the CUDA toolkit is unavailable.")
                    elif acceleration == "fused":
                        print("Estimates use original JAX timings. Alignment and template search times vary.")
                    print(f"Paid Colab estimates · {COLAB_MODELS[engine]} · Google bills compute units")
                    display(
                        pd.DataFrame(
                            [
                                {
                                    "GPU": g["gpu"],
                                    "Use": g["use"],
                                    "Estimated time": duration(g["hours"]),
                                    "Estimated CU": f"{g['compute_units'][0]:.1f}–{g['compute_units'][1]:.1f}",
                                }
                                for g in plan["gpus"]
                            ]
                        ).style.hide(axis="index")
                    )
                    print(
                        "Timing uses measured T4 runs for all GPUs. L4 and A100 use the same planning allowance. Check the current CU/hour rate in Colab Resources."
                    )
                elif engine == "japanfold":
                    quote = plan["hosted_quote"]
                    if quote:
                        amount = quote["estimated_total_usd"]
                        estimate = f"USD {amount:.4f}" if amount is not None else "unavailable"
                        print(
                            f"JapanFold · {MODEL_NAMES[self.checkpoint.value]} · estimated charge {estimate} · "
                            f"estimated elapsed time {duration(plan['hosted_hours'])} at up to "
                            f"{plan['effective_parallel'] or min(plan['predictions'], self.parallel.value)} parallel jobs. "
                            "JapanFold bills actual processor time. Queues can extend the estimate."
                        )
                        print(
                            f"Run cap USD {self.cap.value}. Initial reservation per job USD {quote['reserve_micros_per_job'] / 1e6:.6f}."
                        )
                        if quote["cap_micros"] < quote["reserve_micros_per_job"]:
                            can_launch = False
                            print(
                                "To start on JapanFold, enter a cap that covers at least one reservation and preview again."
                            )
                    else:
                        can_launch = False
                        print(f"JapanFold estimate unavailable. {plan['quote_error']}")
                else:
                    print("Imported structures are scored on CPU. Folding charge USD 0.")
                timing = plan["hosted_hours"] if engine == "japanfold" else plan["local_hours"]
                self.storage.layout.display = ""
                if (engine != "structures" and timing and timing[1] >= 0.75) or (
                    engine == "structures" and plan["predictions"] >= 400
                ):
                    print(
                        "This run may outlast a session. We recommend saving a resumable project in Google Drive."
                    )
                self.plan = dict(receptor=receptor, binders=binders, engine=engine, example=example,
                                 acceleration=acceleration)
                self.launch.disabled = not can_launch
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                print(str(exc))

    def run(self, _=None):
        if not self.plan or self.launch.disabled:
            return
        plan = self.plan
        self.launch.disabled = self.preview_button.disabled = True
        self.results_output.clear_output()
        self.status.value = ""
        try:
            engine = plan["engine"]
            acceleration = plan.get("acceleration")
            key = _key() if engine == "japanfold" else None
            if "resume" in plan:
                folder = plan["resume"]
                args = ["resume", "--run-dir", str(folder)]
            else:
                base = COLAB_PROJECTS
                if self.disk.value:
                    from google.colab import drive

                    drive.mount("/content/drive")
                    base = Path("/content/drive/MyDrive/APPRAISE")
                binders, receptor = plan["binders"], plan["receptor"]
                example = plan.get("example", "custom")
                archived = engine in {"saved", "reference"}
                signature = [
                    receptor,
                    list(binders.items()),
                    engine,
                    self.repeats.value,
                    0 if archived or engine == "structures" else self.seed.value,
                    self.checkpoint.value if engine == "japanfold" else "",
                    [self.structures.value, self.producer.value, self.chain_order.value]
                    if engine == "structures"
                    else [],
                ]
                if example != "custom":
                    signature.append(example)
                if acceleration:
                    signature.append(acceleration)
                digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
                project = base / f"{receptor['receptor_name']}-{digest}"
                project.mkdir(parents=True, exist_ok=True)
                folder = project / "run"
                if (folder / "run_manifest.json").is_file():
                    args = ["resume", "--run-dir", str(folder)]
                else:
                    args = [
                        "score" if archived or engine == "structures" else "run",
                        "--example", example,
                        "--output",
                        str(folder),
                        "--predictions-per-input",
                        str(self.repeats.value),
                    ]
                    if example == "custom":
                        _write_csv(project / "receptor.csv", [receptor])
                        _write_csv(project / "binders.csv", [dict(peptide_name=k, peptide_seq=v) for k, v in binders.items()])
                        args += ["--receptor-csv", str(project / "receptor.csv"),
                                 "--candidates-csv", str(project / "binders.csv")]
                    if engine == "structures":
                        args += [
                            "--structures",
                            self.structures.value,
                            "--model-source",
                            self.producer.value,
                            "--confidence",
                            "plddt-100",
                        ]
                        if self.chain_order.value.strip():
                            args += ["--structure-chains", self.chain_order.value.strip()]
                    elif not archived:
                        args += ["--engine", engine, "--seed", str(self.seed.value)]
                        if engine in COLAB_MODELS:
                            args += ["--acceleration", "fast" if acceleration else "standard"]
                        if engine == "japanfold":
                            args += ["--japanfold-model", self.checkpoint.value]
            if engine == "japanfold":
                args += [
                    "--japanfold-max-parallel-jobs",
                    str(self.parallel.value),
                    "--japanfold-max-spend-usd",
                    self.cap.value,
                ]
            self.status.value = (
                f"Preparing the scoring environment. Project <code>{escape(str(folder))}</code>"
            )
            setup = {"acceleration": acceleration} if acceleration else {}
            python = prepare(engine, COLAB_PROJECTS / "setup", **setup)
            result = run_command(python, args, key, lambda msg: setattr(self.status, "value", escape(msg)))
            models = result["completed_predictions"]
            measurements = result["completed_measurements"]
            if engine == "reference":
                summary = f"{models} archived models · {measurements} published measurements"
            elif engine == "saved":
                summary = f"{models} published structures · {measurements} measurements"
            else:
                summary = f"{models} models · {measurements} measurements"
            self.status.value = f"Complete · {summary}. Project <code>{escape(str(folder))}</code>"
            if "receptor_dimensions" in result:
                self.status.value += "<br>HullRad · " + _dimensions_text(result["receptor_dimensions"])
            if "japanfold" in result:
                self.status.value += (
                    f" · JapanFold charged USD {result['japanfold']['settled_micros'] / 1e6:.6f}."
                )
            with self.results_output:
                self.results_output.clear_output(wait=True)
                _results(folder, plan["binders"])
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
            self.status.value = escape(str(exc)) + (
                f" · Project <code>{escape(str(folder))}</code>" if "folder" in locals() else ""
            )
        finally:
            self.launch.disabled = self.preview_button.disabled = False


def open_ranking():
    form = RankingForm()
    form.show()
    return form
