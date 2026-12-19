# Run the β₂AR nanobody example

Open Colab-APPRAISE, run **Start APPRAISE**, and choose **Load an example** beneath the uploads. Select **2 nanobodies · starter** or **6 nanobodies · paper benchmark**. Leave **Use the paper’s saved predictions** checked and click **Preview run**, then **Rank binders**. The starter measures ten archived AlphaFold2-multimer structures and ranks Nb6B9 first and Nb80 second. The six-binder option scores 360 archived binder measurements from 180 models. Both examples display their sequences and settings and run without a folding charge. [Open Colab-APPRAISE](https://colab.research.google.com/github/xz-ding/APPRAISE/blob/main/Colab_APPRAISE.ipynb) · [Rank your own binders](binder-ranking.md) · [Archived example notebook](https://colab.research.google.com/github/xz-ding/APPRAISE/blob/c2811bfc35f00fb7995e6a9db73c33c23afebdb6/notebooks/Colab_APPRAISE.ipynb)

The original AlphaFold-Multimer v2 predictions used templates and ran in Colab on **V100 SXM2 (16 GB)** or **A100 SXM4 (40 GB)** GPUs. A CPU suffices to analyze the saved results. To make fresh predictions on comparable hardware, choose **Runtime → Change runtime type → Hardware accelerator → A100** if available, then **Save**. Run **Start APPRAISE** again, load an example, clear the saved-predictions checkbox and select **Colab GPU → AlphaFold2-multimer v2**. Matching the GPU alone cannot guarantee identical results with current software and databases. [Paper methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC11184338/) · [Other GPU choices](binder-ranking.md#preview-compute)

## Use the same workflow locally

Install APPRAISE in a Python 3.12 virtual environment. Commands write one JSON result to stdout and progress to stderr.

```sh
python -m pip install 'appraise[structures]==1.9.0'
python -m appraise score --example b2ar-saved --output runs/saved
python -m appraise resume --run-dir runs/saved
python -m appraise score --example b2ar-reference --output runs/reference
```

The equivalent Python interface can inspect the workload before running.

```python
from appraise.runner import RunConfig, preflight, run

config = RunConfig(example="b2ar-saved", output_dir="runs/saved")
print(preflight(config)["expected_predictions"])
result = run(config)
print(result["status"], result.get("artifacts", {}))
```

The historical reference uses 36 ordered inputs, five archived structures per input, and two observations per structure. Its Spearman correlation against the experimental order is 31/35. The two-candidate demonstration has two reciprocal inputs, five structures per input and ten independent structures per directed matchup. Gray heatmap cells mark unscheduled comparisons. Win fractions use the observed opponents. Tied final scores receive average ranks. A ranking expresses relative binding propensity for this panel. [Experiment](https://pmc.ncbi.nlm.nih.gov/articles/PMC11184338/#fig3) · [Original data](https://data.caltech.edu/records/kxjgj-tfk18)

## Select a subset from a candidate CSV

The `b2ar-panel` preset accepts the manuscript's `peptide_name` and `peptide_seq` columns for subsets of the six published nanobodies. For example, create a two-row CSV in the same format and preview both reciprocal jobs.

```python
import csv
from appraise.nanobody import panel
from appraise.runner import RunConfig, preflight

sequences = panel()["candidates"]
with open("my-nanobodies.csv", "w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["peptide_name", "peptide_seq"])
    for name in ("Nb6A9", "Nb6A5"):
        writer.writerow([name, sequences[name]])

config = RunConfig(example="b2ar-panel", engine="esmfold2-fast",
                   candidates_csv="my-nanobodies.csv", output_dir="runs/my-panel")
print(preflight(config)["expected_predictions"])  # 10
```

In an environment prepared with that engine, the matching command is

```sh
python -m appraise run --example b2ar-panel --candidates-csv my-nanobodies.csv --engine esmfold2-fast --output runs/my-panel
```

The preset checks the 314-residue activated β₂AR construct and both 120-residue nanobodies. It uses the N terminus as the membrane anchor. Dmax is the maximum dimension of the receptor in ångströms. The axial ratio describes the major and minor axes of its fitted ellipsoid. The published values are 93.8 Å and 2.23, with a reported minor radius of 21 Å. The two-candidate structures have 554 residues and three protein chains. Membrane scoring on other receptor constructs uses their own geometry and justified anchor. [Construct and measurement sources](../appraise/examples/b2ar/SOURCE.md)

## Run your own pairwise panel

The shared runner accepts custom sequences. In Colab, start with the [binder ranking guide](binder-ranking.md). For Python and the CLI, the following fields support sequence-only or membrane scoring. Supply a candidate CSV with `peptide_name` and `peptide_seq` columns and a receptor CSV with one exact construct. For compatibility, the receptor CSV can use the original manuscript column names. If it contains multiple receptor rows, select one by its original name with `--receptor-name`.

| Receptor CSV field | Value |
|---|---|
| `receptor_name` | A short label used in the job name. Spaces become hyphens. |
| `receptor_seq` | The exact modeled construct. Separate physical chains with a colon for a multichain receptor. |
| `scoring_mode` | Use `soluble` for sequence-only scoring, `contacts` for Scoring v1.0, `angle` for Scoring v1.1 (supply an anchor), or `membrane` for Scoring v1.2 (supply an anchor and choose a dimension source). |
| `anchor_site` | The biologically justified N terminus, C terminus, or a numbered residue in this construct. Enter `N-term`, `C-term`, or the sequence position. Saved models using a numbered anchor must use that sequence numbering. |
| `dimension_source` | Optional for `soluble` or `membrane`. Use `hullrad` for automatic dimensions from competition models and leave the three numbers blank. Use `manual` for three measured values. The Colab monomer upload records `monomer` and the three calculated values. [Dimension methods](binder-ranking.md#sequences) |
| `dmax_angstrom` | The maximum dimension of the modeled receptor, in ångströms. |
| `axial_ratio` | The ratio of the major and minor axes of the fitted receptor ellipsoid. |
| `rminor_angstrom` | The minor radius of that ellipsoid, in ångströms. APPRAISE uses this value to scale the pocket depth. |

The verified β₂AR preset fills all four geometry fields when the supplied sequence exactly matches and the geometry fields are blank. A new construct with no geometry defaults to sequence-only scoring. For membrane scoring, supply the anchor with either measured dimensions or `dimension_source=hullrad`. Explicit `soluble` also selects sequence-only scoring on a known construct.

This example writes both inputs for the published activated β₂AR construct and the two peptide runtime controls. It uses an explicit anchor and geometry. The preview reports two reciprocal inputs and 344 residues per model.

```python
import csv
from appraise.nanobody import panel
from appraise.runner import RunConfig, preflight

with open("candidates.csv", "w", newline="") as stream:
    csv.writer(stream).writerows([
        ["peptide_name", "peptide_seq"],
        ["Chignolin", "GYDPETGTWG"],
        ["TrpCageTC5b", "NLYIQWLKDGGPSSGRPPPS"],
    ])
with open("receptor.csv", "w", newline="") as stream:
    csv.writer(stream).writerows([
        ["receptor_name", "receptor_seq", "anchor_site", "dmax_angstrom", "axial_ratio", "rminor_angstrom"],
        ["b2AR", panel()["receptor"]["sequence"], "N-term", 93.8, 2.23, 21.0],
    ])

config = RunConfig(example="custom", engine="esmfold2-fast", output_dir="runs/peptide-controls",
                   candidates_csv="candidates.csv", receptor_csv="receptor.csv",
                   predictions_per_input=1, seed=0)
print(preflight(config)["expected_predictions"])  # 2
```

In a prepared GPU environment, run `run(config)` from `appraise.runner` or use the equivalent command. Add `--preview` to check the configuration and workload before running it.

```sh
python -m appraise run --example custom --engine esmfold2-fast --candidates-csv candidates.csv \
  --receptor-csv receptor.csv --predictions-per-input 1 --seed 0 --output runs/peptide-controls
```

In the current notebook, paste or upload sequences, choose a provider and a prediction model, then preview. To use saved predictions, choose **Advanced → Score existing structure files on CPU**, enter the folder and producer, and confirm the model pLDDT scale. [Public workflow](binder-ranking.md)

For saved predictions, keep the APPRAISE job names in the filenames or parent directories. This example expects one structure for `b2AR_and_Chignolin_vs_TrpCageTC5b` and one for the reverse order. The runner reads PDB or mmCIF files and checks the exact receptor and candidate sequences. When sequences repeat across chains, use `--structure-chains A,B,C` or the equivalent Colab field to declare the producer's actual candidate 1, candidate 2, and receptor chain IDs.

```sh
python -m appraise score --example custom --candidates-csv candidates.csv --receptor-csv receptor.csv \
  --structures predictions --confidence plddt-100 --model-source "ESMFold2-Fast" \
  --predictions-per-input 1 --output runs/saved-controls
python -m appraise resume --run-dir runs/saved-controls
```

Each run keeps normalized CSVs and verifies model checksums when resuming. Keep imported predictions available to recover missing or damaged copies. For a different panel, geometry, engine, or prediction count, choose a separate output directory. The runner schedules reciprocal pairwise comparisons. The advanced manual notebook includes pooled competition and other existing paths. These two folding controls exercise the workflow. Their ranking has no affinity labels. [Measured runtime](implementation-status.md#peptide-and-miniprotein-runtime-checks)

## Fresh predictions and interpretation

In the archived example notebook, select a GPU and the desired validation workflow. The two-nanobody run requests ten new structures. Six nanobodies request 180, including both copies in each self-pair. The notebook displays these counts before installing a modeling engine. Enable `save_to_drive` to keep checkpoints in `MyDrive/APPRAISE/b2ar` across Colab sessions. With that option cleared, download the results before disconnecting. Choose the same workflow and panel after reconnecting to resume a saved run. Select a different output directory for a different engine, input or scientific protocol.

| Route | Current evidence |
|---|---|
| Saved AlphaFold2 structures | The installed wheel reproduces the two-candidate ranking on CPU. |
| Archived six-nanobody measurements | The installed wheel reproduces the paper's AlphaFold2 order and correlation. |
| ColabFold2 preview ESMFold2-Fast | The v3.1.20 port with a streamed ESM-C loader ran both orders of the 554-residue competition on a free T4. All ten structures and 20 measurements passed. The five-output protocol uses seeds 0–4 with one sample per seed. [Live validation](implementation-status.md#free-colab-validation) |
| ColabFold 1.6.3 | AlphaFold2-multimer v2 with templates completed both input orders on a free T4, with ten distinct structures and 20 measurements. The five-output protocol uses five model checkpoints at one seed. Resume reused the first saved structure. [Live validation](implementation-status.md#free-colab-validation) |
| Legacy AlphaFold2 choices, ESMFold v1, Boltz-1, Chai-1 and external OpenFold3 | The separate manual notebook retains these paths. Boltz-1, Chai-1 and OpenFold3 retain their existing beta status. |
| JapanFold API folding | ESMFold2-Fast, ESMFold2 Standard, OpenDDE v2 and Mol-1 accept protein complexes with separate physical chains. The public ESMFold2-Fast test used three chains. APPRAISE automatically analyzes completed predictions. [Set up JapanFold](#fold-on-japanfold) |

### Measured peptide and miniprotein inputs

The experimental ColabFold2 ESMFold2-Fast port completed two three-chain checks on a free Tesla T4 with the exact 314-residue β₂AR construct. The peptide controls had 10 and 20 residues and the miniprotein controls had 35 and 46. Both native mmCIF structures and confidence matrices passed validation, and APPRAISE 1.3.2 produced two measurement rows per input. These checks cover runtime and file handling for the measured inputs. [Hardware, timings, and output checksums](implementation-status.md#peptide-and-miniprotein-runtime-checks)

### Recover joined ESMFold v1 structures

For an older single-chain ESMFold v1 PDB, use the original separated sequences in the same order as the model inputs. Newly generated glycine-joined FASTA inputs carry that information in a `.chains.json` file. Recover the chain boundaries before running quantification, keeping the original PDB and writing the recovered file to a separate results folder.

```python
import json
from pathlib import Path
from appraise.legacy_esmfold import restore_esmfold_v1_chains

source = Path("old-results/example_and_candidate.pdb")
original = json.loads(Path("inputs/example_and_candidate.chains.json").read_text())
restored = restore_esmfold_v1_chains(source.read_text(), [chain["sequence"] for chain in original])
destination = Path("recovered-results") / source.name
destination.parent.mkdir(exist_ok=True)
destination.write_text(restored)
```

When no sidecar exists, supply the original separated sequence strings directly. The recovery step checks the exact joined sequence and removes the intervening artificial glycines. If the original sequences are unavailable, the chain assignment is ambiguous.

### Estimated ESMFold2 usage costs

| Where prediction runs | Estimated charge and who bills it |
|---|---|
| ColabFold2 ESMFold2-Fast on free Colab | **$0 estimated GPU charge** while Google assigns a free runtime. Google sets Colab's GPU usage limits and charges for optional paid Colab compute. [Google Colab FAQ](https://research.google.com/colaboratory/faq.html#usage-limits) |
| JapanFold ESMFold2-Fast | **Estimated $0.0011 per prediction or $0.20 for 180 similar predictions.** The estimate uses the $0.194861 JapanFold charged for 180 predictions of 554-residue complexes. JapanFold, operated by ai&, bills actual occupied processor time to the JapanFold account. Its rate was $0.26 per processor-hour on November 26, 2026. [JapanFold pricing and limits](https://japanfold.aiand.com/docs/models-and-limits/) |

The first hosted prediction cost $0.002617. Multiply estimated processor-hours by the provider's live rate when planning a new run. Actual JapanFold charges vary by input, batching, model settings, and the processor time shown on each job's usage receipt. These estimates apply to the Fast checkpoint and the benchmark settings described in the validation record. [APPRAISE validation record](implementation-status.md)

For fresh β₂AR predictions, `auto` selects AlphaFold2-multimer v2 with templates on a Colab Tesla T4 with at least 4 GiB of free GPU memory. The threshold leaves headroom above the 3,083 MiB observed in the guided run. A resumed run keeps the selected engine. Saved structures and archival measurements are available on CPU. ESMFold2-Fast remains experimental. The all-JapanFold comparison reached ρ = 33/35 against the experimental order and placed Nb80 fifth. The six-candidate qualification gate requires 180 structures, 360 measurements, ρ of at least 29/35, and unique first and last places for Nb6B9 and Nb80. [Benchmark results](implementation-status.md#japanfold-benchmark-and-ranking)

## Fold on JapanFold

APPRAISE can send protein-only single-binder assessments and pairwise competitions to JapanFold from a CPU Colab session or Python. The notebook supports separate physical chains in Advanced. Choose a **JapanFold prediction model** in the main form. The Python `japanfold_model` and CLI `--japanfold-model` options accept `esmfold2-fast`, `esmfold2` (Standard), `opendde-v2` (OpenDDE v2) or `mol1` (Mol-1). The last two use JapanFold’s MSA service. [JapanFold model limits](https://japanfold.aiand.com/docs/models-and-limits/) APPRAISE submits one sample per provider job and validates the returned model, settings, chains, and native confidence before scoring. The historical ESMFold2-Fast recommendation remains experimental. [JapanFold prediction API](https://japanfold.aiand.com/docs/predictions/) · [APPRAISE benchmark](implementation-status.md#japanfold-benchmark-and-ranking)

### Run in Colab

1. Add your key as `JAPANFOLD_API_KEY` in **Colab Secrets** and grant the notebook access to that secret. The **How to set up a JapanFold API key** control under **JapanFold (paid)** opens step-by-step instructions. [Written instructions](binder-ranking.md#preview-compute)
2. Paste or upload your receptor and binders, select **JapanFold (paid)**, choose a prediction model, and enter the parallel job limit and USD cap. The cap starts at zero.
3. Click **Preview run** to inspect the estimated JapanFold charge and time, then **Rank binders**. APPRAISE monitors the predictions and displays the rankings and confidence automatically.

Use a persistent checkpoint directory for runs that may span Colab sessions. JapanFold continues accepted jobs independently of Colab. After a disconnect, reconnect, reopen the same run directory using the same workflow and model, and rerun the notebook to retrieve results and finish APPRAISE analysis. [Open Colab](https://colab.research.google.com/github/xz-ding/APPRAISE/blob/main/Colab_APPRAISE.ipynb) · [JapanFold authentication](https://japanfold.aiand.com/docs/authentication/)

### Run from Python or a command

Set `JAPANFOLD_API_KEY` in the process environment. Python callers can also pass an in-memory key as `run(config, japanfold_api_key=key)` or `resume(directory, japanfold_api_key=key)`. APPRAISE keeps the key out of run files and command-line arguments.

```python
from appraise.runner import RunConfig, preflight, run

config = RunConfig(
    example="b2ar-two",
    engine="japanfold",
    predictions_per_input=1,
    output_dir="runs/japanfold-example",
    japanfold_model="esmfold2-fast",
    japanfold_max_parallel_jobs=2,
    japanfold_max_spend_usd="0.25",
)

print(preflight(config)["japanfold"])

def progress(event):
    if "japanfold" in event:
        state = event["japanfold"]
        print(state["ready"], state["running"], state["settled_micros"])

result = run(config, progress=progress)
```

```sh
python -m appraise run --example b2ar-two --engine japanfold --predictions-per-input 1 \
  --japanfold-max-parallel-jobs 2 --japanfold-max-spend-usd 0.25 --output runs/japanfold-example
python -m appraise resume --run-dir runs/japanfold-example
```

Add `--preview` for a read-only estimate. If the cap blocks a later submission, set `--japanfold-max-spend-usd` on the same `resume` command to authorize a new cap for that run. Change `--japanfold-max-parallel-jobs` the same way. Existing jobs keep their identities and reservations. Use a new run directory for a different input panel, model, or seed.

### Billing and recovery

If a previous release rejected a JapanFold archive after prediction, reopen the current notebook and enter the project’s run folder in **Advanced settings and saved projects → Resume project**. Use the same JapanFold account and the original run cap. Preview and resume to retrieve the accepted jobs and their receipts. Keep the project directory intact so APPRAISE can match those jobs. The same recovery is available from Python with `resume(directory)`.

**JapanFold (ai&) charges the JapanFold account for actual processor time.** The preview labels the recent provider usage estimate separately from the larger reservation based on the documented job watchdog and processor-hour rate. The reservation keeps each queued, running, or unsettled job within APPRAISE’s local launch budget. The cap controls new submissions from this run directory. JapanFold meters and settles the charge on its own account. Charges from other clients are outside this calculation. APPRAISE stops submitting if a receipt exceeds its reservation. [JapanFold pricing and limits](https://japanfold.aiand.com/docs/models-and-limits/#limits) · [Job usage receipts](https://japanfold.aiand.com/docs/jobs/#the-job-object)

The result includes the job IDs, ready/queued/running counts, and `cap_micros`, `settled_micros`, and `reserved_micros` in millionths of a US dollar. Each job’s original archive and billing receipt are saved under `japanfold/`. If a submit response is lost, APPRAISE keeps its reservation and looks for the exact original job on resume. Provider failures and partial deliveries leave the validated measurements available as `partial_measurements.csv` when coverage permits. The full ranking appears after the complete panel passes validation. During a long run, APPRAISE refreshes the account and provider quote hourly and continues under the original cap. Accepted jobs retain their reservations. The notebook shows ready, running and queued counts alongside settled and reserved USD. [JapanFold jobs and retention](https://japanfold.aiand.com/docs/jobs/)

## Files and failures

Each run writes `run_manifest.json`, `result.json` and `run.log`. Completed rankings include `measurements.csv`, `ranking.csv` and `heatmap.png` with SHA-256 hashes. Per-model checkpoint files retain the source identity, observed chain IDs, checksum and both candidate measurements. Resuming checks the source and measurement bytes before reusing them. Individual prediction logs and setup logs identify installation, engine or quantification failures.

The default score matrix uses blue for positive scores, red for negative scores, and a neutral midpoint at zero.

The command exits with 0 for a complete run, 1 for failure, 3 for an external or qualification block and 130 for an interruption. An incomplete result identifies its stage, active input, counts, error and next action. Invoke `resume` after restoring the dependency or destination. A changed configuration gets a separate run directory. Historical measurements include only the first 70 residues in their sequence field. Newly quantified structures record all 120.
