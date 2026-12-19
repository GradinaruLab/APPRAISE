# Rank your binders against one receptor

Open the notebook and run **Start APPRAISE**. Paste or upload your sequences, choose a compute provider and a prediction model, and click **Preview run**. Review the workload, time and billing estimate, then click **Rank binders**. The same run monitors predictions, measures the structures and displays the results. [Open Colab-APPRAISE](https://colab.research.google.com/github/xz-ding/APPRAISE/blob/main/Colab_APPRAISE.ipynb)

## Sequences

Paste the amino-acid sequence of the exact receptor construct or upload one named FASTA record. For binders, upload or paste a multi-FASTA with one record per candidate, or a CSV with the columns `name,sequence`. Original APPRAISE candidate CSV headers `peptide_name,peptide_seq` work too. Use unique names and one-letter standard amino-acid codes. A single candidate receives an individual APPRAISE score. Two or more candidates receive a competitive ranking.

To try the workflow first, choose **Load an example** beneath the uploads. The two-nanobody starter and six-nanobody paper benchmark fill in the sequences and scoring settings. Leave **Use the paper’s saved predictions** checked, click **Preview run**, then **Rank binders**. Clear the checkbox to select a provider and predict fresh structures. **My own sequences** restores your previous inputs and settings. [Example data and expected ranks](nanobody-runner.md)

The **Receptor scoring** menu in **Advanced settings and saved projects** offers the following options. The three numbered options use the corresponding APPRAISE scoring functions from the paper. [APPRAISE paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11184338/)

| Option | Terms in the score | What you supply |
|---|---|---|
| Sequence only (default) | Energetic contacts and clashes plus pocket depth | Receptor sequence. APPRAISE fits the minor radius from the modeled receptor Cα coordinates. |
| Scoring v1.0 (ΔB₀) | Energetic contacts and clashes | Receptor sequence |
| Scoring v1.1 (ΔB₁) | Scoring v1.0 plus the binding angle | Receptor sequence and membrane anchor |
| Scoring v1.2 (ΔB₂) | Scoring v1.1 plus pocket depth | Receptor sequence and membrane anchor. APPRAISE can calculate the dimensions automatically. |

The **Anchor** menu defaults to **Do not consider anchor**. Choose **C-term**, **N-term** or **Specific residue** to include the binding angle. Only **Specific residue** opens a box for the position. Adding an anchor switches the score to v1.2 with pocket depth, or v1.1 without it. Removing the anchor removes the angle term.

**Receptor dimensions** appears when the score uses pocket depth. Choose the source that fits your inputs.

- **Fit each modeled receptor from Cα coordinates** is the sequence-only default. APPRAISE estimates the minor radius from each model as the square root of five times the smallest eigenvalue of the receptor Cα population covariance.
- **Automatic · HullRad from competition models** uses the receptor with the highest mean receptor pLDDT across the panel. It uses one set of dimensions for all comparisons and requires no extra folding jobs. The receptor in a complex can differ from a separately predicted monomer.
- **Upload a receptor-only model · HullRad (paper method)** accepts one complete PDB or mmCIF matching the receptor sequence. Use the top-ranked ColabFold monomer for the published method. The preview shows the maximum dimension (Dmax), axial ratio (P) and minor radius (Dmax ÷ 2P). [Methods in the paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11184338/) · [HullRad v8.1](https://github.com/fleming12/hullrad.github.io/blob/master/HullRadV8.1.py)
- **Enter dimensions manually** accepts all three values for the same construct. Enter lengths in ångströms.

For a multichain construct, enable **Allow physical chains** in Advanced and use a colon between each chain within that record. Each binder record still denotes one candidate. Folding and confidence reporting use the separate physical chains. Geometric scoring treats each binder and the receptor as separate groups. For a multichain receptor, enter a numbered anchor using the order and lengths of the chains in your record, beginning at 1.

## Preview compute

Fresh predictions start at seed **42**. To use a different starting seed, set **Starting seed** in Advanced, pass `seed=` to `RunConfig`, or use the CLI `--seed` option. Resuming a project reuses its recorded settings.

**For your first run, we recommend 50 binders or fewer.** APPRAISE accepts larger panels. Each distinct pair is modeled in both orders with five predictions per order by default. Two binders need 10 predictions, 10 need 450, and 50 need 12,250. The preview shows the exact count for your settings. For more than 10 binders, we strongly recommend parallel **JapanFold ESMFold2-Fast** for speed. On a single Colab GPU, speed depends on the hardware and input. ESMFold2-Fast is experimental for ranking accuracy. It finished the published six-binder comparison with the weakest experimental binder fifth. [Validation record](implementation-status.md#japanfold-benchmark-and-ranking)

Select **JapanFold (paid)** or **Colab GPU**, then choose the **prediction model** above Advanced. Only the selected provider’s controls appear. Colab GPU starts selected. For saved predictions, imported structures and resumed projects, APPRAISE already knows which data to use.

**JapanFold prediction model** offers ESMFold2-Fast, ESMFold2 Standard, OpenDDE v2 and Mol-1. OpenDDE v2 and Mol-1 use the provider’s multiple sequence alignment service. JapanFold sets limits on the total length of each complex. APPRAISE checks the live catalog at preview. The spending cap starts at USD 0.

**Colab prediction model** offers AlphaFold2-multimer v2 and ESMFold2-Fast. Before entering sequences, open **Runtime → Change runtime type → Hardware accelerator**, select an available GPU and click **Save**. Run **Start APPRAISE** again. Changing runtimes can clear files and form entries.

For stability on longer runs, choose JapanFold or a paid Colab plan. Google charges for paid Colab compute and assigns available GPUs. A free GPU can work for shorter jobs. JapanFold bills the API-key owner's account for its workers. The JapanFold option runs from a Colab CPU runtime. [Colab plans](https://colab.research.google.com/signup) · [Google's availability and usage FAQ](https://research.google.com/colaboratory/faq.html#resource-limits) · [JapanFold model limits and costs](https://japanfold.aiand.com/docs/models-and-limits/)

<details>
<summary>How to set up a JapanFold API key in Colab</summary>

1. Open the JapanFold account page. Sign in with your email and the six-digit code. Your first sign-in creates an account. [JapanFold account and API keys](https://japanfold.aiand.com/account/token)
2. Copy the API key when JapanFold displays it. Returning users can create and name a new key on the same page. JapanFold displays each new key once. [JapanFold authentication guide](https://japanfold.aiand.com/docs/authentication/)
3. In Colab’s left sidebar, open **Secrets** (the key icon) and select **Add new secret**. Set **Name** to `JAPANFOLD_API_KEY` and paste the key into **Value**.
4. Turn on **Notebook access** for that entry. Back in APPRAISE, select **JapanFold (paid)**, choose a prediction model, set a parallel job limit and USD spending cap, and click **Preview run**.

</details>

| Colab GPU | When to choose it | Illustrative CU/hour | Estimated time for 10 AF2 models | Estimated compute units |
|---|---|---:|---:|---:|
| T4, 15 GiB | Short complexes comparable to the measured 554-residue case | 1.07 | 48–105 min | 0.85–1.87 |
| L4, 22.5 GiB | More GPU memory for a larger complex | 1.54 | 48–105 min | 1.22–2.70 |
| A100, 40 GiB | Long complexes or a job that exceeds L4 memory | 5.30 | 48–105 min | 4.20–9.28 |

These are planning estimates. The timing uses the observed T4 medians of 5.0 minutes per AlphaFold2 structure and 5.7 minutes per local ESMFold2-Fast structure, plus setup and a runtime allowance. Above 554 residues the preview adds a quadratic length allowance. L4 and A100 use the same T4-based time allowance until measured on those GPUs. The CU/hour examples are published observations from individual assignments. Check the live rate in Colab **Resources**. Hardware, queueing, session lifetime, MSA service load and protein length can change elapsed time. [APPRAISE T4 measurements](implementation-state.json) · [Observed Colab CU/hour rates](https://github.com/jouyang4/AgenticColab#readme)

For JapanFold, set a USD cap and a maximum number of parallel jobs. The preview multiplies JapanFold's recent 90th-percentile cost per prediction by your model count. Its time estimate uses the provider's rate, available parallel reservations, and a queue and scoring allowance. For example, a measured 10-model, 554-residue ESMFold2-Fast run with two parallel jobs took 198 seconds after launch. JapanFold estimated **$0.019000** and charged **$0.012311** against a **$0.25** cap. Your preview uses the current catalog, and the final amount comes from settled receipts. Add your API key in Colab Secrets as `JAPANFOLD_API_KEY` and grant this notebook access. [Measured run](implementation-status.md#direct-japanfold-support-in-appraise-150) · [JapanFold authentication](https://japanfold.aiand.com/docs/authentication/)

For longer runs, choose **Save resumable project in Google Drive** at preview. A connected runner refreshes JapanFold pricing hourly and continues automatically under the same cap. The notebook records accepted jobs, structures, charge receipts and scoring progress. After a disconnect, open the notebook, enter the saved project path in **Advanced → Resume project** and preview. Use the same JapanFold account. Reopening the same project retrieves work already submitted.

## Read the results

- **Ranked table and comparison coverage.** Check each binder's observed and planned opponents and the number of competitive models. A one-binder assessment shows the individual score and zero opponents.
- **Score matrix.** Both axes follow rank order. Blue means the row binder has positive mean ΔB against the column binder, red means negative, and gray marks a missing matchup. The symmetric color scale is centered on zero. The matrix CSV retains the numerical values.
- **Follow-up CSV.** Select binders in the results and download their names, original sequences, ranks, scores and comparison counts. You can also download the entire ranking and matrix.
- **Per-model confidence.** Open the detailed competition results for each physical chain's role, mean Cα pLDDT (0–100), native chain pTM (0–1), and native chain-to-rest ipTM (0–1), where supplied. The binder-to-receptor pair ipTM has its own column. For multichain receptors it averages directed scores to each receptor chain. Individual chain-pair values are downloadable. Global complex pTM and ipTM have their own columns.
- **Whole-complex statistics.** Each distinct-pair model contributes once to the mean Cα pLDDT and native complex pTM and ipTM, including tied models. Each value lists the number of models supplying it.
- **Winner and loser statistics.** In each non-self competitive model the binder with the higher individual APPRAISE B score wins. Each decisive model contributes once to each outcome. The summary gives mean pLDDT, pTM, chain-to-rest ipTM and binder–receptor pair ipTM, with the number of available and eligible models for every mean. Ties and singleton models have no winner or loser. For a multichain binder, pLDDT is residue-weighted and the TM metrics are averaged across the binder's physical chains. An incomplete group contributes no value for that metric.

Local ESMFold2 can supply both chain-to-rest and directional pair ipTM. JapanFold's observed ESMFold2 output supplies chain pTM and directional chain-pair ipTM. For JapanFold OpenDDE v2 and Mol-1, APPRAISE maps the provider’s zero-based chain numbers to the verified physical chain order. Where available, APPRAISE also checks the per-chain pTM values in the native summary before using its chain-to-rest ipTM. Resume a saved project in APPRAISE 1.8.2 or newer to refresh these tables without repeating completed predictions. ColabFold's extra-pTM output supplies per-chain pTM and a symmetric interface ipTM. When an engine omits a metric the table shows it as unavailable and the CSV leaves it blank. A structure file with native pLDDT can be scored without a TM sidecar. For external files, place a native confidence dictionary next to the model as `<model stem>.confidence.json`. Matching ColabFold scores files are also recognized. [AlphaFold confidence definitions](https://github.com/google-deepmind/alphafold3/blob/main/docs/output.md) · [ColabFold extra metrics](https://github.com/sokrypton/ColabFold/blob/84c27d9cc500489fd9b97545d2325b9d00f251d5/colabfold/alphafold/extra_ptm.py)

## Local GPU implementations

In APPRAISE 1.9.0, select a **Colab prediction model** and open **Advanced settings and saved projects → GPU implementation**. The preview identifies the implementation before the first prediction.

| Colab prediction model | Default for your own sequences | Other GPU implementation |
|---|---|---|
| AlphaFold2-multimer v2 | Fused kernels | Original JAX |
| ESMFold2-Fast | Original JAX | Native CUDA · experimental, ESM-C 6B |

The paper examples start on Original JAX when you uncheck the saved predictions option. To reproduce a published ranking, use the saved predictions or measurements. New GPU calculations can change structures, confidence and ranks. Resume keeps the implementation in the project manifest. To switch implementations, preview a new project.

- **AlphaFold2** keeps the v2 weights, templates, alignments, recycles and model order. [ColabFold selects fused kernels for the GPU](https://github.com/sokrypton/ColabFold#faster-predictions-with-fused-kernels) and can fall back to XLA. A local JAX cache can save compilation time for repeated shapes. The [standalone CUDA port](https://github.com/sokrypton/colabfold-cuda/blob/7ce5b8da10208c9011771d6c12215987fa8bc6e8/af2/README.md) currently offers Multimer v3. Switching to those weights would change APPRAISE's model.
- **ESMFold2-Fast** uses the [released 6B Fast checkpoint](https://github.com/sokrypton/colabfold-cuda/blob/7ce5b8da10208c9011771d6c12215987fa8bc6e8/ef2/README.md) with 10 recycles, 15 scheduled sampling steps and one prediction per seed. First use verifies the two pinned source archives, builds `cf-ef2` and downloads about 6.5 GB of weights. Allow several minutes for setup. Linux needs a T4 or newer, a compatible CUDA toolkit with nvcc and cuBLAS, g++ with C++17 support, bash, curl, tar, gzip and libzstd. If setup fails, use Original JAX in a new project.

For repeated accelerated AlphaFold2 predictions, APPRAISE asks ColabFold for alignments and templates once per chain order. Each model still produces its own structure and confidence file. APPRAISE discards the input features when the order finishes. After a restart it prepares them again only for orders with missing predictions.

The preview uses the original JAX timing data for AlphaFold2. For native ESMFold2-Fast it budgets about 1.1 minutes per 554-residue prediction plus a one-time allowance of 10–30 minutes for setup and downloads. These are estimates. The [upstream speed comparison](https://sokrypton.github.io/colabfold-cuda/) includes a single-chain AlphaFold2 forward pass. End-to-end time also includes setup, any alignment and template searches, repeated modeling and scoring. JapanFold controls the software on its own servers. Local settings have no effect on JapanFold jobs or prices.

The native CUDA summary reports symmetric chain-pair ipTM. Each per-chain ipTM describes that chain against the rest of the complex. [Measured timings and validation](implementation-status.md#local-gpu-acceleration-in-appraise-190)

## Use the same runner from Python

Install `appraise[structures]`. Write a binder CSV with `peptide_name,peptide_seq` columns and a one-row receptor CSV with `receptor_name,receptor_seq,scoring_mode` (use `soluble` for sequence-only scoring).

For local GPU prediction, set `engine="colabfold"` or `engine="esmfold2-fast"` and `acceleration="auto"`, `"fast"` or `"standard"` in `RunConfig`. On the command line use `--acceleration` with the same values. The original `--engine auto` fallback stays on the verified JAX path. Local ColabFold needs [ColabFold 1.6.3](https://github.com/sokrypton/ColabFold/tree/84c27d9cc500489fd9b97545d2325b9d00f251d5) with its AlphaFold dependencies and GPU JAX. Native ESMFold2-Fast needs only `appraise[structures]` and the system tools above. Use a different output directory for each implementation.

```bash
python -m appraise run --example custom --engine esmfold2-fast --acceleration fast \
  --candidates-csv binders.csv --receptor-csv receptor.csv --output local-cuda --preview
```

Remove `--preview` to run. The following Python example uses JapanFold. Supply your key through the environment or pass `japanfold_api_key` to `run`.

```python
from appraise.runner import RunConfig, preflight, run

config = RunConfig(
    example="custom", engine="japanfold", candidates_csv="binders.csv",
    receptor_csv="receptor.csv", output_dir="my-ranking",
    japanfold_model="esmfold2-fast", japanfold_max_parallel_jobs=2,
    japanfold_max_spend_usd="0.50",
)
print(preflight(config)["japanfold"])
result = run(config)
print(result["status"], result["paths"])
```

The command-line equivalent supports `--preview` before submission and `python -m appraise resume --run-dir my-ranking` for recovery. [CLI and saved-structure options](nanobody-runner.md#run-your-own-pairwise-panel)
