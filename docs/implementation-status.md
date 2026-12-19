# APPRAISE release and validation record

## Local GPU acceleration in APPRAISE 1.9.0

The [PyPI wheel and source distribution](https://pypi.org/project/appraise/1.9.0/) matched the SHA-256 hashes from the [release workflow](https://github.com/xz-ding/APPRAISE/actions/runs/50417913628). The installed public wheel reproduced the two- and six-nanobody rankings from saved data. Both ranking CSVs matched the tested files byte for byte and were unchanged after resume. The [Colab launcher](https://colab.research.google.com/github/xz-ding/APPRAISE/blob/abcfbcfc91fd2a30af4e2e8793f25daf8f63fbb7/Colab_APPRAISE.ipynb) installs 1.9.0.

On December 18, 2026, the [GPU candidate](https://github.com/xz-ding/APPRAISE/pull/27) was tested on a free Colab Tesla T4 with Python 3.13.18, CUDA 13.0 and the public three-chain, 554-residue β₂AR example. No JapanFold jobs were submitted.

### AlphaFold2-multimer v2

ColabFold 1.6.3 ran model 1 at seed 42, with templates and three recycles. The original JAX control used the same alignment and template inputs as the fused run. The two ColabFold configuration files differed only in `use_fast_kernels`. The first-order model times below come from ColabFold’s own timer. The public alignment service, template retrieval and APPRAISE analysis add time outside this measurement.

| Implementation | Model time | Mean pLDDT | pTM | ipTM |
|---|---:|---:|---:|---:|
| Original JAX | 260.7 s | 87.4 | 0.701 | 0.566 |
| Fused kernels | 130.9 s | 87.7 | 0.703 | 0.573 |

This single matched model ran 1.99× faster. The [standalone CUDA case study](https://sokrypton.github.io/colabfold-cuda/) uses a different, single-chain AlphaFold2 workload. APPRAISE keeps Multimer v2 and enables [ColabFold’s fused kernels](https://github.com/sokrypton/ColabFold#faster-predictions-with-fused-kernels).

The seed-42 check with one prediction in each order finished in 1,049.5 s including the weight download, live searches, model execution and scoring. The reverse order took 82.1 s in the model timer. Both structures and both confidence records passed their hash checks. APPRAISE produced four measurements, ranked Nb6B9 ahead of Nb80 and wrote the coverage and matrix files. ColabFold supplied per-chain pTM and pairwise ipTM. Its unavailable chain-to-rest ipTM stayed blank.

### Native ESMFold2-Fast

The [pinned CUDA port](https://github.com/sokrypton/colabfold-cuda/blob/7ce5b8da10208c9011771d6c12215987fa8bc6e8/ef2/README.md) ran the released 6B Fast checkpoint. The int8 Fast weights and language-model adapter have matching file digests in both upstream revisions. Independent sampling implementations can give different structures even at the same seed.

The first check used one prediction per order at seed 42. Both structures passed verification with chains A, B and C. All six chain rows had pLDDT, pTM and ipTM. APPRAISE generated the four measurements, ranking, coverage, matrix and confidence tables automatically. The first prediction took 263.4 s including weight downloads and the reverse order took 56.2 s with the weights cached. Peak observed GPU memory was 10,247 MiB. The initial build took 787 s. Skipping two unused input tools reduced the observed build to 532 s. These were separate builds on the same VM with other work in progress.

The one-prediction-per-order check ranked Nb80 first. With five predictions per order at seeds 0–4, native CUDA ranked Nb6B9 first, as in the [earlier T4 JAX run](implementation-state.json). Both the number of predictions and seed changed between the short check and the ten-model run.

| T4 run with weights cached | Time after setup | Median model command | Observed peak GPU memory | Nb6B9 ΔB |
|---|---:|---:|---:|---:|
| [Original JAX](results/colab-t4-esmfold2-fast-b2ar-two-ranking.csv) | 3,532.61 s | 343.73 s | 11,333 MiB | 29.92 |
| [Native CUDA](results/colab-t4-native-esmfold2-fast-b2ar-two-ranking.csv) | 548.76 s | 48.64 s | 10,247 MiB | 15.79 |

This was a 6.44× difference in elapsed time across separate Colab sessions. Both timings exclude setup. All ten native structures were distinct and passed chain and checksum checks, yielding 20 measurements. All 30 chain rows had pLDDT, pTM and ipTM. Resuming with the GPU hidden kept the run ID, all structure verification timestamps and the ranking file's SHA-256 unchanged. The two-binder test does not establish panel-wide accuracy or identical scores.

For fresh jobs, [choose a local GPU implementation](binder-ranking.md#local-gpu-implementations). Use the archived measurements to reproduce the paper's ranking.

## JapanFold chain confidence in APPRAISE 1.8.2

APPRAISE now maps JapanFold’s numeric chain indices to the verified physical chain order for OpenDDE v2 and Mol-1. It checks that the native summary and normalized per-chain pTM agree before using the native chain-to-rest ipTM. To fill missing values in a previous result, resume the same project.

In Colab, the 1.8.2 PyPI package reanalyzed the four existing predictions below without any new submissions. All 32 checked entries agreed with JapanFold’s native summaries within 0.000001. These comprised 12 chain pTM values, 12 chain-to-rest ipTM values and eight binder–receptor pair ipTM values. Both ranking CSVs and all four source archives retained their original SHA-256 hashes. The original job IDs and receipt amounts were unchanged.

Both PyPI downloads matched the tested artifacts. [Notebook revision](https://colab.research.google.com/github/xz-ding/APPRAISE/blob/ce4254c0ff414cf21ff8f675e2428620bc878607/Colab_APPRAISE.ipynb) · [Package changes](https://github.com/xz-ding/APPRAISE/pull/25) · [PyPI](https://pypi.org/project/appraise/1.8.2/) · [Release verification](https://github.com/xz-ding/APPRAISE/actions/runs/48917614755)

## JapanFold archive compatibility in APPRAISE 1.8.1

The public Colab notebook submitted two models per method for the published two-binder example on December 11, 2026. Each test used seed 42, one prediction per order and up to two parallel jobs. These are integration checks. A pair of predictions cannot establish ranking accuracy across the six-binder benchmark.

| JapanFold prediction model | Preview estimate | JapanFold charge from two settled receipts | Run cap |
|---|---:|---:|---:|
| Mol-1 | $0.013400 | $0.036009 | $0.25 |
| OpenDDE v2 | $0.034000 | $0.026033 | $0.25 |

All four predictions succeeded. The original 1.8.0 reader stopped before scoring because the archives also contained three provider files under the requested seed. Version 1.8.1 accepts those filenames and still requires the normalized structure, confidence arrays and matching results. **Resume the original project** if this happened to you. [Recovery instructions](nanobody-runner.md#billing-and-recovery)

Resuming with the 1.8.1 package in the same Colab session retrieved all four original jobs. Each method produced two models, four measurements and a complete one-opponent ranking. Mol-1 placed Nb80 first (+66.74 mean ΔB). OpenDDE v2 placed Nb6B9 first (+119.46 mean ΔB). The combined settled charge remained $0.062042. The detailed tables showed missing per-chain TM scores because the provider used numeric keys for these two models.

The PyPI wheel and source archive matched the tested release files. [Fix](https://github.com/xz-ding/APPRAISE/pull/24) · [PyPI](https://pypi.org/project/appraise/1.8.1/) · [Verification workflow](https://github.com/xz-ding/APPRAISE/actions/runs/48916085157)

## Compute choices and receptor dimensions in APPRAISE 1.8.0

JapanFold appears first and the spending cap starts at USD 0. Colab GPU remains selected initially. The form asks for a prediction model before Advanced and shows the controls for the selected provider. The example loader separates reanalysis of saved results on CPU from new predictions. [Notebook revision](https://colab.research.google.com/github/xz-ding/APPRAISE/blob/cb21ba5bff6849e71d2f31aafceee662f93cdda9/Colab_APPRAISE.ipynb) · [Binder ranking guide](binder-ranking.md)

The local form accepted 51 binders and previewed 12,750 models without submitting any jobs. Both archived examples reproduced their expected orders. Receptor dimensions matched HullRad v8.1 and agreed between PDB and mmCIF for the same receptor chain. The geometric check used chain D of one saved complex. The published dimensions came from a separate receptor-only model. [Paper methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC11184338/#sec4.2.2)

The OpenDDE v2 and Mol-1 regression tests checked provider-specific settings and archive formats with simulated responses and real saved structures through ranking and resume. Pricing and length checks used the public JapanFold catalog. The public PyPI wheel and source archive matched the release workflow’s tested SHA-256 digests. [Package changes](https://github.com/xz-ding/APPRAISE/pull/22) · [PyPI](https://pypi.org/project/appraise/1.8.0/) · [Release checks](https://github.com/xz-ding/APPRAISE/actions/runs/48912775390)

## Example presets and receptor scoring in APPRAISE 1.7.0

The notebook opens on **My own sequences**. **Advanced settings and saved projects → Receptor scoring** lists **Scoring v1.0**, **Scoring v1.1** and **Scoring v1.2** alongside the sequence-only default. Regression checks compared the individual and competitive scores for all three choices with the original functions on the published β₂AR measurements. Fresh predictions use starting seed 42. The JapanFold option includes an expandable account, API key and Colab Secrets guide. [Binder ranking guide](binder-ranking.md) · [Package changes](https://github.com/xz-ding/APPRAISE/pull/20)

Both **Load an example** presets ran through **Preview run → Rank binders** on a standard Colab CPU with the public PyPI package. The starter measured ten published structures, produced 20 observations and ranked Nb6B9 (+39.32 mean ΔB) above Nb80 (−39.32). The six-binder benchmark scored 360 published observations from 180 models. Its order was Nb6B9, Nb6A5, Nb6A9, Nb6A10, Nb6B11, Nb80, with five of five distinct opponents observed for each binder. These two checks submitted zero folding jobs and incurred **USD 0** in JapanFold charges. The public wheel and source archive matched the tested SHA-256 digests. [Verified notebook revision](https://colab.research.google.com/github/xz-ding/APPRAISE/blob/46ac318cfe72f5bce4b3e235012e0b6157107708/Colab_APPRAISE.ipynb) · [PyPI release](https://pypi.org/project/appraise/1.7.0/) · [Release workflow](https://github.com/xz-ding/APPRAISE/actions/runs/46330851886)

## Custom binder ranking in APPRAISE 1.6

The root notebook opens on an empty receptor and binder panel. Preview shows workload, GPU and provider estimates, and offers Drive checkpoints. Ranking displays comparison coverage, the signed score matrix, and a selectable follow-up CSV. Each competitive structure has a row for every physical chain, with native confidence values and counts for each summary. Detailed controls are available under Advanced. [Open Colab-APPRAISE](https://colab.research.google.com/github/xz-ding/APPRAISE/blob/main/Colab_APPRAISE.ipynb) · [Binder ranking guide](binder-ranking.md)

On November 29, 2026, the public 1.6.1 notebook accepted a pasted receptor FASTA and binder CSV for the two published β₂AR nanobodies. This test used the default sequence-only scoring, two parallel JapanFold ESMFold2-Fast jobs and five predictions per chain order. In 222.464 seconds, APPRAISE generated 10 models, 20 measurements and a ranking with complete comparison coverage. Nb6B9 ranked first (mean ΔB +32.94) and Nb80 second (−32.94). JapanFold estimated USD 0.019000 and charged **USD 0.012582** across ten closed receipts against a **USD 0.25 cap**. Reopening the project preserved all ten receipts and the ranking. The shortlist export contained Nb6B9 and its original 120-residue sequence. [Tested public notebook](https://colab.research.google.com/github/xz-ding/APPRAISE/blob/2b6888a520a912bcbe356dd65e6316fea482e140/Colab_APPRAISE.ipynb) · [Ranking CSV](results/colab-custom-b2ar-two-ranking.csv) · [Run record](implementation-state.json)

All ten models reported whole-complex confidence, with mean pLDDT 81.852, pTM 0.647 and ipTM 0.389. Mean binder-to-receptor pair ipTM was 0.415 for winners and 0.119 for losers. JapanFold supplied native chain pTM and directed pair ipTM for these models. Chain-to-rest ipTM was unavailable for all ten. The detailed results contained 30 physical chain rows. This sequence-only interface check and the paper’s six-nanobody benchmark use different scoring configurations. [Per-chain CSV](results/colab-custom-b2ar-two-chain-results.csv) · [Winner and loser confidence](results/colab-custom-b2ar-two-outcome-confidence.csv) · [Six-nanobody benchmark](#japanfold-benchmark-and-ranking)

APPRAISE 1.6.2 keeps completed results visible, reports live provider progress and refreshes JapanFold pricing during runs longer than an hour. In the same Colab session, the released 1.6.2 worker reopened all ten completed models with the API key withheld. The receipt set was identical and the additional charge was USD 0. Regression tests also exercised a multi-hour panel and a price increase that prevented further submissions under the original cap. [Package changes](https://github.com/xz-ding/APPRAISE/pull/18) · [PyPI](https://pypi.org/project/appraise/1.6.2/)

## Direct JapanFold support in APPRAISE 1.5.0

The shared runner and public notebook support JapanFold ESMFold2-Fast and Standard with an explicit run cap and parallel job limit. APPRAISE reserves against the provider's documented runtime, reconciles settled charges, and resumes using saved submission and job IDs. Verified results proceed to local APPRAISE scoring. [Implementation PR](https://github.com/xz-ding/APPRAISE/pull/8) · [JapanFold setup and billing](nanobody-runner.md#fold-on-japanfold)

The implementation read the live catalog and the response for an existing authorized job. A CPU Colab preview displayed the estimate, reservation, and zero spending cap. The tests used simulated job submissions and real local PyMOL scoring. An archived Fast prediction verified the native structure and confidence format. These checks added $0 in JapanFold charges. [Hosted tests](https://github.com/xz-ding/APPRAISE/actions/runs/46276112081) · [Publication workflow](https://github.com/xz-ding/APPRAISE/actions/runs/46276478383)

On November 29, 2026, the public 1.5.0 notebook ran both chain orders of the two-nanobody β₂AR example through JapanFold ESMFold2-Fast. With two parallel jobs and five predictions per order, the runner completed ten fresh structures, automatically scored 20 binder observations, and wrote the ranking and heatmap in 198 seconds after launch. Nb6B9 ranked first (mean ΔB +34.240831), and Nb80 ranked second (−34.240831). JapanFold estimated $0.019000 before submission and charged **$0.012311** across ten closed receipts against a **$0.25** cap. [Ranking CSV](results/colab-japanfold-esmfold2-fast-b2ar-two-ranking.csv) · [Run record and output checksums](implementation-state.json) · [Tested notebook revision](https://colab.research.google.com/github/xz-ding/APPRAISE/blob/c2811bfc35f00fb7995e6a9db73c33c23afebdb6/notebooks/Colab_APPRAISE.ipynb)

## APPRAISE 1.4.0 release audit

The November 28 audit compared canonical `main`, the release tag, both PyPI files, and the Colab results. APPRAISE 1.4.0 closes the custom-input gap in the earlier release. [Package PR](https://github.com/xz-ding/APPRAISE/pull/5) · [Colab activation PR](https://github.com/xz-ding/APPRAISE/pull/6) · [GitHub release](https://github.com/xz-ding/APPRAISE/releases/tag/v1.4.0) · [PyPI](https://pypi.org/project/appraise/1.4.0/)

| Area | Verified outcome |
|---|---|
| 0–1 · Scope, access, and persistence | Code, CI, tags, and publication use `xz-ding/APPRAISE`. The local user checkout retained its existing changes. The prior free T4 run lost its VM and restored 15 models and 30 measurements from six verified Drive archives on a fresh runtime. |
| 2 · Scientific reference | The installed 1.4.0 wheel reproduced the archived AlphaFold2-multimer result from 36 ordered inputs, 180 structures, and 360 rows. The historical Spearman ρ was 31/35. An independent re-score of the all-JapanFold panel reproduced ρ = 33/35 and Nb80 in fifth place. The last-place criterion still governs the recommendation. |
| 3 · Package and notebook repairs | Both released distribution files match the tested GitHub artifacts. Headless PyMOL, notebook, confidence, chain-order, and scoring regressions passed in CI. ColabFold 1.6.3 found `hhsearch` and `kalign`. The optional Amber lane completed an iteration-limited CPU relaxation on a three-chain structure using OpenMM 8.6.1. The retained alternate engine paths have the support labels documented in the guide. |
| 4 · Shared runner | A custom panel can use candidate and receptor CSVs, the exact-construct preset or explicit geometry, a selected engine, and declared sample counts. Both the candidate and the published notebook imported two models and produced four measurements, a ranking, and a heatmap. A 1.3.2 checkpoint reopened with both structure files and its ranking hash preserved. |
| 5 · Runtime and recommendation | Verified T4 runtime and format points for the Fast port are 344, 395 and 554 residues in three chains. The 1.4.0 worker reproduced all four measurements from the peptide and miniprotein archives. The public 1.3.2 notebook also completed a fresh, templates-enabled AlphaFold2-multimer run through ranking on a free T4. It produced ten distinct structures and 20 measurements in 51 minutes 29 seconds after setup with a sampled peak of 3,467 MiB. The released 1.4.0 runner also folded both 344-residue peptide control orders with the experimental Fast port on the same free T4, then produced four measurements, a ranking, and a heatmap. This check verifies runtime and file handling for those inputs. The all-JapanFold scientific comparison uses 180 structures from the same hosted implementation. The local Fast port retains its separate GPU evidence. |
| 6 · User experience | The focused first-run improvements include the guided sample, preflight, custom-input guide, shared settings, resume, command interface, actionable errors, geometry lookup, progress, and exact prediction counts. Both guided and manual score matrices keep blue for positive values and red for negative values. |
| 7 · Larger affinity benchmark | The SKEMPI 2.0 evaluation remains follow-up work. |
| 8 · Publication and public verification | `v1.4.0` was published through the existing Trusted Publisher. The canonical public notebook uses the tested PyPI package. Fresh Colab CPU installed it in 12.44 seconds and measured ten structures in 59.94 seconds. It displayed a ranking with Nb6B9 first and a signed heatmap. |

The release tag points to `2152029a8cec4d280e63c7e16c7ab4c099ce7569`. The tag allowlist originally contained only `v1.3.2`. Adding the exact `v1.4.0` tag allowed the upload job to reuse the verified files on its second attempt. The notebook activation merged at `7a1ca9289381e9dd7656fe3659a5d51a08fc4ae5`. Its CI recorded 48 passing tests and eight passing subtests. [Publisher run](https://github.com/xz-ding/APPRAISE/actions/runs/46158945514/attempts/2) · [Activation CI](https://github.com/xz-ding/APPRAISE/actions/runs/46159139287) · [Public notebook](https://colab.research.google.com/github/xz-ding/APPRAISE/blob/7a1ca9289381e9dd7656fe3659a5d51a08fc4ae5/notebooks/Colab_APPRAISE.ipynb)

The saved-structure example is the first-run default. For fresh predictions on the measured β₂AR T4 configuration, AlphaFold2-multimer v2 with templates is the recommendation. ESMFold2-Fast remains experimental. The JapanFold API workflow remains listed as a follow-up with its job monitoring and spending requirements. [Support and costs](nanobody-runner.md#fresh-predictions-and-interpretation) · [Custom inputs](nanobody-runner.md#run-your-own-pairwise-panel)

The audit and release used free resources. Total tracked spending was **$0.194861 of $20**, all from the original JapanFold benchmark. [Machine-readable record](implementation-state.json)

## APPRAISE 1.3.2 release record

Work started from `8898c203d35b51d64b4766342ed9a9a32630cc13` on canonical `main`. The package and notebook merged in separate pull requests. [Package PR](https://github.com/xz-ding/APPRAISE/pull/1) · [Notebook PR](https://github.com/xz-ding/APPRAISE/pull/2) · [Machine-readable checkpoint](implementation-state.json)

## Capabilities verified for APPRAISE 1.3.2

The notebook, noninteractive command and Python interface share the published β₂AR workflow. Each sample records the producer, input role and copy, observed chain IDs, structure and measurement hashes. Recovery tests cover interruptions, damaged files and changed chain metadata. The preview adapter requests one ESMFold2-Fast diffusion sample per seed and the fallback requests one AlphaFold2 checkpoint per prediction. The guided test case contains three protein chains and 554 residues. [Public notebook](https://colab.research.google.com/github/xz-ding/APPRAISE/blob/main/Colab_APPRAISE.ipynb) · [Usage](nanobody-runner.md)

| Evidence | Result |
|---|---|
| Published six-nanobody measurements | All 36 ordered inputs, 180 structures and 360 measurements represented. The APPRAISE 1.2 order is Nb6B9, Nb6A5, Nb6A9, Nb6A10, Nb6B11, Nb80. Spearman ρ against the experimental order is 31/35. |
| CPU structure-to-ranking run | Headless PyMOL measured the full chains from both directions in ten archived structures. All 20 perspectives were retained. Nb6B9 ranked first and Nb80 second. |
| Package | The wheel and source archive are built from a clean source export. The release check compares their package contents with source, installs the wheel outside the checkout, runs both examples and verifies resume. The hosted job retains the exact artifacts and their hashes. |
| Live free Colab | The built-in browser connected to a free Tesla T4 with 15 GiB VRAM and 12.67 GiB system RAM. Temporary checkpoint write and read-back passed. |
| AlphaFold2-multimer v2 | ColabFold 1.6.3 used templates and completed both input orders. It produced ten distinct 554-residue structures, 20 measurements, the ranked table and heatmap. Nb6B9 placed first. |
| ESMFold2-Fast | The v3.1.20 port with the streamed ESM-C loader completed both input orders. It produced ten distinct 554-residue structures, 20 measurements, the ranked table and heatmap. Nb6B9 placed first. |
| Six-nanobody comparison | JapanFold ESMFold2-Fast completed 36 ordered inputs, 180 distinct structures and 360 measurements. Spearman ρ was 33/35 against the experimental ranking. Nb80 finished fifth. The qualification gate requires sixth place. [Ranking](results/esmfold2-japanfold-b2ar-six-ranking.csv) |

The latest candidate passed 44 scoped tests and five subtests locally. The earlier candidate passed 40 scoped tests and five subtests on GitHub’s Linux runner. They cover the two notebooks, backend I/O, the nanobody workflow, and archived measurement parsing. They also test ties, missing coverage, ensemble identities, checksum recovery, and signed colors in the guided and manual score matrices. [Hosted CPU checks](https://github.com/xz-ding/APPRAISE/actions/runs/45877547525)

## Free-Colab validation

The original port exhausted host memory while loading ESM-C. Streaming the same weight records resolved that stage. The original model graph expected 447 features from a 451-feature checkpoint. The pinned v3.1.20 port contains the upstream shape fix. The first new ESMFold2-Fast model and the first AlphaFold2-multimer model both passed written-chain and native-confidence checks. [Upstream checkpoint fix](https://github.com/sokrypton/alphafold3/commit/d87fa1eacaf275847f69e7f3ea854c362985de18)

The ESMFold2-Fast run took 58 minutes and 53 seconds after setup, and sampled peak GPU memory was 11,333 MiB. All ten structures passed chain and hash verification. The pinned environment was newly installed in the session and reused the model weights and ESM-C disk cache built earlier in that runtime. The table, measurements, heatmap and manifest hashes match the live notebook. [Ranking CSV](results/colab-t4-esmfold2-fast-b2ar-two-ranking.csv) · [Runtime and file hashes](implementation-state.json)

The AlphaFold2-multimer v2 test resumed from the first saved structure using ColabFold alignments and templates prepared for the exact two inputs. The resumed segment took 36 minutes and 18 seconds, excluding this preparation. Sampled peak GPU memory was 3,083 MiB. After Colab reconnected to the same runtime, the first structure's checksum still matched and all ten structures and final artifacts passed verification. [Ranking CSV](results/colab-t4-alphafold2-multimer-b2ar-two-ranking.csv) · [Runtime and file hashes](implementation-state.json)

The T4 handled the measured 554-residue three-chain workload. The guided ESMFold2 timing implied about 17 T4 GPU hours for the 180-prediction panel. Colab's free usage limit interrupted the run after 18 structures and 36 measurements.

The six-nanobody run used `/content/appraise-local/b2ar/b2ar-six-esmfold2-fast` on the GPU runtime. The automatic approval review declined the Drive filesystem mount because it requested account-wide file access. Six checksum-verified checkpoint archives were saved through the Drive web editor under `My Drive/APPRAISE/b2ar`. The fresh CPU runtime verified all 45 restored structure, confidence and measurement files across the 15 saved samples. Those samples form the durable T4 checkpoint.

On November 26, Colab again declined a free T4 allocation because of the account's GPU usage limit. The pinned APPRAISE `resume` command on a fresh Colab CPU runtime reused three ordered inputs, 15 structures and 30 measurements under the original run ID. All 45 file hashes and the 15 completed sample records still matched. The command exited at prediction 16 with `gpu_unavailable`.

For a T4-only replay, restore the six archives from `001-001` through `011-015` in ascending order into the same run directory. Each Markdown file starts with a marker and JSON metadata, followed by a base64-encoded gzip archive and an end marker. Verify each archive against the SHA-256 in the execution record before unpacking it. The last archive supplies the run manifest for all 15 saved samples. Install APPRAISE at `9c7e2e9590d90b02c46d2cf00e3be904867452ee` with the tested ESMFold2-Fast environment and run `python -m appraise resume --run-dir /content/appraise-local/b2ar/b2ar-six-esmfold2-fast`. The saved run ID is `1771fadf-bdf3-422a-bec7-c7c12b8980bd` and the next prediction is 16. [Archive checksums](implementation-state.json)

In APPRAISE 1.3.2, the guided runner covered the exact published nanobodies, their subsets and their verified receptor construct. The small-protein checks below establish runtime and format evidence for two additional inputs. Broader custom receptors remain outside the guided runner's measured scope. Synthetic tests verify legacy ESMFold v1 export and recovery from exact source sequences. The manual notebook retains the existing advanced engines.

## Peptide and miniprotein runtime checks

On November 27, a free Colab Tesla T4 ran the released APPRAISE 1.3.2 adapter with the pinned ColabFold2 ESMFold2-Fast port 3.1.20. The T4 reported 15,360 MiB total VRAM and 14,913 MiB free at setup. System RAM was 12.67 GiB. The runtime used Python 3.13.16, NVIDIA driver 580.82.07, and driver-reported CUDA 13.0. Setup took 63.15 seconds, including 11.69 seconds for package installation and 42.66 seconds for the pinned weight and script cache. [Runtime and dependency details](implementation-state.json)

The test harness passed two deposited folding controls and the published 314-residue β₂AR construct to the released prediction and quantification functions. Chains A and B held the controls and chain C held the receptor. Each ordered input requested one diffusion sample at seed 0, ten recycles and fifteen sampling steps, with query-only input, int8 weights and XLA attention. [Chignolin](https://www.rcsb.org/structure/1UAO) · [Trp-cage TC5b](https://www.rcsb.org/structure/1L2Y) · [Villin HP35 N68H](https://www.rcsb.org/structure/1YRF) · [Crambin](https://www.rcsb.org/structure/1CRN) · [β₂AR sequence source](../appraise/examples/b2ar/SOURCE.md)

| Case | Control lengths | Total residues | Prediction command | Logged inference | Peak VRAM at 1 s | APPRAISE rows |
|---|---:|---:|---:|---:|---:|---:|
| Peptide | 10 + 20 | 344 | 542.25 s | 84.29 s | 11,331 MiB | 2 |
| Miniprotein | 35 + 46 | 395 | 160.12 s | 126.57 s | 11,331 MiB | 2 |

The prediction command includes model startup and feature preparation. Feature preparation, including ESM-C, took 442.50 seconds for the first case and 22.08 seconds for the later case. Both completed with XLA attention after the upstream optional Tokamax autotuner reported an MLIR API error.

Released APPRAISE reproduced four measurement rows and verified the exact chain sequences, finite coordinates and native pLDDT. Both archives contained complete PAE and contact probability arrays in chain order. Their SHA-256 checksums matched the live Colab exports. The measured points for the Fast port on T4 are 344 and 395 residues here and 554 residues in the earlier nanobody example. These are runtime and output-format measurements. The recommendation continues to follow the six-nanobody ranking criterion. This follow-up cost $0, bringing tracked plan spending to $0.194861 of the $20 cap. [Inputs, artifact hashes and timings](implementation-state.json)

## JapanFold benchmark and ranking

The first comparison combined 15 ColabFold2 preview structures with 165 JapanFold ESMFold2-Fast structures. The rerun replaced those first 15 structures with JapanFold predictions using the same settings and seeds as the other 165. All 36 ordered inputs retained seeds 0–4 and both candidate perspectives for every structure. JapanFold ran single-sequence Fast mode with one sample per seed, ten requested recycles, and fifteen requested diffusion steps. The provider logs recorded eleven trunk passes and eleven diffusion steps in all 30 batches. [JapanFold ranking](results/esmfold2-japanfold-b2ar-six-ranking.csv) · [Score matrix CSV](results/esmfold2-japanfold-b2ar-six-score-matrix.csv) · [Score matrix PNG](results/esmfold2-japanfold-b2ar-six-score-matrix.png) · [Earlier mixed ranking](results/esmfold2-mixed-b2ar-six-ranking.csv)

| Nanobody | JapanFold ESMFold2-Fast rank | Earlier mixed rank | Archived AlphaFold2-multimer rank | Experimental rank |
|---|---:|---:|---:|---:|
| Nb6B9 | 1 | 1 | 1 | 1 |
| Nb6A9 | 2 | 2 | 3 | 2 |
| Nb6A5 | 3 | 3 | 2 | 3 |
| Nb6B11 | 4 | 5 | 5 | 4 |
| Nb80 | 5 | 4 | 6 | 6 |
| Nb6A10 | 6 | 6 | 4 | 5 |

Spearman ρ against experiment was 33/35 (0.943) for the JapanFold panel, 29/35 (0.829) for the mixed panel, and 31/35 (0.886) for archived AlphaFold2-multimer. The JapanFold panel reached the correlation cutoff and placed Nb6B9 first. Nb80 moved from fourth to fifth. The qualification gate requires sixth place. ESMFold2-Fast remains experimental. The ColabFold2 preview also retains its separate free-Colab validation record.

JapanFold charged **$0.015712** for the 15 reruns and **$0.194861** in total for 2,698.25 processor-seconds across 30 settled receipts. The estimate for a future run of 180 similar predictions is **about $0.20**. JapanFold bills the actual processor time to the JapanFold account. [Estimated costs and billing](nanobody-runner.md#estimated-esmfold2-usage-costs) · [JapanFold pricing](https://japanfold.aiand.com/docs/models-and-limits/)

## Publication and public Colab

APPRAISE `1.3.2` was published through the approved GitHub Trusted Publisher. The `v1.3.2` tag points to `06bc9e024417c9fbbebf6250dd3e1991336f072a`. The two public downloads matched the tested workflow files byte for byte. A fresh PyPI install reproduced both CPU examples and resume. [PyPI release](https://pypi.org/project/appraise/1.3.2/) · [GitHub release](https://github.com/xz-ding/APPRAISE/releases/tag/v1.3.2) · [Publishing run](https://github.com/xz-ding/APPRAISE/actions/runs/45892092792)

| Published file | SHA-256 |
|---|---|
| Wheel | `5c0f05c74aafbe2355c09f4c53bf5f28f86bc2e3fa3dffb3a02fa661ad97b40b` |
| Source archive | `178b92e967a4680fadfde15df48aa864512cc60b7caa6327421f5cf33f3b5786` |

The canonical README links to the guided public notebook merged at `fdb8cd14dab4393cceb8588fc8ff3013ec8c51cd`. In a fresh Colab CPU runtime on Python 3.13.18, **Run all** installed APPRAISE `1.3.2` from PyPI in 14.83 seconds. It scored ten published structures in 69 seconds and produced 20 measurements, a rank table, and a heatmap. Nb6B9 ranked first and Nb80 second. All three output hashes matched the run's result record. [Public notebook](https://colab.research.google.com/github/xz-ding/APPRAISE/blob/fdb8cd14dab4393cceb8588fc8ff3013ec8c51cd/notebooks/Colab_APPRAISE.ipynb) · [Output hashes and runtime](implementation-state.json) · [Canonical CI](https://github.com/xz-ding/APPRAISE/actions/runs/45892804374)

Colab declined a free T4 allocation during the November 26 release check. The November 27 allocation completed the [peptide and miniprotein runtime checks](#peptide-and-miniprotein-runtime-checks).
