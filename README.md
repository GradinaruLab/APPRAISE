# APPRAISE

Rank your protein binders against a receptor of your choice. APPRAISE models each pair of binders competing for the same receptor and ranks the panel from the resulting structures.

[Open Colab-APPRAISE](https://colab.research.google.com/github/xz-ding/APPRAISE/blob/main/Colab_APPRAISE.ipynb) · [Binder ranking guide](https://github.com/xz-ding/APPRAISE/blob/main/docs/binder-ranking.md)

1. Run **Start APPRAISE**. Paste or upload your receptor sequence and a named binder panel in FASTA or CSV format.
2. Choose **JapanFold (paid)** or **Colab GPU** and select a **prediction model**. Click **Preview run** to check the prediction count, estimated time and cost for your provider. For longer runs, enable Google Drive checkpoints here. Click **Rank binders**.
3. Read the ranked table and comparison coverage. In the matrix, blue shows a positive score for the row binder and red shows a negative score. Select binders to download a follow-up CSV with sequences. Expand the competition details to inspect each model's physical chains and confidence.

**For your first run, we recommend 50 binders or fewer.** Larger panels are welcome. At the default settings, 50 binders already require 12,250 predictions because APPRAISE compares every pair in both orders. A single binder receives an individual assessment.

For more than 10 binders, we strongly recommend parallel JapanFold ESMFold2-Fast for speed. Its ranking accuracy is still experimental. For stability on longer runs, use JapanFold or a paid Colab GPU. Google charges for paid Colab compute. JapanFold bills its own API customers and provides the pricing used for the notebook’s estimate. [Compute estimates and GPU choices](https://github.com/xz-ding/APPRAISE/blob/main/docs/binder-ranking.md#preview-compute) · [Colab plans](https://colab.research.google.com/signup)

On a Colab GPU, new AlphaFold2-multimer v2 jobs use fused kernels by default. For ESMFold2-Fast, try **Advanced settings and saved projects → GPU implementation → Accelerated** to use native CUDA. Choose **Original JAX** for the previous implementation. [GPU options and limitations](https://github.com/xz-ding/APPRAISE/blob/main/docs/binder-ranking.md#local-gpu-implementations)

## Python and command line

Install the package and headless structure-scoring dependencies in Python 3.10 or newer.

```sh
python -m pip install 'appraise[structures]'
```

For hosted folding, set `JAPANFOLD_API_KEY` in the environment. Supply a receptor CSV with `receptor_name,receptor_seq,scoring_mode` (use `soluble` for sequence-only scoring) and a binder CSV with `peptide_name,peptide_seq`. Preview the run with an explicit cap and parallel limit.

```sh
python -m appraise run --example custom --engine japanfold \
  --receptor-csv receptor.csv --candidates-csv binders.csv --output my-ranking \
  --japanfold-max-parallel-jobs 2 --japanfold-max-spend-usd 0.50 --preview
```

Remove `--preview` to submit. APPRAISE monitors predictions and performs the analysis automatically. To continue a saved run, use `python -m appraise resume --run-dir my-ranking`. Local ColabFold, local ESMFold2-Fast and existing PDB or mmCIF structures are also supported. [Python API and output files](https://github.com/xz-ding/APPRAISE/blob/main/docs/binder-ranking.md#use-the-same-runner-from-python) · [JapanFold billing and recovery](https://github.com/xz-ding/APPRAISE/blob/main/docs/nanobody-runner.md#billing-and-recovery)

## Method

APPRAISE stands for Automated Pair-wise Peptide-Receptor binding model AnalysIs for Screening Engineered proteins. It estimates relative receptor binding propensity from competitive structural models. The sequence-only workflow scores contacts, clashes and pocket depth. Advanced settings support physical multichain constructs, membrane-anchor geometry, imported structures and repeat counts. [How to interpret scores and confidence](https://github.com/xz-ding/APPRAISE/blob/main/docs/binder-ranking.md#read-the-results)

![APPRAISE concept](https://raw.githubusercontent.com/xz-ding/APPRAISE/main/APPRAISE_concept.png)

## Examples and additional modeling methods

To try APPRAISE before uploading your sequences, choose **Load an example** beneath the sequence inputs. Leave **Use the paper’s saved predictions** checked to reanalyze ten published structures or the full six-binder benchmark on a CPU without a folding charge. Clear it to make fresh predictions. Choose **My own sequences** to return to your inputs. [Examples and expected ranks](https://github.com/xz-ding/APPRAISE/blob/main/docs/nanobody-runner.md) · [Release validation](https://github.com/xz-ding/APPRAISE/blob/main/docs/implementation-status.md) · [Historical demo files](https://github.com/xz-ding/APPRAISE/tree/main/demo)

The archived manual notebook includes AlphaFold2-multimer v1/v2/v3, ESMFold, Boltz-1 and Chai-1. It can also prepare OpenFold3 inputs for external execution. The Python function `appraise.input_fasta_prep.get_complex_fastas` exports ColabFold FASTA, Boltz YAML, Chai FASTA and OpenFold3 JSON. Keep the APPRAISE job name in the file stem or enclosing folder when importing structures. The newer manual integrations are beta. [Archived manual notebook](https://colab.research.google.com/github/xz-ding/APPRAISE/blob/c2811bfc35f00fb7995e6a9db73c33c23afebdb6/Colab_APPRAISE.ipynb) · [ColabFold](https://github.com/sokrypton/ColabFold)

## Citation

Xiaozhe Ding, Xinhong Chen, Erin E. Sullivan, Timothy F. Shay and Viviana Gradinaru. *APPRAISE: Fast, accurate ranking of engineered proteins by receptor binding propensity using structural modeling*. Molecular Therapy (2024). Corresponding authors Xiaozhe Ding and Viviana Gradinaru. [Paper](https://www.cell.com/molecular-therapy-family/molecular-therapy/fulltext/S1525-0016(24)00219-3) · [Structures and sequences on CaltechDATA](https://data.caltech.edu/records/kxjgj-tfk18)

Package author Xiaozhe Ding · dingxiaozhe@gmail.com · xding@caltech.edu · [@DingXiaozhe](https://twitter.com/dingxiaozhe)
