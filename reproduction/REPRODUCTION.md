# Independent reproduction and sensitivity analyses

The analysis in `../scripts/` was re-run from the raw GEO series matrices on a different machine, and every headline
number in `../tables/` and `../tables/key_numbers.json` was recomputed from the raw outputs and compared.

Environment of the re-run: Python 3.12.2, numpy 2.2.6, pandas 2.2.3, scikit-learn 1.6.1, scipy 1.15.2,
xgboost 3.0.0, joblib 1.5.2. These are older than the versions pinned in `../scripts/requirements.txt`.

## First re-run: 73 of 73 headline numbers reproduce exactly

| Section | Matched | Covers |
|---|---|---|
| Data | 10/10 | samples per cohort, 13,117 shared genes, 872 samples |
| Held-out performance (Table S1) | 36/36 | AUROC, recall, specificity, cell-scores-only AUROC per cohort and pooled |
| SHAP meta-analysis (Table S3, Fig 7) | 6/6 | per-gene effects and p (Spearman 1.0), the same 656 top-5% genes, 71/120 DE-meta genes in the top 5% |
| Split-half (Table 2, S2) | 7/7 | medians 51 vs 69, the same 21 replicated genes, 5 single-cohort replicated genes |
| Permutation FDR (Table S4, Fig 6) | 8/8 | 50 permutations, 116 genes q < 0.05, 206 q < 0.10, null mean 5.02 at p < 0.01 |
| AMP-AD (Agora) | 6/6 | 11,417 genes, base rate 0.344, precision 0.506 (SHAP) vs 0.657 (DE), 18/21 confirmed |

Full list: `results/compare_report.csv`. Rebuilt tables, diffed cell by cell (`results/table_diff_report.csv`):
all six tables match, with two small differences:
- **Split-half tables match only up to solver tolerance.** In 4 of 35 splits the cross-cohort top-5% overlap differs by
  one gene, and REPS1 replicates in 29/35 splits instead of 28/35. The relative score gaps at the top-5% boundary are
  ~1e-4, which matches the `LogisticRegression(tol=1e-4)` stopping tolerance, not floating-point noise.
  No headline number changes.
- `ampad_direction`: the published tables label genes absent from AMP-AD "no significant change"; the rebuild leaves them
  empty, which separates "not measured" from "measured, no change".

## Second re-run from this package, after an OS update

The released package was run again from an empty folder on the same machine with the same Python packages, after
the operating system had been updated (macOS 26.5 to 27.2). Commands: `setup_work.sh`, `run_all.sh`, then
`compare_to_published.py` and `build_tables.py`. Reports: `results/rerun2_compare_report.csv` and
`results/rerun2_table_diff_report.csv`.

- **Inputs.** All 8 GEO series matrices and both gene-set files matched `../data/checksums.md5`. The rebuilt
  expression matrices, metadata and cell-type scores were identical to those of the first re-run.
- **Unchanged.**
  - All 60 data, held-out performance, SHAP meta-analysis and permutation FDR checks matched.
  - 5 of 6 AMP-AD checks matched. The sixth lists the replicated genes not confirmed in AMP-AD, which now include OLR1.
  - Tables 1, S1 and S4 matched cell by cell.
- **Split-half replication changed slightly.**
  - The medians are unchanged (51 single-cohort vs 69 cross-cohort), and so are the 5 single-cohort replicated genes.
  - All 21 published replicated genes replicate again, in at least 25 of 35 splits.
  - OLR1 is in the top 5% of both halves in 25 of 35 splits (71.4%), against 24 (68.6%) in the published tables and
    the first re-run. It therefore passes the 70% cutoff here, giving 22 replicated genes.
  - The cross-cohort top-5% overlap differs from the published value in 7 of 35 splits: by 1–3 genes in six,
    and by 9 genes in split 8 (79 vs 88). Cross-cohort SHAP gives more shared genes in 31 of 35 splits (30 published).

**Cause.** numpy here uses Apple's Accelerate library for linear algebra, and Accelerate is part of the operating
system. Three further runs of `split_half_stability.py` on these inputs were bit-identical to each other, and the
penalty chosen by inner CV was the same in all 280 cross-cohort fits. Between the first and second re-run, only the
operating system changed. The per-gene split-half scores differ from the first re-run by up to ~1e-4. That is the
size of the `LogisticRegression(tol=1e-4)` stopping tolerance, and enough to move genes that sit at the top-5%
boundary. Expect the same on other platforms and BLAS libraries:
- split-half overlaps can differ by a few genes;
- genes near the 70% cutoff, such as OLR1 and SLC6A12 (24 of 35 splits in the published tables), can cross it in either direction.

All other results are stable to the reported precision.

## Fixes applied to `../scripts/` during the re-run

1. `run_all.sh`: `perm_fdr.py` now runs after `split_half_genes.py`. It reads `split_half_gene_replication.csv`,
   so the original order failed on a clean run.
2. `external_validation.py`: the AMP-AD (Agora) download is retried up to 5 times. The ~32 MB response was often
   cut off (`http.client.IncompleteRead`); 2 of 3 attempts failed during the re-run. `external_data/` holds the downloaded
   AMP-AD table, which can be copied to `<base_folder>/work/` and used with `--offline`.

## Sensitivity analyses

### 1. Gene model vs cell scores only, per held-out cohort (`a1_genes_vs_cells.py`)
Paired comparison on the same held-out samples (DeLong test; stratified bootstrap 95% CI, 5,000 resamples).

| Cohort | n | AUROC genes | AUROC cells | Difference (95% CI) | DeLong p |
|---|---|---|---|---|---|
| GSE132903 | 195 | 0.905 | 0.756 | +0.149 (0.066, 0.236) | 0.0007 |
| GSE109887 | 78 | 0.959 | 0.785 | +0.174 (0.060, 0.298) | 0.006 |
| GSE118553 | 83 | 0.694 | 0.646 | +0.047 (−0.147, 0.230) | 0.63 |
| GSE15222 | 363 | 0.810 | 0.730 | +0.079 (0.009, 0.150) | 0.033 |
| GSE48350 | 69 | 0.768 | 0.702 | +0.065 (−0.108, 0.241) | 0.48 |
| GSE122063 | 23 | 0.659 | 0.742 | −0.083 (−0.424, 0.258) | 0.64 |
| GSE36980 | 29 | 0.568 | 0.905 | −0.337 (−0.579, −0.116) | 0.0045 |
| GSE29378 | 32 | 0.594 | 0.699 | −0.105 (−0.395, 0.180) | 0.48 |
| Pooled | 872 | 0.805 | 0.724 | +0.081 (0.035, 0.126) | 0.0007 |

The two scores are nearly uncorrelated in every cohort (Spearman |ρ| ≤ 0.13), as expected, since the genes are
adjusted for the cell scores. GSE36980 is the one cohort where the cell scores significantly outperform the genes.

### 2. Replicated SHAP genes vs the Tier-1 genes of the DE meta-analysis (`a2_tier1_vs_replicated.py`)
- 44 of the 51 Tier-1 genes are measured in all 8 cohorts. 31 of these 44 are in the SHAP top 5% (2.2 expected;
  Mann–Whitney p = 5×10⁻¹⁹), and 41 of 44 have the same direction. Only 2 (GFAP, SCG3) reach the ≥70% split-half
  replication cutoff; SLC6A12 is at 68.6%.
- All 21 replicated SHAP genes have the same direction as the DE meta-analysis, and 18 of 21 have DE FDR < 0.05.
  Most fail the Tier-1 effect-size gate (|log2FC| ≥ log2 1.2; 12 of 21) or the single-cohort ML-stability gate
  (14 of 21). Median |log2FC|: 0.21 for the 21 genes vs 0.36 for Tier 1.
- ECI2, SLC4A4 and TXNDC15 have no DE support (FDR > 0.05). ECI2 and SLC4A4 are also not confirmed in AMP-AD.

Per-gene tables: `results/a2_tier1_in_shap.csv`, `results/a2_replicated21_tier_gates.csv`.

### 3. Without GSE48350 (`a3_without_gse48350.py`)
The 7-cohort split-half uses the 20 of the 35 possible 4-vs-3 splits whose four-cohort half contains GSE132903 (the script fixes the first cohort in half A), so replication rates are over 20 splits, not 35.
Permutations were not re-run, so nominal p counts replace permutation q.

With the penalty tuned as published, removing GSE48350 also changed the penalty chosen for GSE15222 from C = 0.001
to 0.1, and its AUROC fell from 0.810 to 0.728. With the penalty fixed at 0.001, the value chosen in every
8-cohort fold (`results/a3_without_gse48350_fixC.csv`):

| | With GSE48350 | Without |
|---|---|---|
| Pooled held-out AUROC | 0.805 | 0.810 |
| Per-cohort AUROC change | | ≤ 0.02 |
| Spearman of per-gene SHAP effect | 1 | 0.846 |
| Top-5% genes shared (of 656) | 656 | 470 |
| Genes at nominal p < 0.01 | 114 | 78 |
| 21 replicated genes in the top 5% / top 1% | 21 / 21 | 21 / 18 |
| 21 replicated genes, same direction | 21 | 21 |
| 21 replicated genes, ≥ 70% / ≥ 50% of splits | 21 / 21 | 15 / 19 |
| AMP-AD precision of the top 5% (base 0.344) | 0.506 | 0.486 |

### 4. How the penalty is chosen in the split-half comparison (`a4_penalty_sensitivity.py`)
In the published design, inner CV tunes the penalty separately for each single-cohort model and for each
cross-cohort fit. It chose C = 0.0001 for the five largest cohorts, but 0.01 (GSE122063) and 0.1 (GSE36980) for two
of the smallest (`results/a4_percohort_penalty_probe.txt`). The SHAP effects of those two models are 2–3× larger,
so they weigh more in the half average. The table below uses the 8 cohorts and all 35 splits; only the penalty changes:

| Penalty | Single-cohort median shared | Cross-cohort median shared | Cross-cohort wins | Single / cross genes ≥ 70% | 21 genes still ≥ 70% |
|---|---|---|---|---|---|
| Tuned by inner CV (published) | 51 | 69 | 30/35 | 5 / 21 | 21 |
| C = 0.0001, both arms | 126 | 84 | 1/35 | 49 / 38 | 16 |
| C = 0.001, both arms | 105 | 85 | 3/35 | 31 / 32 | 19 |
| C = 0.01, both arms | 95 | 72 | 5/35 | 22 / 24 | 17 |

The cross-cohort advantage holds under per-cohort tuning by inner CV, the procedure used in the paper. With one
penalty shared by both arms, single-cohort rankings agree more between halves. Most of the 21 replicated genes
replicate under every setting.

## How to run

```bash
bash ../scripts/setup_work.sh <base>           # inputs: downloads GEO series matrices, builds <base>/work
bash ../scripts/run_all.sh <base>              # main analysis (~2.5-4 h on a laptop)
bash run_sensitivity.sh <base>                 # comparison + all analyses above (~30 min)
```
`make_variants.py` writes the sensitivity versions of the analysis scripts into `<base>/sensitivity_scripts/`; it
asserts every edit, so `../scripts/` itself is never changed. `results_v2_summary/` holds the small outputs of the
re-run, which are enough for `a1` and for inspecting the results. The large arrays (`*.npz`, 14–22 MB each) are not
committed, because `run_all.sh` regenerates them.

On resuming: `shap_meta.py` resumes finished model arms from `arrays_*.npz`, but not the permutation loop. Each
permutation r is seeded with 1000 + r, so a run that stops partway can be continued from permutation r with
identical results. The re-run here was continued from permutation 42 this way.
