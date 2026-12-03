# Cross-cohort SHAP meta-analysis of Alzheimer's brain transcriptomes: analysis code


| Script | What it does |
|---|---|
| `build_inputs.py` | Builds gene-level expression matrices, metadata and six marker-based cell-type scores per GEO cohort |
| `shap_meta.py` | Adjusts genes for cell types, age and sex; trains a ridge model on 7 cohorts and computes SHAP on the 8th; meta-analyses SHAP effects across held-out cohorts (DerSimonian–Laird + Hartung–Knapp); runs the label-permutation null |
| `perm_fdr.py` | Permutation-calibrated FDR (q-values) from the null runs |
| `model_recall.py` | Held-out AUROC, recall, specificity and precision of the cross-cohort model |
| `split_half_stability.py` | All 35 splits of the cohorts into two disjoint halves; SHAP rankings per half, cross-cohort vs single-cohort |
| `split_half_genes.py` | Per-gene replication rate across the 35 splits |
| `per_cohort_ranks.py` | Single-cohort SHAP rankings (comparison arm) |
| `external_validation.py` | Downloads AMP-AD differential expression (Agora API) and tests agreement with the SHAP results |
| `setup_work.sh` | Downloads the GEO series matrices, checks them against `../data/checksums.md5` and builds the inputs |
| `run_all.sh` | Runs everything in order |

## Inputs (`<base_folder>/work/`)
Built by `setup_work.sh <base_folder>` from the GEO series matrices and the files in `../data/`:
- `cohorts/<GSE>/`: `gene_matrix.csv.gz`, `metadata.csv` (Group, Age, Sex), `cell_scores.csv`
- `published_meta.csv`: DE meta-analysis results (`../data/de_meta_analysis_M1.csv`)
- `gmt/`: Hallmark and Reactome gene sets from Enrichr (used only for the pathway output of `shap_meta.py`)
- `ampad_agora_DE_summary.csv`: AMP-AD table (`external_validation.py` downloads it again unless `--offline`)

## Main outputs (`<base_folder>/results_v2/`)
- `shap_meta_genes_Ridge_celladj.csv`: meta-analysed SHAP effect, SE, p, I², per-cohort effects for every gene
- `permutation_fdr.csv`: p, permutation q and Benjamini–Hochberg q per gene
- `split_half_gene_replication.csv`: replication rate per gene
- `model_recall.csv`, `loco_performance.csv`: held-out classification performance
- `ampad_agora_DE_summary.csv` (in `work/`), `external_validation.json`: AMP-AD validation
