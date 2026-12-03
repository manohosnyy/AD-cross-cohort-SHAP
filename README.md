# Cross-cohort SHAP meta-analysis of Alzheimer's disease brain transcriptomes

Code, derived tables and the reproduction package for:

> *Cross-cohort SHAP meta-analysis identifies a reproducible, independently validated core of Alzheimer's
> brain transcriptome genes.* [citation to be added on publication]

The study uses eight GEO brain microarray cohorts: 872 samples and 13,117 genes shared by all cohorts.
- Within each cohort, genes are adjusted for six cell-type scores, age and sex.
- A ridge logistic model is trained on seven cohorts and explained with SHAP on the eighth, unseen cohort.
- The held-out SHAP effects are combined by random-effects meta-analysis.
- Replication is tested in all 35 splits of the cohorts into two disjoint halves, and against AMP-AD RNA-seq.

## Contents

| Folder | What is in it |
|---|---|
| `scripts/` | Analysis code: `setup_work.sh` (inputs), `run_all.sh` (full analysis), `requirements.txt`; see `scripts/README.md` |
| `data/` | Inputs that are not GEO series matrices: platform probe maps, NCBI gene info, GEO sample tables, DE meta-analysis results, checksums; see `data/README.md` |
| `tables/` | Tables 1–2 and Supplementary Tables S1–S5 as CSV; `key_numbers.json` holds every number quoted in the paper |
| `figures/` | Figures 1–7 as in the paper (PDF) |
| `reproduction/` | Independent re-run of the full pipeline on a second machine, comparison with every headline number, and sensitivity analyses; see `reproduction/REPRODUCTION.md` |

## Reproducing the results

Requirements: Python 3.12 with the packages in `scripts/requirements.txt`, `curl`, ~2 GB of disk space,
and an internet connection to download the GEO data.

```bash
pip install -r scripts/requirements.txt
BASE=/path/to/empty/folder
bash scripts/setup_work.sh $BASE              # downloads the 8 GEO series matrices and builds the inputs (~10 min)
bash scripts/run_all.sh $BASE                 # full analysis incl. 50 label permutations (~2.5-4 h on a laptop)
bash reproduction/run_sensitivity.sh $BASE    # checks every headline number, sensitivity analyses (~30 min)
```

`setup_work.sh` checks each download against `data/checksums.md5`, which lists the exact files used for the
published results. Results are written to `$BASE/results_v2/`, and the comparison with the published numbers to
`$BASE/reproduction_results/compare_report.csv`.

Every random step is seeded. A re-run with older library versions (Python 3.12.2, numpy 2.2.6, pandas 2.2.3,
scikit-learn 1.6.1, scipy 1.15.2) reproduced all 73 headline numbers exactly. Split-half overlaps matched up to
solver tolerance: 4 of 35 splits differed by one shared gene.

The split-half step depends on the linear-algebra library at the level of the solver tolerance. A second re-run
from this package after an operating-system update matched every other result. Its split-half overlaps differed in
7 of 35 splits, and one gene at the 70% cutoff (OLR1, 24 of 35 splits published) reached 25 of 35. The medians and
all 21 published replicated genes were unchanged. Details: `reproduction/REPRODUCTION.md`.

## Data sources

- Gene expression: NCBI GEO, accessions GSE15222, GSE132903, GSE118553, GSE109887, GSE48350, GSE29378,
  GSE36980 and GSE122063.
- AMP-AD RNA-seq differential expression (ROSMAP, Mayo, MSBB): Agora portal, https://agora.adknowledgeportal.org
- Gene sets: MSigDB Hallmark 2020 and Reactome 2022, from the Enrichr libraries.

## Not included

- The code that drew the figures. The figures are provided as published; every number they show is in `tables/`.
- The code of the upstream DE meta-analysis. Its output is in `data/de_meta_analysis_M1.csv` (see `data/README.md`).

## Licence

The code is released under the MIT licence (`LICENSE`). The bundled third-party data keep their own terms:
GEO sample tables (NCBI GEO), `Homo_sapiens.gene_info.gz` (NCBI Gene) and the AMP-AD table (Agora portal).

## Citation

[Citation and release DOI to be added on publication.]
