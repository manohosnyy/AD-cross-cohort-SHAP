#!/bin/bash
# Run the full analysis in order.
# Usage: bash run_all.sh <base_folder>
#   <base_folder>/work holds the inputs (see README.md); results are written to <base_folder>/results_v2.
set -e
BASE=${1:?usage: bash run_all.sh <base_folder>}
PY=${PY:-python}
S=$(cd "$(dirname "$0")" && pwd)
W=$BASE/work
R=$BASE/results_v2

# 0. Inputs: run once before this script:  bash setup_work.sh <base_folder>

# 1. Cross-cohort SHAP meta-analysis + 50 label permutations (~1.5 h)
SKIP=XGB_raw NULL_B=50 NULL_NO_PATHWAYS=1 $PY -I $S/shap_meta.py $W $R 50 10 50
# 3. Held-out performance (AUROC, recall, specificity) and held-out scores (~2 min)
$PY -I $S/model_recall.py $W $R $R/model_recall.csv
# 4. Split-half replication over all 35 disjoint 4-vs-4 splits (~10-20 min)
$PY -I $S/split_half_stability.py $W $R 35
$PY -I $S/split_half_genes.py $R
# 4b. Permutation-calibrated FDR (needs split_half_gene_replication.csv from step 4)
$PY -I $S/perm_fdr.py $R
# 5. Single-cohort SHAP ranks (comparison arm, ~1 min)
$PY -I $S/per_cohort_ranks.py $W $R
# 6. External validation against AMP-AD (Agora API)
$PY -I $S/external_validation.py $W $R
