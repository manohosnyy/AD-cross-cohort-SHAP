#!/bin/bash
# Reproduction checks and sensitivity analyses. Run after scripts/run_all.sh has finished for the same base folder.
# Usage: bash run_sensitivity.sh <base_folder>
#   <base_folder>/work and <base_folder>/results_v2 as for run_all.sh; new results go to <base_folder>/results_<variant>
#   and <base_folder>/reproduction_results. Runtime ~30 min on a laptop.
set -e
BASE=${1:?usage: bash run_sensitivity.sh <base_folder>}
PY=${PY:-python3}
D=$(cd "$(dirname "$0")" && pwd)          # reproduction/
S=$D/../scripts
T=$D/../tables
W=$BASE/work; R=$BASE/results_v2; V=$BASE/sensitivity_scripts; O=$BASE/reproduction_results
mkdir -p $O

# 1. every headline number in tables/ and key_numbers.json recomputed from results_v2
$PY -I $D/compare_to_published.py $D/.. $R $W
mv $R/../compare_report.csv $O/
# 2. tables rebuilt from the raw outputs and diffed cell by cell
$PY -I $D/build_tables.py $W $R $T $O/tables_rebuilt
# 3. gene model vs cell scores only, per held-out cohort
$PY -I $D/a1_genes_vs_cells.py $R $O/a1_genes_vs_cells.csv
# 4. replicated SHAP genes vs the repository's Tier-1 DE genes
$PY -I $D/a2_tier1_vs_replicated.py $W $R $T $O

# variants of the analysis scripts
$PY -I $D/make_variants.py $S $V
# 5. without GSE48350 (penalty tuned as published, and fixed)
for v in no48350 no48350_fixC; do
  mkdir -p $BASE/results_$v
  SKIP=XGB_celladj,Ridge_raw,XGB_raw $PY -I $V/$v/shap_meta.py $W $BASE/results_$v 50 10 0
  $PY -I $V/$v/model_recall.py $W $BASE/results_$v $BASE/results_$v/model_recall.csv
  $PY -I $V/$v/split_half_stability.py $W $BASE/results_$v 20      # 7 cohorts: the 20 4-vs-3 splits with GSE132903 in the 4-cohort half (of 35)
  $PY -I $S/split_half_genes.py $BASE/results_$v
done
$PY -I $D/a3_without_gse48350.py $W $R $BASE/results_no48350 $T $O/a3_without_gse48350.csv
$PY -I $D/a3_without_gse48350.py $W $R $BASE/results_no48350_fixC $T $O/a3_without_gse48350_fixC.csv
# 6. split-half with one fixed penalty for both arms (8 cohorts, 35 splits)
$PY -I $V/probe/split_half_stability.py $W $BASE/results_probe 35 | tee $O/a4_percohort_penalty_probe.txt
for c in 1e-4 1e-3 1e-2; do
  mkdir -p $BASE/results_fixC_$c
  $PY -I $V/fixC_$c/split_half_stability.py $W $BASE/results_fixC_$c 35
  $PY -I $S/split_half_genes.py $BASE/results_fixC_$c
done
$PY -I $D/a4_penalty_sensitivity.py $T $O/a4_penalty_sensitivity.csv "tuned by inner CV (published)=$R" \
  "C = 0.0001 both arms=$BASE/results_fixC_1e-4" "C = 0.001 both arms=$BASE/results_fixC_1e-3" \
  "C = 0.01 both arms=$BASE/results_fixC_1e-2"
echo "DONE: results in $O"
