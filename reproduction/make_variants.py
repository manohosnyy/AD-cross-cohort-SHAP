#!/usr/bin/env python
"""Generate the sensitivity-analysis variants of the analysis scripts (written to <out_dir>; scripts/ is not changed).
Each variant changes one or two lines of the original script, and every change is asserted so a script that has drifted
fails loudly instead of silently running unmodified.
  no48350/        GSE48350 removed from the cohort list (shap_meta, model_recall, split_half_stability)
  no48350_fixC/   as no48350, with the ridge penalty fixed at C = 1e-3 (the value inner CV chose in every 8-cohort fold)
  fixC_<C>/       split_half_stability with one fixed penalty C for both arms (8 cohorts), C in 1e-4, 1e-3, 1e-2
  probe/          split_half_stability that prints the penalty inner CV chooses for each single-cohort model and the
                  size of its SHAP effects, then exits
Usage: python -I make_variants.py <scripts_dir> <out_dir>"""
import re, sys
from pathlib import Path

S, O = Path(sys.argv[1]), Path(sys.argv[2])
COH_LINE = 'COHORTS = ["GSE132903", "GSE109887", "GSE118553", "GSE15222", "GSE48350", "GSE122063", "GSE36980", "GSE29378"]'


def drop48350(src):
    assert src.count(COH_LINE) == 1, "cohort list not found"
    return src.replace(COH_LINE, COH_LINE.replace('"GSE48350", ', ""))


def fix_c(src, c):
    new, n = re.subn(r"^C_GRID = .*$", f"C_GRID = [{c}]  # sensitivity: one fixed penalty", src, flags=re.M)
    assert n == 1, "C_GRID line not found"
    return new


def write(sub, name, text):
    (O / sub).mkdir(parents=True, exist_ok=True)
    (O / sub / name).write_text(text)


src = {n: (S / n).read_text() for n in ["shap_meta.py", "model_recall.py", "split_half_stability.py"]}
for n, s in src.items():
    write("no48350", n, drop48350(s))
    write("no48350_fixC", n, fix_c(drop48350(s), "1e-3") if "C_GRID" in s else drop48350(s))
for c in ["1e-4", "1e-3", "1e-2"]:
    write(f"fixC_{c}", "split_half_stability.py", fix_c(src["split_half_stability.py"], c))

probe_old = 'PC = {c: d for c, d, C in Parallel(n_jobs=4)(delayed(per_cohort)(c) for c in COHORTS)}\nlog("per-cohort models done")\n'
probe_new = ('_res = Parallel(n_jobs=4)(delayed(per_cohort)(c) for c in COHORTS)\n'
             'for c, d, C in _res:\n'
             '    print(f"{c}: chosen C={C}  n={len(ys[c])}  mean|d|={np.abs(d).mean():.2e}  max|d|={np.abs(d).max():.2e}", flush=True)\n'
             'raise SystemExit(0)\n')
assert src["split_half_stability.py"].count(probe_old) == 1, "per-cohort block not found"
write("probe", "split_half_stability.py", src["split_half_stability.py"].replace(probe_old, probe_new))
print("variants written to", O)
