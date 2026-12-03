#!/usr/bin/env python
"""Analysis 2: why do the 21 replicated SHAP genes and the 51 consensus Tier-1 DE genes overlap
in only 2 genes? Two directions:
  (a) where the 51 Tier-1 genes land in the cross-cohort SHAP analysis (rank, split-half replication, q, sign)
  (b) which Tier-1 gate (from 09_meta_analysis.py) each of the 21 SHAP genes fails
Usage: python -I a2_tier1_vs_replicated.py <work_dir> <results_v2_dir> <tables_dir> <out_dir>"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

W, R, T, O = (Path(a) for a in sys.argv[1:5])
LOG2_12 = np.log2(1.2)
de = pd.read_csv(W / "published_meta.csv").drop_duplicates("Gene").set_index("Gene")
sh = pd.read_csv(R / "shap_meta_genes_Ridge_celladj.csv", index_col=0)
rep = pd.read_csv(R / "split_half_gene_replication.csv", index_col=0)
q = pd.read_csv(R / "permutation_fdr.csv", index_col=0).q_permutation
t2 = pd.read_csv(T / "Table2_replicated_genes.csv").gene.tolist()

sh["rank_pct"] = sh.mu.rank(ascending=False, pct=True) * 100          # 0 = most important
sh["rep_cross"], sh["rep_single"], sh["q_perm"] = rep["cross-cohort"], rep["per-cohort"], q

# ---------- (a) the 51 Tier-1 genes inside the SHAP analysis ----------
tier = de.Tier.astype(str)
t1 = de.index[tier == "1.0"]
t1m = [g for g in t1 if g in sh.index]
bg = sh.index.difference(t1m)
a = sh.loc[t1m, ["rank_pct", "rep_cross", "rep_single", "q_perm", "direction"]].copy()
a["DE_mu"] = de.loc[t1m, "mu"]
a["sign_agree"] = np.sign(a.DE_mu) == a.direction                      # +1 direction = high expression pushes to AD
a = a.sort_values("rank_pct")
mw = stats.mannwhitneyu(sh.loc[t1m, "rank_pct"], sh.loc[bg, "rank_pct"], alternative="less")
summ_a = {
    "Tier-1 genes": len(t1), "measured in SHAP gene set": len(t1m),
    "median SHAP rank percentile (0 = top)": round(a.rank_pct.median(), 1),
    "in SHAP top 5%": int((a.rank_pct <= 5).sum()), "in SHAP top 10%": int((a.rank_pct <= 10).sum()),
    "expected in top 5% by chance": round(0.05 * len(t1m), 1),
    "Mann-Whitney p (Tier-1 rank better than rest)": f"{mw.pvalue:.2g}",
    "replicated >=70% of splits (cross-cohort)": int((a.rep_cross >= 0.7).sum()),
    "replicated >=50% of splits": int((a.rep_cross >= 0.5).sum()),
    "replicated >=30% of splits": int((a.rep_cross >= 0.3).sum()),
    "permutation q < 0.05": int((a.q_perm < 0.05).sum()),
    "SHAP direction agrees with DE sign": f"{int(a.sign_agree.sum())}/{len(a)}",
}

# ---------- (b) which Tier-1 gate each of the 21 SHAP genes fails ----------
d = de.reindex(t2)
gates = pd.DataFrame(index=t2)
gates["in_DE_table"] = d.mu.notna()
gates["DE_logFC"] = d.mu.round(3)
gates["DE_FDR_dl"] = d.FDR_dl
gates["g_FDR"] = d.FDR_dl < 0.05
gates["g_effect_size"] = d.mu.abs() >= LOG2_12
gates["g_consistency"] = ((d.k >= 6) & (d.frac_same_sign >= 0.8) & (d.n_same_sign >= 5) & (d.n_sig_same >= 3)
                          & (~d.any_opp_sig.astype(bool)) & d.loco_sign_stable.astype(bool))
gates["g_ML"] = d.ml_pass.astype(bool)
gates["g_neuron_adj"] = d.m3_pass.astype(bool)
gates["Tier"] = d.Tier
gates["SHAP_dir_agrees_DE"] = np.sign(d.mu) == sh.reindex(t2).direction
G = ["g_FDR", "g_effect_size", "g_consistency", "g_ML", "g_neuron_adj"]
gates["gates_failed"] = gates[G].apply(lambda r: ", ".join(c[2:] for c in G if not r[c]) or "none", axis=1)
summ_b = {f"pass {c[2:]}": int(gates[c].sum()) for c in G}
summ_b["fail ONLY the effect-size gate"] = int((gates.gates_failed == "effect_size").sum())
summ_b["SHAP direction agrees with DE sign"] = f"{int(gates.SHAP_dir_agrees_DE.sum())}/{len(gates)}"
summ_b["median |DE logFC| of the 21"] = round(gates.DE_logFC.abs().median(), 3)
summ_b["median |DE logFC| of Tier-1"] = round(de.loc[t1, "mu"].abs().median(), 3)

# ---------- genome-wide: does SHAP importance track DE effect size? ----------
U = sh.index.intersection(de.index)
rho_abs = stats.spearmanr(sh.loc[U, "mu"], de.loc[U, "mu"].abs()).statistic
rho_z = stats.spearmanr(sh.loc[U, "mu"], (de.loc[U, "mu"] / de.loc[U, "se"]).abs()).statistic

O.mkdir(parents=True, exist_ok=True)
a.round(3).to_csv(O / "a2_tier1_in_shap.csv")
gates.to_csv(O / "a2_replicated21_tier_gates.csv")
print("(a) 51 Tier-1 genes in the SHAP analysis"); [print(f"   {k}: {v}") for k, v in summ_a.items()]
print("\n(b) the 21 replicated genes vs the Tier-1 gates"); [print(f"   {k}: {v}") for k, v in summ_b.items()]
print(f"\ngenome-wide Spearman, SHAP effect vs |DE logFC|: {rho_abs:.3f};  vs |DE z|: {rho_z:.3f}")
print("\n", gates.drop(columns=G).to_string())
print("\nTier-1 genes with best SHAP ranks:\n", a.head(12).round(3).to_string())
