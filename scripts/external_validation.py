#!/usr/bin/env python
"""External validation of the cross-cohort SHAP results against independent data:
AMP-AD RNA-seq differential expression (ROSMAP, Mayo, MSBB; 9 brain regions), from the AMP-AD
   Agora portal API, model "AD Diagnosis (males and females)".
   Rule fixed before looking at our results: a gene is an "AMP-AD AD gene" if it is significant
   (adjusted p < 0.05) in >= 4 of the 8 cortical regions (cerebellum excluded), all in the same direction.

Writes:
  work/ampad_agora_DE_summary.csv
  <out_dir>/external_validation.json
Usage: python external_validation.py <work_dir> <results_v2_dir> [--offline]
       --offline reuses the CSV above instead of downloading them again.
"""
import sys, json, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

WORK, R2 = Path(sys.argv[1]), Path(sys.argv[2])
OFFLINE = "--offline" in sys.argv
AMPAD_CSV = WORK / "ampad_agora_DE_summary.csv"
UA = {"User-Agent": "research-script"}


def get(url, timeout=300, tries=5):
    """Download with retries: the ~32 MB Agora response is often cut off (http.client.IncompleteRead)."""
    import http.client, time
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except (http.client.IncompleteRead, OSError) as err:
            if i == tries - 1:
                raise
            print(f"download failed ({type(err).__name__}), retry {i + 1}/{tries - 1}", flush=True)
            time.sleep(5 * (i + 1))


if not OFFLINE:
    # ---- AMP-AD ----
    url = ("https://agora.adknowledgeportal.org/api/v1/genes/comparison?category=RNA%20-%20Differential%20Expression"
           "&subCategory=AD%20Diagnosis%20(males%20and%20females)")
    items = json.loads(get(url))["items"]
    rows = [dict(gene=it["hgnc_symbol"], tissue=t["name"], logfc=t["logfc"], padj=t["adj_p_val"])
            for it in items for t in it["tissues"]]
    a = pd.DataFrame(rows)
    ctx = a[a.tissue != "CBE"].dropna(subset=["logfc", "padj"])
    up = ctx[(ctx.padj < 0.05) & (ctx.logfc > 0)].groupby("gene").size()
    dn = ctx[(ctx.padj < 0.05) & (ctx.logfc < 0)].groupby("gene").size()
    s = pd.DataFrame(index=sorted(ctx.gene.unique()))
    s["n_up"], s["n_dn"] = up.reindex(s.index).fillna(0).astype(int), dn.reindex(s.index).fillna(0).astype(int)
    s["mean_logfc"] = ctx.groupby("gene").logfc.mean()
    s["n_sig_same"] = s[["n_up", "n_dn"]].max(axis=1)
    s["ampad_dir"] = np.where(s.n_up >= s.n_dn, 1, -1)
    s["ampad_hit"] = (s.n_sig_same >= 4) & (s[["n_up", "n_dn"]].min(axis=1) == 0)
    s.index.name = "gene"
    s.to_csv(AMPAD_CSV)

am = pd.read_csv(AMPAD_CSV, index_col=0)
g = pd.read_csv(R2 / "shap_meta_genes_Ridge_celladj.csv", index_col=0)
pc = pd.read_csv(R2 / "per_cohort_shap_rankpct.csv", index_col=0)
rep = pd.read_csv(R2 / "split_half_gene_replication.csv", index_col=0)
REP = rep.index[rep["cross-cohort"] >= 0.7].tolist()
res = {}

# AMP-AD
U = g.index.intersection(am.index)
lab = am.loc[U, "ampad_hit"].astype(bool)
ntop = int(round(len(g) * 0.05))


def prec(rank):  # rank: lower = more important
    return float(lab[rank.loc[U].sort_values().index[:ntop]].mean())


R = [x for x in REP if x in am.index]
hit = am.loc[R, "ampad_hit"].astype(bool)
same = [bool(hit[x] and np.sign(g.loc[x, "direction"]) == am.loc[x, "ampad_dir"]) for x in R]
res["ampad"] = dict(
    n_genes_compared=len(U), base_rate=round(float(lab.mean()), 3), top_n=ntop,
    precision_top_cross_cohort=round(prec(g.mu.rank(ascending=False)), 3),
    precision_top_single_cohort_each={c: round(prec(pc[c]), 3) for c in pc.columns},
    precision_top_DE_meta=round(prec(pd.read_csv(WORK / "published_meta.csv").drop_duplicates("Gene")
                                     .set_index("Gene").FDR_dl.reindex(U).fillna(1).rank()), 3),
    replicated_genes=len(R), replicated_confirmed=int(hit.sum()),
    replicated_confirmed_same_direction=int(sum(same)),
    expected_by_chance=round(float(lab.mean()) * len(R), 1),
    binomial_p=float(stats.binomtest(int(sum(same)), len(R), float(lab.mean()), alternative="greater").pvalue),
    not_confirmed=[x for x, ok in zip(R, same) if not ok])
json.dump(res, open(R2 / "external_validation.json", "w"), indent=1)
print(json.dumps(res, indent=1))
