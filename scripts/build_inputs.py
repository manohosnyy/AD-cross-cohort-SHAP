#!/usr/bin/env python3
"""Harmonize each eligible cohort into standardized pipeline inputs.

Per cohort outputs (cohorts/<ACC>/):
  metadata.csv        GSM-indexed: Group, Age, Sex, Region, Donor, PMI, Braak, QCcorr, QCflag
  gene_matrix.csv.gz  genes x samples (median probe collapse, harmonized HGNC symbols)
  probe_matrix.csv.gz probes x samples (array cohorts, post-scale-fix)
  counts_matrix.csv.gz (RNA-seq cohort only)
  cell_scores.csv     6 marker-set scores (same sets as GSE132903 ML pipeline)
  summary.json
Master: catalog/cohorts_summary.csv
"""
import gzip
import json
import os
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

# Working folder with catalog/ and old/ (GEO series matrices); set AD_WORK or run from the base folder.
ROOT = Path(os.environ.get("AD_WORK", "work"))
COHORTS = ROOT / "cohorts"
CATALOG = ROOT / "catalog"
MAPS = CATALOG / "platform_maps"
OLD = ROOT / "old"

MARKERS = {
    "Neuron": ["RBFOX3", "SYT1", "SNAP25", "SYP", "MAP2", "NEFL", "SLC17A7", "GAD1", "CAMK2A", "GRIN1"],
    "Astrocyte": ["GFAP", "AQP4", "ALDH1L1", "SLC1A3", "GLUL", "S100B", "GJA1"],
    "Microglia": ["AIF1", "TMEM119", "CX3CR1", "P2RY12", "ITGAM", "CSF1R"],
    "Oligodendrocyte": ["MBP", "PLP1", "MOG", "MAG", "MOBP", "CNP"],
    "OPC": ["PDGFRA", "CSPG4", "VCAN"],
    "Endothelial": ["CLDN5", "PECAM1", "VWF", "FLT1"],
}

CONFIGS = {
    "GSE132903": dict(gpl="GPL10558", stratum="primary_array", region_label="Middle temporal gyrus",
                      matrix=str(OLD / "GSE132903_series_matrix.txt.gz")),
    "GSE109887": dict(gpl="IDENTITY", stratum="primary_array", region_label="Middle temporal gyrus"),
    "GSE118553": dict(gpl="GPL10558", stratum="primary_array", region_label="Temporal cortex",
                      primary_region="Temporal_Cortex"),
    "GSE15222": dict(gpl="GPL2700", stratum="primary_array", region_label="Cortex (mixed subregions)"),
    "GSE48350": dict(gpl="GPL570", stratum="primary_array", region_label="Superior frontal gyrus",
                     primary_region="superior frontal gyrus"),
    "GSE122063": dict(gpl="GPL16699", stratum="primary_array", region_label="Temporal cortex",
                      primary_region="temporal cortex", collapse_donor=True),
    "GSE36980": dict(gpl="GPL6244", stratum="primary_array", region_label="Temporal cortex",
                     primary_region="Temporal cortex"),
    "GSE29378": dict(gpl="GPL6947", stratum="primary_array", region_label="Hippocampus CA1",
                     primary_region="CA1"),
    "GSE5281": dict(gpl="GPL570", stratum="secondary_LCM", region_label="LCM neurons (6 regions)",
                    matrix=str(OLD / "replication" / "GSE5281_series_matrix.txt.gz")),
    "GSE125583": dict(gpl="RNASEQ_ENTREZ", stratum="rnaseq", region_label="Fusiform gyrus"),
}


# ---------------------------------------------------------------- utilities
def clean_age(v):
    if v is None:
        return np.nan
    m = re.search(r"(\d+(?:\.\d+)?)", str(v))
    return float(m.group(1)) if m else np.nan


def clean_sex(v):
    s = str(v).strip().lower()
    if s in ("m", "male", "1", "man"):
        return "M"
    if s in ("f", "female", "2", "woman"):
        return "F"
    if s.startswith("m"):
        return "M"
    if s.startswith("f"):
        return "F"
    return np.nan


def char_field(series, *keys):
    """Extract 'key: value' from Sample_characteristics_ch1 strings."""
    out = pd.Series([np.nan] * len(series), index=series.index, dtype=object)
    for k in keys:
        pat = re.compile(re.escape(k) + r"\s*:\s*([^|]+)", re.I)
        got = series.str.extract(pat.pattern, flags=re.I)[0] if False else series.map(
            lambda x: (pat.search(str(x)).group(1).strip() if pat.search(str(x)) else np.nan)
        )
        out = out.fillna(got)
    return out


def load_series_matrix(path):
    expr = pd.read_csv(path, sep="\t", comment="!", index_col=0)
    expr = expr.apply(pd.to_numeric, errors="coerce")
    expr = expr.loc[~expr.index.duplicated(keep="first")]
    expr = expr.dropna(how="all")
    return expr


def parse_matrix_header(path):
    fields = {}
    with gzip.open(path, "rt", errors="replace") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_"):
                parts = line.rstrip("\n").split("\t")
                fields.setdefault(parts[0].lstrip("!"), []).append([p.strip().strip('"') for p in parts[1:]])
    return fields


def quantile_normalize(df):
    X = df.values.astype(float)
    ranks = np.argsort(np.argsort(X, axis=0), axis=0)
    sorted_means = np.sort(X, axis=0).mean(axis=1)
    return pd.DataFrame(sorted_means[ranks], index=df.index, columns=df.columns)


def fix_scale(expr):
    """Return (expr, action). Linear-scale matrices get log2(x+1) + quantile norm."""
    v = expr.values.astype(float)
    mx = np.nanmax(v)
    if mx > 50:
        expr = pd.DataFrame(np.log2(np.clip(v, 0, None) + 1), index=expr.index, columns=expr.columns)
        expr = quantile_normalize(expr)
        return expr, f"linear detected (max={mx:.0f}): log2(x+1)+quantile"
    return expr, f"already log-scale (max={mx:.1f}): unchanged"


def load_gene_alias_map():
    if not (CATALOG / "Homo_sapiens.gene_info.gz").exists():
        return {}, {}
    gi = pd.read_csv(CATALOG / "Homo_sapiens.gene_info.gz", sep="\t", dtype=str)
    gi = gi.rename(columns={"#tax_id": "tax_id"})
    official = {}
    alias = {}
    for _, r in gi.iterrows():
        sym = r["Symbol"]
        official[sym] = sym
    for _, r in gi.iterrows():
        sym = r["Symbol"]
        syns = str(r.get("Synonyms", "-"))
        if syns and syns != "-":
            for s in syns.split("|"):
                if s not in official:  # never override an official symbol
                    alias.setdefault(s, set()).add(sym)
    amap = {k: next(iter(v)) for k, v in alias.items() if len(v) == 1}
    entrez2sym = dict(zip(gi["GeneID"].astype(str), gi["Symbol"]))
    return amap, entrez2sym


def harmonize_symbols(symbols, amap):
    return [amap.get(s, s) for s in symbols]


def collapse_to_genes(expr, gpl, amap, entrez2sym):
    if gpl == "IDENTITY":
        sym = pd.Series(expr.index.astype(str), index=expr.index)
    elif gpl == "RNASEQ_ENTREZ":
        sym = pd.Series(expr.index.astype(str), index=expr.index).map(entrez2sym)
    else:
        mp = pd.read_csv(MAPS / f"{gpl}_probe_gene.csv", dtype=str)
        sym = mp.set_index("probe")["symbol"].reindex(expr.index.astype(str))
        sym.index = expr.index
    keep = sym.notna() & (sym.astype(str) != "") & (sym.astype(str).str.lower() != "nan")
    e = expr.loc[keep].copy()
    e.index = harmonize_symbols(sym[keep].astype(str).tolist(), amap)
    g = e.groupby(level=0).median()
    g.index.name = "Gene"
    return g


def cell_scores(gene_expr):
    """gene_expr: genes x samples. Returns samples x cell types (mean row-z)."""
    z = gene_expr.sub(gene_expr.mean(axis=1), axis=0).div(gene_expr.std(axis=1).replace(0, np.nan), axis=0)
    out = {}
    for ct, genes in MARKERS.items():
        present = [g for g in genes if g in z.index]
        out[ct] = z.loc[present].mean(axis=0) if len(present) >= 2 else pd.Series(np.nan, index=z.columns)
        out[f"{ct}_nGenes"] = len(present)
    return pd.DataFrame(out)


def qc_flags(gene_expr):
    med = gene_expr.median(axis=1)
    corrs = gene_expr.apply(lambda col: np.corrcoef(col, med)[0, 1])
    mad = np.median(np.abs(corrs - corrs.median())) * 1.4826
    thresh = corrs.median() - 3 * mad
    return corrs, (corrs < thresh)


# ---------------------------------------------------------------- parsers
def base_meta(df):
    return pd.DataFrame(index=pd.Index(df["Sample_geo_accession"].astype(str), name="GSM"))


def parse_GSE132903(_df=None):
    m = pd.read_csv(OLD / "GSE132903_sample_metadata.csv", dtype=str)
    out = pd.DataFrame(index=pd.Index(m["GSM"], name="GSM"))
    out["Group"] = np.where(m["Group"] == "AD", "AD", "Control")
    out["Age"] = m["expired_age (years)"].map(clean_age).values
    out["Sex"] = m["Sex"].map(clean_sex).values
    out["Region"] = "Middle temporal gyrus"
    out["Donor"] = out.index
    out["PMI"] = np.nan
    out["Braak"] = np.nan
    return out


def parse_GSE109887(df):
    out = base_meta(df)
    ch = df["Sample_characteristics_ch1"]
    out["Group"] = np.where(df["Sample_source_name_ch1"].str.contains(", AD"), "AD", "Control")
    out["Age"] = char_field(ch, "age").map(clean_age).values
    out["Sex"] = char_field(ch, "gender", "sex").map(clean_sex).values
    out["Region"] = "Middle temporal gyrus"
    out["Donor"] = out.index
    out["PMI"] = np.nan
    out["Braak"] = np.nan
    return out


def parse_GSE118553(df):
    out = base_meta(df)
    ch = df["Sample_characteristics_ch1"]
    dis = char_field(ch, "disease state").astype(str).str.strip()
    out["Group"] = np.where(dis == "AD", "AD", np.where(dis == "control", "Control", "Exclude"))
    out["Age"] = char_field(ch, "age").map(clean_age).values
    out["Sex"] = char_field(ch, "gender", "sex").map(clean_sex).values
    out["Region"] = df["Sample_source_name_ch1"].values
    out["Donor"] = char_field(ch, "individual").astype(str).str.strip().values
    out["PMI"] = np.nan
    out["Braak"] = np.nan
    return out


def parse_GSE15222(df):
    out = base_meta(df)
    src = df["Sample_source_name_ch1"]
    out["Group"] = np.where(src.str.contains("Alzheimer", case=False), "AD", "Control")
    first = df["Sample_characteristics_ch1"].str.split("|").str[0]

    def grab(key):
        return first.str.extract(key + r"_([^,]+)")[0]

    ch = df["Sample_characteristics_ch1"]
    age_kv = char_field(ch, "age").map(clean_age)
    sex_kv = char_field(ch, "gender").map(clean_sex)
    out["Age"] = age_kv.fillna(grab("AGE").map(clean_age)).values
    out["Sex"] = sex_kv.fillna(grab("GENDER").map(clean_sex)).values
    out["Region"] = src.str.extract(r"frozen ([a-z ]*?) ?cortex", flags=re.I)[0].fillna("unspecified").str.strip().values
    out["Donor"] = out.index
    out["PMI"] = grab("PMI").map(clean_age).values
    out["Braak"] = np.nan
    return out


def parse_GSE48350(df):
    out = base_meta(df)
    ch = df["Sample_characteristics_ch1"]
    is_ctl = df["Sample_description"].str.contains("cognitively intact", case=False)
    out["Group"] = np.where(is_ctl, "Control", "AD")
    out["Age"] = char_field(ch, "age (yrs)", "age").map(clean_age).values
    out["Sex"] = char_field(ch, "gender", "sex").map(clean_sex).values
    region = char_field(ch, "brain region").astype(str).str.strip().str.replace("post-central", "postcentral")
    out["Region"] = region.values
    indiv = char_field(ch, "individual").astype(str).str.strip()
    title_donor = df["Sample_title"].str.extract(r"(?:indiv|AD_)(\d+)")[0]
    out["Donor"] = [f"{g}_{d}" if str(d) != "nan" else gsm
                    for g, d, gsm in zip(out["Group"], title_donor, out.index)]
    indiv_vals = indiv.reset_index(drop=True)
    has_comma = indiv_vals.str.contains(",", na=False).values
    out["Donor"] = np.where(has_comma, indiv_vals.values, out["Donor"].values)
    out["PMI"] = np.nan
    out["Braak"] = np.nan
    return out


def parse_GSE122063(df):
    out = base_meta(df)
    ch = df["Sample_characteristics_ch1"]
    diag = char_field(ch, "patient diagnosis").astype(str).str.strip()
    out["Group"] = np.where(diag.str.contains("Alzheimer", case=False), "AD",
                            np.where(diag == "Control", "Control", "Exclude"))
    out["Age"] = char_field(ch, "age").map(clean_age).values
    out["Sex"] = char_field(ch, "Sex", "sex").map(clean_sex).values
    out["Region"] = char_field(ch, "brain region").astype(str).str.strip().values
    out["Donor"] = char_field(ch, "subject id").astype(str).str.strip().values
    out["PMI"] = char_field(ch, "pmi").map(clean_age).values
    out["Braak"] = np.nan
    return out


def parse_GSE36980(df):
    out = base_meta(df)
    src = df["Sample_source_name_ch1"]
    ch = df["Sample_characteristics_ch1"]
    out["Group"] = np.where(src.str.contains(r"of AD brain", case=False), "AD", "Control")
    out["Age"] = char_field(ch, "age").map(clean_age).values
    out["Sex"] = char_field(ch, "Sex", "sex").map(clean_sex).values
    out["Region"] = char_field(ch, "tissue").astype(str).str.strip().values
    out["Donor"] = out.index
    out["PMI"] = np.nan
    out["Braak"] = np.nan
    return out


def parse_GSE29378(df):
    out = base_meta(df)
    ch = df["Sample_characteristics_ch1"]
    out["Group"] = np.where(df["Sample_title"].str.startswith("AD"), "AD", "Control")
    out["Age"] = char_field(ch, "age(years)", "age").map(clean_age).values
    out["Sex"] = char_field(ch, "gender").map(clean_sex).values
    out["Region"] = char_field(ch, "regioninhippocampus").astype(str).str.strip().values
    out["Donor"] = char_field(ch, "subjectnumber").astype(str).str.strip().values
    out["PMI"] = char_field(ch, "postmorteminterval(hours)").map(clean_age).values
    out["Braak"] = char_field(ch, "braakstage(0-6)").map(clean_age).values
    return out


def parse_GSE125583(df):
    out = base_meta(df)
    ch = df["Sample_characteristics_ch1"]
    diag = char_field(ch, "diagnosis").astype(str).str.strip()
    out["Group"] = np.where(diag.str.contains("Alzheimer", case=False), "AD", "Control")
    out["Age"] = char_field(ch, "age").map(clean_age).values
    out["Sex"] = char_field(ch, "Sex", "sex").map(clean_sex).values
    out["Region"] = "Fusiform gyrus"
    out["Donor"] = char_field(ch, "case id").astype(str).str.strip().values
    out["PMI"] = np.nan
    out["Braak"] = np.nan
    return out


def parse_GSE5281(matrix_path):
    hdr = parse_matrix_header(matrix_path)
    gsm = hdr["Sample_geo_accession"][0]
    titles = hdr["Sample_title"][0]
    out = pd.DataFrame(index=pd.Index(gsm, name="GSM"))
    out["Group"] = ["AD" if "affected" in t else "Control" for t in titles]
    out["Age"] = np.nan
    sex = [np.nan] * len(gsm)
    for row in hdr.get("Sample_characteristics_ch1", []):
        if row and row[0].lower().startswith("sex"):
            sex = [clean_sex(r.split(":", 1)[1]) if ":" in r else np.nan for r in row]
    out["Sex"] = sex
    out["Region"] = [re.match(r"([A-Za-z]+)", t).group(1) if re.match(r"([A-Za-z]+)", t) else "" for t in titles]
    out["Donor"] = out.index
    out["PMI"] = np.nan
    out["Braak"] = np.nan
    return out


PARSERS = {
    "GSE109887": parse_GSE109887, "GSE118553": parse_GSE118553, "GSE15222": parse_GSE15222,
    "GSE48350": parse_GSE48350, "GSE122063": parse_GSE122063, "GSE36980": parse_GSE36980,
    "GSE29378": parse_GSE29378, "GSE125583": parse_GSE125583,
}


def build_rnaseq_counts(acc, meta, entrez2sym, amap):
    tar_path = COHORTS / acc / f"{acc}_RAW.tar"
    counts = {}
    with tarfile.open(tar_path) as tf:
        members = {m.name.split("_")[0]: m for m in tf.getmembers()}
        for gsm in meta.index:
            m = members.get(gsm)
            if m is None:
                print(f"  !! no count file for {gsm}")
                continue
            raw = tf.extractfile(m).read()
            text = gzip.decompress(raw).decode("utf-8", "ignore")
            lines = [ln for ln in text.splitlines() if not ln.startswith("#")]
            from io import StringIO
            t = pd.read_csv(StringIO("\n".join(lines)), sep="\t", dtype={"ID_REF": str})
            counts[gsm] = t.set_index("ID_REF")["count"]
    cnt = pd.DataFrame(counts).fillna(0).astype(int)
    sym = pd.Series(cnt.index.astype(str)).map(entrez2sym)
    keep = sym.notna()
    cnt = cnt.loc[keep.values]
    cnt.index = harmonize_symbols(sym[keep].astype(str).tolist(), amap)
    cnt = cnt.groupby(level=0).sum()
    cnt.index.name = "Gene"
    return cnt


def logcpm(counts):
    lib = counts.sum(axis=0)
    cpm = counts.div(lib, axis=1) * 1e6
    keep = (cpm > 1).sum(axis=1) >= 10
    lc = np.log2(cpm.loc[keep] + 0.5)
    return lc, int(keep.sum())


# ---------------------------------------------------------------- main
def process(acc, cfg, amap, entrez2sym):
    print(f"\n=== {acc} ({cfg['stratum']}, {cfg['gpl']}) ===")
    cdir = COHORTS / acc
    cdir.mkdir(parents=True, exist_ok=True)
    matrix_path = Path(cfg.get("matrix", cdir / f"{acc}_series_matrix.txt.gz"))

    if acc == "GSE132903":
        meta = parse_GSE132903()
    elif acc == "GSE5281":
        meta = parse_GSE5281(matrix_path)
    else:
        raw = pd.read_csv(cdir / f"{acc}_samples_raw.csv", dtype=str).fillna("")
        meta = PARSERS[acc](raw)

    meta = meta[meta["Group"].isin(["AD", "Control"])]
    if cfg.get("primary_region"):
        meta = meta[meta["Region"].astype(str) == cfg["primary_region"]]
    print(f"  samples after group/region filter: {len(meta)} "
          f"(AD={int((meta.Group == 'AD').sum())}, CTL={int((meta.Group == 'Control').sum())})")

    summary = dict(accession=acc, gpl=cfg["gpl"], stratum=cfg["stratum"],
                   region_label=cfg["region_label"])
    counts = None
    if cfg["gpl"] == "RNASEQ_ENTREZ":
        counts = build_rnaseq_counts(acc, meta, entrez2sym, amap)
        gene, nkept = logcpm(counts)
        probe = None
        summary["scale_action"] = f"counts; logCPM for cell/ML (genes CPM>1 in >=10: {nkept}); voom in R for DE"
        meta = meta.loc[[c for c in gene.columns if c in meta.index]]
    else:
        expr = load_series_matrix(matrix_path)
        common = [c for c in meta.index if c in expr.columns]
        meta = meta.loc[common]
        expr = expr[common]
        expr, action = fix_scale(expr)
        summary["scale_action"] = action
        if cfg.get("collapse_donor"):
            expr = expr.T.groupby(meta["Donor"].astype(str).values).mean().T
            meta = meta.groupby(meta["Donor"].astype(str)).first()
            meta.index.name = "GSM"
            print(f"  donor-collapsed to {len(meta)} samples")
        probe = expr
        gene = collapse_to_genes(expr, cfg["gpl"], amap, entrez2sym)

    meta = meta.loc[gene.columns]
    corrs, flags = qc_flags(gene)
    meta["QCcorr"] = corrs.values
    meta["QCflag"] = flags.values
    cs = cell_scores(gene)

    meta.to_csv(cdir / "metadata.csv")
    gene.to_csv(cdir / "gene_matrix.csv.gz")
    if probe is not None:
        probe.to_csv(cdir / "probe_matrix.csv.gz")
    if counts is not None:
        counts.loc[:, gene.columns].to_csv(cdir / "counts_matrix.csv.gz")
    cs.to_csv(cdir / "cell_scores.csv")

    summary.update(
        n_AD=int((meta.Group == "AD").sum()), n_Control=int((meta.Group == "Control").sum()),
        n_samples=int(len(meta)), n_genes=int(gene.shape[0]),
        n_probes=int(probe.shape[0]) if probe is not None else int(gene.shape[0]),
        age_available=float(meta["Age"].notna().mean()), sex_available=float(meta["Sex"].notna().mean()),
        qc_flagged=int(meta["QCflag"].sum()),
        neuron_markers_present=int(cs["Neuron_nGenes"].iloc[0]) if "Neuron_nGenes" in cs else 0,
    )
    (cdir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"  genes={summary['n_genes']} probes={summary['n_probes']} QCflag={summary['qc_flagged']} "
          f"age_avail={summary['age_available']:.2f} sex_avail={summary['sex_available']:.2f}")
    return summary


def main():
    only = sys.argv[1:] or list(CONFIGS)
    amap, entrez2sym = load_gene_alias_map()
    print(f"alias map: {len(amap)} unambiguous synonyms")
    rows = []
    for acc in only:
        try:
            rows.append(process(acc, CONFIGS[acc], amap, entrez2sym))
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"!! {acc} FAILED: {exc}")
    if rows:
        prev = CATALOG / "cohorts_summary.csv"
        new = pd.DataFrame(rows)
        if prev.exists():
            old = pd.read_csv(prev)
            old = old[~old["accession"].isin(new["accession"])]
            new = pd.concat([old, new], ignore_index=True)
        new.to_csv(prev, index=False)
        print("\nwrote", prev)
        print(new.to_string(index=False))


if __name__ == "__main__":
    main()
