# Bundled inputs

`scripts/setup_work.sh` copies these files into `<base_folder>/work/`. Everything else comes from public
downloads: the GEO series matrices and the Enrichr gene-set libraries.

| File | Source and content |
|---|---|
| `catalog/Homo_sapiens.gene_info.gz` | NCBI Gene, human gene info; used to harmonize gene symbols and aliases |
| `catalog/platform_maps/GPL*_probe_gene.csv` | Probe-to-gene maps for the six array platforms, from the GEO platform annotation files |
| `sample_tables/<GSE>_samples_raw.csv` | Sample characteristics parsed from the header of each GEO series matrix; `build_inputs.py` maps them to diagnosis, age, sex and brain region |
| `sample_tables/GSE132903_sample_metadata.csv` | Sample characteristics of GSE132903 (diagnosis, age, sex) |
| `de_meta_analysis_M1.csv` | Random-effects meta-analysis of per-cohort limma differential expression (AD vs control, adjusted for age and sex) in the same eight cohorts, with sensitivity columns: neuron-score adjustment (`*_M3`), the RNA-seq cohort GSE125583 (`*_with_rnaseq`) and laser-captured neurons from GSE5281 (`lcm_*`). It is used as the comparison in Fig. 7 and reproduction analysis 2. Columns `Tier` and `m3_pass` define the 141 DE meta-analysis genes. |
| `checksums.md5` | MD5 of the GEO series matrices and gene-set files used for the published results; checked by `setup_work.sh` |
