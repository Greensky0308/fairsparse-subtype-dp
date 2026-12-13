# Data

All files are de-identified and derived from public, open-access sources. No controlled-access or individual-identifiable data are included.

- `lihc/cohort.tsv` — TCGA-LIHC clinical and mutation table (cBioPortal / NCI Genomic Data Commons; accession TCGA-LIHC). Columns used: AGE, SEX, GRADE, mut_BAP1.
- `cohort.tsv` — TCGA-CHOL clinical and mutation table (cBioPortal / GDC; accession TCGA-CHOL). Columns used: AGE, SEX, GRADE, IDH_mutant.
- `fibrolamellar/cohort.tsv` — fibrolamellar-spectrum cohort assembled from GSE181922 and the LICA-FR series. Columns used: AGE, SEX, fusion_status, cohort.
- `synthetic/` — synthetic records produced by the models; no real patient records.
- `synthetic/baselines/` — fixed synthetic tables for the MST and AIM baselines.

Extra columns present in the source tables are retained but not used by the analysis code.
