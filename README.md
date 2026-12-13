# FairSparse — code and synthetic data

This repository contains the analysis code and synthetic data for the FairSparse study
of subtype-stratified synthetic data under patient-level differential privacy.

## Contents

- `code/` — analysis code (Python).
- `data/` — de-identified, public-source cohort files used by the code.
  `data/cohort.tsv` is TCGA-CHOL; `data/lihc/cohort.tsv` is TCGA-LIHC;
  `data/fibrolamellar/cohort.tsv` is the fibrolamellar-spectrum cohort.
- `data/synthetic/` — synthetic datasets produced by the final models:
  - `lihc_fairsparse_synthetic.csv` (subtype-stratified CTGAN, seed 42)
  - `lihc_dp_marginal_eps2_synthetic.csv` (formal ε = 2, δ = 0 marginal release)
  - `cca_conditional_synthetic.csv` (conditional CTGAN, seed 42)
  - `flc_fairsparse_synthetic.csv` (subtype-stratified CTGAN, seed 42)

The synthetic files contain no real patient identifiers. Each CSV is one example draw
(seed 42); means and SDs over seeds are in the supplementary tables. The cohort files contain
only the clinical and mutation columns used by the code, derived from public sources.

## Data sources

- TCGA-CHOL and TCGA-LIHC: cBioPortal / NCI Genomic Data Commons.
- Fibrolamellar-spectrum cohort: GSE181922 (Francisco et al.) and the LICA-FR
  cohort (Hirsch et al.).

## Environment

Python 3.14. Install:

```
pip install -r requirements.txt
```

## Reproducing the results

All scripts read the cohort files under `data/`; `common.py` locates the package root
automatically, so `FAIRSPARSE_ROOT` is optional. Results are written as JSON in the
working directory.

```
cd code
export FAIRSPARSE_ROOT=$(cd .. && pwd)
bash ../run_all.sh               # full pipeline (hours; DP-SGD is the slow part)

Or run steps individually:
python3 eval_cv.py lihc          # patient-level CV
python3 mia.py lihc              # holdout closest-record MIA
python3 eval_extended.py         # multi-variable fidelity, no-age AUC, baselines
python3 dp_marginal.py           # formal DP marginal release
python3 dp_marginal_utility.py   # held-out utility of the DP release
python3 nstar.py                 # n* boundary
python3 seed_stability.py        # seed stability
python3 cca_eval.py              # CCA conditional implementation
python3 flc_ablation.py          # source-versus-subtype ablation
python3 smote_eval.py            # SMOTE and random oversampling
python3 make_figures.py          # main figures (PDF/TIF)
```

The DP-SGD comparator (`dp_vae.py`, `dp_utility.py`) is heavier and can be run separately.
`export_synthetic.py` writes the four example CSVs in `data/synthetic/`. The MST/AIM
and PrivBayes baselines require `smartnoise-synth`; `baseline_dp.py` and
`privbayes_official.py` are included and can be run separately. Scripts write JSON results to the working directory; baseline_dp.py and privbayes_official.py write their JSON to code/.

## License

Code: MIT (see `LICENSE`). Synthetic data: CC BY 4.0 (see `LICENSE-DATA`).

## Notes

- The four CSVs in `data/synthetic/` are fixed seed-42 examples; `export_synthetic.py` writes to `SYNTH_OUT` when set, otherwise to `data/synthetic/`.
- The FLC example is a 500-record full-cohort draw; the source-stratification ablation uses fold-matched synthetic cohorts.
- Cohort files retain extra columns, but the code uses AGE, SEX, GRADE and the subtype label only.
- MST/AIM allocate 0.5 of the stated epsilon to DP preprocessing; the synthesizer uses the remainder, so the total remains epsilon.
