#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/code"
export FAIRSPARSE_ROOT="$(cd .. && pwd)"

# non-private evaluations
python3 eval_cv.py lihc
python3 eval_extended.py
python3 cv_stability.py
python3 subgroup_auc.py
python3 mia.py lihc
python3 mia_extended.py
python3 mia_rare_perm.py
python3 mitigation.py
python3 nn_disclosure.py
python3 weighted_ctgan.py
python3 posthoc_eval.py
python3 stratified_baselines.py
python3 smote_eval.py
python3 seed_stability.py

# formal DP
python3 dp_marginal.py
python3 dp_marginal_utility.py
python3 nstar.py
python3 dp_vae.py
python3 dp_utility.py

# example synthetic tables
export FAIRSPARSE_ROOT="$(cd .. && pwd)"
mkdir -p ../run_outputs/synthetic
SYNTH_OUT=../run_outputs/synthetic python3 export_synthetic.py

# optional DP marginal baselines (requires smartnoise-synth)
python3 privbayes_official.py
python3 baseline_dp.py || echo "baseline_dp: needs smartnoise-synth for uncached seeds"

# cohort-specific analyses
python3 cca_eval.py
python3 flc_ablation.py

# figures
python3 make_figures.py
