"""Write the four example synthetic CSVs used in the deposit (seed 42)."""
import os
import pandas as pd
from common import load_lihc, load_cca, load_flc, sample_stratified, sample_conditional
from dp_marginal import synthesize

OUT = os.environ.get("SYNTH_OUT") or os.path.join(os.path.dirname(__file__), "..", "data", "synthetic")
os.makedirs(OUT, exist_ok=True)

lihc = load_lihc()
pd.DataFrame(sample_stratified(lihc, "BAP1", 500, 42)).to_csv(
    os.path.join(OUT, "lihc_fairsparse_synthetic.csv"), index=False)
syn, _ = synthesize(lihc, "BAP1", 2.0, 42, stratified=True)
syn.to_csv(os.path.join(OUT, "lihc_dp_marginal_eps2_synthetic.csv"), index=False)

cca = load_cca()
pd.DataFrame(sample_conditional(cca, "IDH", 500, 42)).to_csv(
    os.path.join(OUT, "cca_conditional_synthetic.csv"), index=False)

flc = load_flc()[["AGE", "SEX", "fusion"]]
pd.DataFrame(sample_stratified(flc, "fusion", 500, 42)).to_csv(
    os.path.join(OUT, "flc_fairsparse_synthetic.csv"), index=False)
print("wrote synthetic CSVs to", OUT)
