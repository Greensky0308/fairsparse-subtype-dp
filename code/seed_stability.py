"""Seed stability of FairSparse on the LIHC cohort (R2 #8)."""
import json
import numpy as np
from scipy import stats
from common import load_lihc, sample_stratified, sample_naive, SEEDS


def metrics(syn, real):
    rare = syn[syn.BAP1 == 1]
    return dict(prevalence=float(syn.BAP1.mean()),
                female_in_rare=float(rare.SEX.eq("Female").mean()) if len(rare) else None,
                rare_age_ks=float(stats.ks_2samp(real.loc[real.BAP1 == 1, "AGE"], rare.AGE).statistic)
                if len(rare) >= 2 else None,
                age_median=float(rare.AGE.median()) if len(rare) else None)


def main():
    real = load_lihc()
    out = {}
    for name, fn in [("FairSparse", lambda s: sample_stratified(real, "BAP1", len(real), s)),
                     ("CTGAN", lambda s: sample_naive(real, "BAP1", len(real), s))]:
        rows = [metrics(fn(s), real) for s in SEEDS]
        out[name] = {k: dict(mean=float(np.mean([r[k] for r in rows if r[k] is not None])),
                             sd=float(np.std([r[k] for r in rows if r[k] is not None])),
                             values=[None if r[k] is None else round(r[k], 4) for r in rows])
                     for k in rows[0]}
        print(name, out[name], flush=True)
    with open("seed_stability.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
