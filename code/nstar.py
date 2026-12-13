"""Minimum preservable subtype size n* under formal DP: vary the number of
BAP1-mutant patients and measure whether the subtype-sex association survives
subtype-conditioned DP marginal release."""
import json
import numpy as np
from common import load_lihc, cramers_v, rate_gap
from dp_marginal import synthesize

N_SUB = [3, 5, 8, 12, 16, 19]
EPS = [2.0, 5.0]
N_DRAWS = 30


def main():
    real = load_lihc()
    rare = real[real.BAP1 == 1]
    out = {"real": dict(n_rare=int(len(rare)),
                        female_in_rare=float(rare.SEX.eq("Female").mean()),
                        cramers_v=cramers_v(real.BAP1, real.SEX),
                        rate_gap=rate_gap(real, "BAP1", "SEX", "Female"))}
    for eps in EPS:
        rows = {}
        for n_sub in N_SUB:
            vals = []
            rng = np.random.default_rng(2024)
            for draw in range(N_DRAWS):
                idx = rng.choice(len(rare), size=n_sub, replace=False)
                sub = rare.iloc[idx]
                base = real[real.BAP1 == 0]
                import pandas as pd
                cohort = pd.concat([base, sub]).reset_index(drop=True)
                syn, _ = synthesize(cohort, "BAP1", eps, seed=draw + 1000)
                rec = syn[syn.BAP1 == 1]
                vals.append(dict(
                    has_rare=len(rec) > 0,
                    female_in_rare=float(rec.SEX.eq("Female").mean()) if len(rec) else np.nan,
                    cramers_v=cramers_v(syn.BAP1, syn.SEX),
                    rate_gap=rate_gap(syn, "BAP1", "SEX", "Female") if len(rec) else np.nan,
                ))
            fem = [v["female_in_rare"] for v in vals if not np.isnan(v["female_in_rare"])]
            gap = [v["rate_gap"] for v in vals if not np.isnan(v["rate_gap"])]
            rows[str(n_sub)] = {
                "frac_recovered": float(np.mean([v["has_rare"] for v in vals])),
                "female_mean": float(np.mean(fem)) if fem else None,
                "female_sd": float(np.std(fem)) if fem else None,
                "cramers_mean": float(np.mean([v["cramers_v"] for v in vals])),
                "cramers_sd": float(np.std([v["cramers_v"] for v in vals])),
                "gap_mean": float(np.mean(gap)) if gap else None,
            }
            print(f"eps={eps} n_sub={n_sub}", rows[str(n_sub)], flush=True)
        out[f"eps{eps}"] = rows
    # empirical floor: smallest n whose mean association stays within 0.10 of real
    real_v = out["real"]["cramers_v"]
    n_star = {}
    for eps in EPS:
        ok = [n for n in N_SUB if out[f"eps{eps}"][str(n)]["cramers_mean"] >= real_v - 0.10]
        n_star[str(eps)] = min(ok) if ok else None
    out["n_star"] = n_star
    with open("nstar_lihc.json", "w") as f:
        json.dump(out, f, indent=2)
    print("n_star", n_star)


if __name__ == "__main__":
    main()
