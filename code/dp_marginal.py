"""FairSparse-DP: subtype-conditioned marginal release with Laplace noise.

Pure epsilon-DP (delta = 0). The privacy unit is the patient: each patient
increments at most one cell per histogram and one subtype count. Budget is
composed explicitly and reported. Unconditional variant drops the conditioning.
"""
import json
import numpy as np
import pandas as pd
from common import load_lihc, cramers_v, rate_gap

AGE_BINS = np.array([15, 30, 45, 60, 75, 101])
GRADES = ["G1", "G2", "G3", "G4"]
SEXES = ["Female", "Male"]


def add_laplace(counts, epsilon, rng):
    noisy = counts + rng.laplace(0, 1.0 / epsilon, size=counts.shape)
    return np.clip(noisy, 0, None)


def hist_marginal(series, categories, epsilon, rng):
    counts = np.array([(series == c).sum() for c in categories], float)
    noisy = add_laplace(counts, epsilon, rng)
    if noisy.sum() <= 0:
        noisy = np.ones_like(counts)  # data-independent fallback keeps DP
    return noisy / noisy.sum()


def age_bin_marginal(age, epsilon, rng):
    counts = np.histogram(age, bins=AGE_BINS)[0].astype(float)
    noisy = add_laplace(counts, epsilon, rng)
    return noisy / noisy.sum()


def sample_from_marginals(sex_p, grade_p, age_p, n, rng):
    sex = rng.choice(SEXES, size=n, p=sex_p)
    grade = rng.choice(GRADES, size=n, p=grade_p)
    bins = rng.choice(len(AGE_BINS) - 1, size=n, p=age_p)
    age = rng.uniform(AGE_BINS[bins], AGE_BINS[bins + 1])
    return pd.DataFrame({"AGE": age, "SEX": sex, "GRADE": grade})


def synthesize(real, label, eps_total, seed, stratified=True):
    rng = np.random.default_rng(seed)
    n = len(real)
    if stratified:
        n_features = 2 * 3  # 2 subtypes x (sex, grade, age)
        eps_count = 0.5 * eps_total / 3.0
        eps_feat = (eps_total - eps_count) / n_features
        n1 = real[label].sum()
        n1_hat = float(np.clip(n1 + rng.laplace(0, 1.0 / eps_count), 0, n))
        p1 = n1_hat / n
        counts = [int(round(500 * p1)), 500 - int(round(500 * p1))]
        parts = []
        for value, n_part in zip([1, 0], counts):
            sub = real[real[label] == value]
            sex_p = hist_marginal(sub.SEX.astype(str), SEXES, eps_feat, rng)
            grade_p = hist_marginal(sub.GRADE.astype(str), GRADES, eps_feat, rng)
            age_p = age_bin_marginal(sub.AGE, eps_feat, rng)
            part = sample_from_marginals(sex_p, grade_p, age_p, n_part, rng)
            part[label] = value
            parts.append(part)
        return pd.concat(parts, ignore_index=True), eps_total
    # unconditional: one set of marginals over the whole cohort
    eps_count = eps_total / 4
    eps_feat = eps_total / 4
    sex_p = hist_marginal(real.SEX.astype(str), SEXES, eps_feat, rng)
    grade_p = hist_marginal(real.GRADE.astype(str), GRADES, eps_feat, rng)
    age_p = age_bin_marginal(real.AGE, eps_feat, rng)
    syn = sample_from_marginals(sex_p, grade_p, age_p, 500, rng)
    # subtype drawn from a noisy count (sensitivity 1 on the count)
    n1_hat = float(np.clip(real[label].sum() + rng.laplace(0, 1.0 / eps_count), 0, n))
    syn[label] = (rng.random(500) < n1_hat / n).astype(int)
    return syn, eps_total


def run(epsilons=(2.0, 5.0, 10.0, 20.0), seeds=tuple(range(10))):
    real = load_lihc()
    out = {"real": dict(prevalence=float(real.BAP1.mean()),
                        female_in_rare=float(real.loc[real.BAP1 == 1, "SEX"].eq("Female").mean()),
                        cramers_v=cramers_v(real.BAP1, real.SEX),
                        rate_gap=rate_gap(real, "BAP1", "SEX", "Female"))}
    for strat in [True, False]:
        tag = "stratified" if strat else "unconditional"
        out[tag] = {}
        for eps in epsilons:
            rows = []
            for s in seeds:
                syn, eps_used = synthesize(real, "BAP1", eps, s, stratified=strat)
                rows.append(dict(
                    prevalence=float(syn.BAP1.mean()),
                    female_in_rare=float(syn.loc[syn.BAP1 == 1, "SEX"].eq("Female").mean()),
                    cramers_v=cramers_v(syn.BAP1, syn.SEX),
                    rate_gap=rate_gap(syn, "BAP1", "SEX", "Female"),
                    age_mean=float(syn.AGE.mean()),
                ))
            agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            agg["sd_female_in_rare"] = float(np.std([r["female_in_rare"] for r in rows]))
            out[tag][f"eps{eps}"] = agg
            print(tag, eps, agg, flush=True)
    with open("dp_marginal_lihc.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    run()
