"""PrivBayes-style synthesizer with degree-2 parent sets and DP structure
selection (exponential mechanism), followed by Laplace-noised conditional
tables. Four attributes only; structure search is exhaustive over parent sets."""
import itertools, json, math, os
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
AGE_BINS = np.array([15, 30, 45, 60, 75, 101])
GRADES = ["G1", "G2", "G3", "G4"]
SEXES = ["Female", "Male"]


def load():
    df = pd.read_csv(os.path.join(ROOT, "data", "lihc", "cohort.tsv"), sep="\t")
    df = df[["AGE", "SEX", "GRADE", "mut_BAP1"]].dropna().rename(columns={"mut_BAP1": "BAP1"})
    df["AGEbin"] = pd.cut(df.AGE, bins=AGE_BINS, labels=False, include_lowest=True).astype(int)
    df["BAP1"] = df.BAP1.astype(int)
    return df[["AGEbin", "SEX", "GRADE", "BAP1"]]


def mi(df, child, parents):
    if not parents:
        return 0.0
    tab = pd.crosstab([df[p] for p in parents], df[child]).values.astype(float)
    n = tab.sum()
    pj = tab / n
    px = pj.sum(1, keepdims=True)
    py = pj.sum(0, keepdims=True)
    nz = pj > 0
    return float(np.sum(pj[nz] * np.log(pj[nz] / (px @ py)[nz])))


def choose_parents(df, child, candidates, eps, rng):
    sets = []
    for k in range(0, min(2, len(candidates)) + 1):
        sets.extend(itertools.combinations(candidates, k))
    scores = np.array([mi(df, child, s) for s in sets])
    # conservative sensitivity of empirical MI under add/remove
    delta = (1.0 / len(df)) * math.log(len(df) + 1)
    logits = eps * scores / (2.0 * delta)
    logits -= logits.max()
    p = np.exp(logits); p /= p.sum()
    return list(sets[rng.choice(len(sets), p=p)])


def noisy_table(df, child, parents, levels, eps, rng):
    shape = tuple(len(levels[p]) for p in parents + [child])
    counts = np.zeros(shape)
    for row in df[parents + [child]].itertuples(index=False):
        idx = tuple(levels[c].index(v) for c, v in zip(parents + [child], row))
        counts[idx] += 1
    counts = np.clip(counts + rng.laplace(0, 1.0 / eps, size=shape), 0, None)
    if counts.sum() <= 0:
        counts = np.ones(shape)
    return counts


def fit_sample(df, eps, seed):
    rng = np.random.default_rng(seed)
    levels = {"AGEbin": list(range(len(AGE_BINS) - 1)), "SEX": SEXES,
              "GRADE": GRADES, "BAP1": [0, 1]}
    order = ["SEX", "GRADE", "AGEbin", "BAP1"]
    eps_struct = 0.5 * eps / len(order)
    eps_cond = 0.5 * eps / len(order)
    parents = {}
    for i, var in enumerate(order):
        parents[var] = choose_parents(df, var, order[:i], eps_struct, rng)
    tables = {var: noisy_table(df, var, parents[var], levels, eps_cond, rng)
              for var in order}
    rows = []
    for _ in range(len(df)):
        row = {}
        for var in order:
            parents_var = parents[var]
            table = tables[var]
            if parents_var:
                pi = tuple(levels[p].index(row[p]) for p in parents_var)
                cond = np.asarray(table[pi]).ravel()
            else:
                cond = np.asarray(table).ravel()
            cond = np.clip(cond.astype(float), 0, None)
            if cond.sum() <= 0:
                cond = np.ones(len(levels[var]))
            cond = cond / cond.sum()
            row[var] = rng.choice(levels[var], p=cond)
        rows.append(row)
    return pd.DataFrame(rows), parents


def evaluate(real, syn):
    rare = syn[syn.BAP1 == 1]
    fem = float(rare.SEX.eq("Female").mean()) if len(rare) else np.nan
    tab = pd.crosstab(syn.BAP1, syn.SEX); n = tab.values.sum()
    exp = np.outer(tab.sum(1), tab.sum(0)) / n
    v = float(np.sqrt(((tab.values - exp) ** 2 / exp).sum() / (n * (min(tab.shape) - 1))))
    return dict(prevalence=float(syn.BAP1.mean()), female=fem,
                gap=(fem - syn.loc[syn.BAP1 == 0, "SEX"].eq("Female").mean()) if len(rare) else np.nan,
                cramers_v=v)


def main():
    real = load()
    out = {"real": evaluate(real, real), "parents": {}}
    for eps in [2.0, 5.0]:
        rows = []
        for seed in range(5):
            syn, parents = fit_sample(real, eps, seed)
            rows.append(evaluate(real, syn))
        agg = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
        for k in ["female", "gap", "cramers_v"]:
            agg[f"sd_{k}"] = float(np.nanstd([r[k] for r in rows]))
        out[f"eps{eps}"] = agg
        out["parents"][f"eps{eps}"] = parents
        print(eps, parents, agg, flush=True)
    with open(os.path.join(os.path.dirname(__file__), "privbayes_official.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
