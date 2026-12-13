"""Established marginal-based DP synthesizers (MST, AIM) as baselines.
Run with an isolated environment that has smartnoise-synth installed."""
import json, os, hashlib
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
df = pd.read_csv(os.path.join(ROOT, "data", "lihc", "cohort.tsv"), sep="\t")
df = df[["AGE", "SEX", "GRADE", "mut_BAP1"]].dropna().rename(columns={"mut_BAP1": "BAP1"})
df["BAP1"] = df["BAP1"].astype(int)

CACHE = os.path.join(ROOT, "data", "synthetic", "baselines")
os.makedirs(CACHE, exist_ok=True)

def get_syn(name, eps, seed):
    path = os.path.join(CACHE, f"{name}_eps{eps}_seed{seed}.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    from snsynth import Synthesizer
    np.random.seed(seed)
    s = Synthesizer.create(name, epsilon=eps, verbose=False)
    s.fit(df, categorical_columns=["SEX", "GRADE", "BAP1"], continuous_columns=["AGE"], preprocessor_eps=0.5)
    syn = s.sample(len(df))
    syn.to_csv(path, index=False)
    return syn

def cramers_v(x, y):
    tab = pd.crosstab(x, y)
    if tab.shape[0] < 2 or tab.shape[1] < 2: return 0.0
    chi2 = 0.0; n = tab.values.sum()
    exp = np.outer(tab.sum(1), tab.sum(0)) / n
    chi2 = ((tab.values - exp) ** 2 / exp).sum()
    return float(np.sqrt(chi2 / (n * (min(tab.shape) - 1))))

out = {"real": dict(prevalence=float(df.BAP1.mean()),
                    female=float(df.loc[df.BAP1 == 1, "SEX"].eq("Female").mean()),
                    cramers_v=cramers_v(df.BAP1, df.SEX),
                    gap=float(df.loc[df.BAP1 == 1, "SEX"].eq("Female").mean() - df.loc[df.BAP1 == 0, "SEX"].eq("Female").mean()))}
for eps in [2.0, 5.0]:
    for name in ["mst", "aim"]:
        rows = []
        for seed in range(5):
            syn = get_syn(name, eps, seed)
            syn["BAP1"] = syn["BAP1"].round().clip(0, 1).astype(int)
            rare = syn[syn.BAP1 == 1]
            fem = float(rare.SEX.eq("Female").mean()) if len(rare) else np.nan
            rows.append(dict(prevalence=float(syn.BAP1.mean()), female=fem,
                             cramers_v=cramers_v(syn.BAP1, syn.SEX),
                             gap=(fem - syn.loc[syn.BAP1 == 0, "SEX"].eq("Female").mean()) if len(rare) else np.nan))
        agg = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
        for k in ["female", "gap", "cramers_v"]:
            agg[f"sd_{k}"] = float(np.nanstd([r[k] for r in rows]))
        agg["runs"] = rows
        out[f"{name}_eps{eps}"] = agg
        print(name, eps, out[f"{name}_eps{eps}"], flush=True)
with open(os.path.join(os.path.dirname(__file__), "baseline_dp.json"), "w") as f:
    json.dump(out, f, indent=2)
