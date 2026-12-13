"""Can the rare-subtype generator be made less memorizing without losing the
association? Early stopping and a simpler generator for the rare subtype."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from common import load_lihc, fit_generator, cramers_v, dcr, SEEDS

N_SPLITS = 5
VARIANTS = ["ctgan200", "ctgan100", "ctgan50", "gaussiancopula"]


def fit_rare(sub, variant, seed):
    if variant == "gaussiancopula":
        return fit_generator(sub, "gc", seed)
    epochs = int(variant.replace("ctgan", ""))
    return fit_generator(sub, "ctgan", seed, epochs=epochs)


def run():
    real = load_lihc(); label = "BAP1"
    out = {v: [] for v in VARIANTS}
    for s in SEEDS:
        skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=s)
        for tr, te in skf.split(real, real[label]):
            train = real.iloc[tr].reset_index(drop=True)
            n = len(train); p = train[label].mean(); n1 = max(1, int(round(n * p)))
            common = fit_generator(train[train[label] == 0].drop(columns=[]), "ctgan", s + 5000, epochs=200)
            for v in VARIANTS:
                rare = fit_rare(train[train[label] == 1], v, s)
                syn = pd.concat([common.sample(n - n1), rare.sample(n1)], ignore_index=True)
                syn[label] = [0] * (n - n1) + [1] * n1
                d = dcr(syn, real)
                rare_idx = np.where(real[label].to_numpy() == 1)[0]
                y = np.isin(rare_idx, tr).astype(int)
                auc = roc_auc_score(y, -d[rare_idx]) if len(np.unique(y)) == 2 else np.nan
                rec = syn[syn[label] == 1]
                out[v].append(dict(auc_rare=auc,
                                   prevalence=float(syn[label].mean()),
                                   female=float(rec.SEX.eq("Female").mean()) if len(rec) else np.nan,
                                   cramers_v=cramers_v(syn[label], syn.SEX)))
            print("split", s, tr[0], flush=True)
    summary = {}
    for v, rows in out.items():
        summary[v] = {}
        for k in ["auc_rare", "prevalence", "female", "cramers_v"]:
            vals = [r[k] for r in rows if not (isinstance(r[k], float) and np.isnan(r[k]))]
            summary[v][k] = dict(mean=float(np.mean(vals)) if vals else None,
                                 ci=[float(x) for x in np.percentile(vals, [2.5, 97.5])] if vals else None)
        print(v, summary[v], flush=True)
    with open("mitigation.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    run()
