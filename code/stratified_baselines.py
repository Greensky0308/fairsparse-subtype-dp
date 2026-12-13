"""Stratified-sampling + single CTGAN, and per-subtype TVAE baselines."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from common import load_lihc, fit_generator, cramers_v, rate_gap, SEEDS
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

def featurize(df):
    X = pd.get_dummies(df[["SEX", "GRADE"]], columns=["SEX", "GRADE"]).astype(float)
    X["AGE"] = df["AGE"].astype(float)
    return X

def eval_syn(syn, test, seed, label="BAP1"):
    rare = syn[syn[label] == 1]
    Xs = featurize(syn); Xt = featurize(test).reindex(columns=Xs.columns, fill_value=0)
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed))
    clf.fit(Xs, syn[label])
    auc = roc_auc_score(test[label], clf.predict_proba(Xt)[:, 1]) if syn[label].nunique() > 1 else np.nan
    return dict(prevalence=float(syn[label].mean()),
                female=float(rare.SEX.eq("Female").mean()) if len(rare) else np.nan,
                cramers_v=cramers_v(syn[label], syn.SEX),
                gap=rate_gap(syn, label, "SEX", "Female"),
                auc=float(auc))

def strat_sample_ctgan(train, n, seed):
    rng = np.random.default_rng(seed)
    rare = train[train.BAP1 == 1]
    common = train[train.BAP1 == 0]
    k = len(common)
    bal = pd.concat([common,
                     rare.sample(k, replace=True, random_state=int(rng.integers(1e9)))],
                    ignore_index=True)
    m = fit_generator(bal, "ctgan", seed, epochs=200)
    return m.sample(n).reset_index(drop=True)

def per_subtype_tvae(train, n, seed):
    parts = []
    p = train.BAP1.mean(); n1 = max(1, int(round(n * p)))
    for v, k in [(0, n - n1), (1, n1)]:
        m = fit_generator(train[train.BAP1 == v], "tvae", seed + v, epochs=200)
        s = m.sample(k); s["BAP1"] = v; parts.append(s)
    return pd.concat(parts, ignore_index=True)

def run():
    real = load_lihc(); out = {}
    for name, fn in [("StratifiedCTGAN", strat_sample_ctgan), ("PerSubtypeTVAE", per_subtype_tvae)]:
        rows = []
        for s in SEEDS:
            skf = StratifiedKFold(5, shuffle=True, random_state=s)
            for tr, te in skf.split(real, real.BAP1):
                train = real.iloc[tr].reset_index(drop=True)
                test = real.iloc[te].reset_index(drop=True)
                syn = fn(train, len(train), s)
                rows.append(eval_syn(syn, test, s))
        out[name] = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
        out[name]["auc_sd"] = float(np.nanstd([r["auc"] for r in rows]))
        out[name]["n_folds"] = len(rows)
        print(name, out[name], flush=True)
    with open("stratified_baselines.json", "w") as f: json.dump(out, f, indent=2)

if __name__ == "__main__":
    run()
