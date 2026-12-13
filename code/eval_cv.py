"""Patient-level cross-validation: generators are retrained inside each training
fold, the classifier is trained on synthetic data from that fold only, and AUC is
measured on the held-out real patients. Repeated over seeds; reports bootstrap CI.
"""
import json, sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from common import (load_lihc, load_cca, sample_naive, sample_stratified,
                    sample_conditional, cramers_v, rate_gap, SEEDS)
import conditional_tvae as CT

N_SPLITS = 5


def featurize(df, label):
    X = pd.get_dummies(df[["SEX", "GRADE"]], columns=["SEX", "GRADE"]).astype(float)
    X["AGE"] = df["AGE"].astype(float)
    return X


def make_clf(seed):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed))


def eval_fold(train, test, label, method, seed):
    n = len(train)
    if method == "CTGAN":
        syn = sample_naive(train, label, n, seed)
    elif method == "CondCTGAN":
        syn = sample_conditional(train, label, n, seed)
    elif method == "FairSparse":
        syn = sample_stratified(train, label, n, seed)
    elif method == "TVAE":
        syn = sample_naive(train, label, n, seed, kind="tvae")
    elif method == "CondTVAE":
        model = CT.fit(train, seed, epochs=800)
        syn = CT.sample(model, n, float(train[label].mean()), seed + 7)
    else:
        raise ValueError(method)

    cols = featurize(test, label).columns
    Xs = featurize(syn, label).reindex(columns=cols, fill_value=0)
    Xt = featurize(test, label)
    auc = np.nan
    if syn[label].nunique() > 1:
        clf = make_clf(seed)
        clf.fit(Xs, syn[label])
        auc = roc_auc_score(test[label], clf.predict_proba(Xt)[:, 1])

    rare = syn.loc[syn[label] == 1, "AGE"]
    rare_real = test.loc[test[label] == 1, "AGE"]
    return dict(
        auc=float(auc) if not np.isnan(auc) else None,
        prevalence=float(syn[label].mean()),
        cramers_v=cramers_v(syn[label], syn["SEX"]),
        rate_gap=rate_gap(syn, label, "SEX", "Female"),
        age_ks=float(stats.ks_2samp(test["AGE"], syn["AGE"]).statistic),
        rare_age_ks=float(stats.ks_2samp(rare_real, rare).statistic) if len(rare) >= 2 else None,
        female_in_rare=float(syn.loc[syn[label] == 1, "SEX"].eq("Female").mean()) if (syn[label] == 1).sum() else None,
    )


def run(dataset="lihc", methods=("CTGAN", "CondCTGAN", "FairSparse", "TVAE", "CondTVAE"), seeds=SEEDS):
    real = load_lihc() if dataset == "lihc" else load_cca()
    label = "BAP1" if dataset == "lihc" else "IDH"
    # real-data comparator: patient-level CV
    real_auc = []
    for s in seeds:
        skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=s)
        for tr, te in skf.split(real, real[label]):
            Xtr = featurize(real.iloc[tr], label)
            Xte = featurize(real.iloc[te], label).reindex(columns=Xtr.columns, fill_value=0)
            clf = make_clf(s)
            clf.fit(Xtr, real.iloc[tr][label])
            real_auc.append(roc_auc_score(real.iloc[te][label], clf.predict_proba(Xte)[:, 1]))
    out = {"real": dict(auc_mean=float(np.mean(real_auc)), auc_sd=float(np.std(real_auc)),
                        auc_ci=[float(x) for x in np.percentile(real_auc, [2.5, 97.5])],
                        prevalence=float(real[label].mean()),
                        cramers_v=cramers_v(real[label], real["SEX"]),
                        rate_gap=rate_gap(real, label, "SEX", "Female"),
                        female_in_rare=float(real.loc[real[label] == 1, "SEX"].eq("Female").mean()))}
    print("real", out["real"], flush=True)
    for method in methods:
        rows = []
        for s in seeds:
            skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=s)
            for tr, te in skf.split(real, real[label]):
                train = real.iloc[tr].reset_index(drop=True)
                test = real.iloc[te].reset_index(drop=True)
                rows.append(eval_fold(train, test, label, method, s))
        agg = {}
        for k in rows[0]:
            vals = [r[k] for r in rows if r[k] is not None and not (isinstance(r[k], float) and np.isnan(r[k]))]
            agg[k] = float(np.mean(vals)) if vals else None
            if k == "auc":
                agg["auc_ci"] = [float(x) for x in np.percentile(vals, [2.5, 97.5])] if vals else None
        out[method] = agg
        print(method, json.dumps(agg), flush=True)
    with open(f"cv_{dataset}.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    ds = sys.argv[1] if len(sys.argv) > 1 else "lihc"
    run(ds)
