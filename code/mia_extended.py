"""Extended privacy evaluation: per-subtype membership inference, an attribute
inference attack, and fixed-threshold nearest-neighbour disclosure."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import (load_lihc, sample_naive, sample_stratified, sample_conditional, dcr, SEEDS)
from dp_marginal import synthesize

N_SPLITS = 5


def featurize_sex(df):
    X = pd.get_dummies(df[["GRADE", "BAP1"]], columns=["GRADE"], dtype=float)
    X["AGE"] = df["AGE"].astype(float)
    return X


def attack_features(syn, real):
    d = dcr(syn, real)
    d_same = np.full(len(real), np.nan)
    for v in (0, 1):
        idx = real.index[real.BAP1 == v]
        s = syn[syn.BAP1 == v]
        if len(s):
            d_same[idx] = dcr(s, real.loc[idx]) if idx.size else np.nan
    dens = []
    for i in range(len(real)):
        dens.append(int((d[i] < max(1e-6, 0.5 * np.median(d))).sum()))
    return d, d_same, np.array(dens)


def run(methods=("CTGAN", "CondCTGAN", "FairSparse", "DPmarginal"), seeds=SEEDS):
    real = load_lihc()
    label = "BAP1"
    out = {}
    for name in methods:
        rows = []
        for s in seeds:
            skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=s)
            for tr, te in skf.split(real, real[label]):
                train = real.iloc[tr].reset_index(drop=True)
                n = len(train)
                if name == "CTGAN":
                    syn = sample_naive(train, label, n, s)
                elif name == "CondCTGAN":
                    syn = sample_conditional(train, label, n, s)
                elif name == "DPmarginal":
                    syn, _ = synthesize(train, label, 2.0, s, stratified=True)
                else:
                    syn = sample_stratified(train, label, n, s)

                d, d_same, dens = attack_features(syn, real)
                y = np.zeros(len(real), dtype=int); y[tr] = 1
                auc_all = roc_auc_score(y, -d)
                # per-subtype MIA
                auc_sub = {}
                for v in (0, 1):
                    mask = (real[label] == v).to_numpy()
                    if len(np.unique(y[mask])) == 2:
                        auc_sub[v] = roc_auc_score(y[mask], -d[mask])
                    else:
                        auc_sub[v] = np.nan
                # attribute inference: predict SEX from synthetic, score true-sex probability
                try:
                    Xs = featurize_sex(syn)
                    clf = make_pipeline(StandardScaler(),
                                        LogisticRegression(max_iter=2000, class_weight="balanced"))
                    clf.fit(Xs, (syn.SEX == "Female").astype(int))
                    Xr = featurize_sex(real).reindex(columns=Xs.columns, fill_value=0)
                    p = clf.predict_proba(Xr)[:, 1]
                    truth = (real.SEX == "Female").astype(int).to_numpy()
                    attr_score = np.where(truth == 1, p, 1 - p)
                    auc_attr = roc_auc_score(y, attr_score)
                except Exception:
                    auc_attr = np.nan
                # nearest-neighbour disclosure at a fixed threshold
                thr = 0.5 * np.median(d)
                nn_rate = float(np.mean(d[tr] < thr))
                rows.append(dict(auc_all=auc_all,
                                 auc_rare=auc_sub[1], auc_common=auc_sub[0],
                                 auc_attr=auc_attr, nn_rate=nn_rate,
                                 dcr_member=float(np.mean(d[tr])),
                                 dcr_nonmember=float(np.mean(d[y == 0]))))
        def agg(k):
            v = [r[k] for r in rows if not (isinstance(r[k], float) and np.isnan(r[k]))]
            return (float(np.mean(v)), [float(x) for x in np.percentile(v, [2.5, 97.5])]) if v else (None, None)
        out[name] = {k: agg(k) for k in ["auc_all", "auc_rare", "auc_common", "auc_attr", "nn_rate",
                                          "dcr_member", "dcr_nonmember"]}
        out[name]["n_splits"] = len(rows)
        print(name, out[name], flush=True)
    with open("mia_extended_lihc.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    run()
