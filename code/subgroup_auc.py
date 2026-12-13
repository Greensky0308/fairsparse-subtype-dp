"""Patient-level CV with overall and subtype-specific AUC."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from common import load_lihc, sample_naive, sample_conditional, sample_stratified, SEEDS


def featurize(df):
    X = pd.get_dummies(df[["SEX", "GRADE"]], columns=["SEX", "GRADE"]).astype(float)
    X["AGE"] = df["AGE"].astype(float)
    return X


def run(methods=("CTGAN", "CondCTGAN", "FairSparse"), seeds=SEEDS):
    real = load_lihc(); label = "BAP1"; out = {}
    for m in methods:
        rows = []
        for s in seeds:
            skf = StratifiedKFold(5, shuffle=True, random_state=s)
            for tr, te in skf.split(real, real[label]):
                train = real.iloc[tr].reset_index(drop=True)
                test = real.iloc[te].reset_index(drop=True)
                if m == "CTGAN":
                    syn = sample_naive(train, label, len(train), s)
                elif m == "CondCTGAN":
                    syn = sample_conditional(train, label, len(train), s)
                else:
                    syn = sample_stratified(train, label, len(train), s)
                Xs = featurize(syn); cols = featurize(test).columns
                Xs = Xs.reindex(columns=cols, fill_value=0); Xt = featurize(test)
                clf = make_pipeline(StandardScaler(),
                                    LogisticRegression(max_iter=2000, class_weight="balanced", random_state=s))
                clf.fit(Xs, syn[label]); p = clf.predict_proba(Xt)[:, 1]
                pred = (p >= 0.5).astype(int)
                rare = test[label] == 1; common = test[label] == 0
                rec = dict(auc_all=roc_auc_score(test[label], p),
                           sens_rare=float(pred[rare].mean()) if rare.sum() else np.nan,
                           spec_common=float(1 - pred[common].mean()) if common.sum() else np.nan,
                           mean_p_rare=float(p[rare].mean()) if rare.sum() else np.nan,
                           mean_p_common=float(p[common].mean()) if common.sum() else np.nan)
                rows.append(rec)
        out[m] = {}
        for k in ["auc_all", "sens_rare", "spec_common", "mean_p_rare", "mean_p_common"]:
            vals = [r[k] for r in rows if not (isinstance(r[k], float) and np.isnan(r[k]))]
            out[m][k] = dict(mean=float(np.mean(vals)), ci=[float(x) for x in np.percentile(vals, [2.5, 97.5])])
        print(m, out[m], flush=True)
    with open("subgroup_auc.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    run()
