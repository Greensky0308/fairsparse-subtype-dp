"""Held-out utility and association of the formal subtype-conditioned DP
marginal synthesizer, evaluated with the same patient-level protocol as the
DP-SGD comparator."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score
from common import load_lihc, cramers_v, rate_gap
from dp_marginal import synthesize


def featurize(df):
    X = pd.get_dummies(df[["SEX", "GRADE"]], columns=["SEX", "GRADE"]).astype(float)
    X["AGE"] = df["AGE"].astype(float)
    return X


def run(epsilons=(2.0, 5.0), splits=10, seeds=(42, 123, 7)):
    real = load_lihc()
    out = {}
    for eps in epsilons:
        rows = []
        for s in seeds:
            sss = StratifiedShuffleSplit(n_splits=splits, test_size=0.2, random_state=s)
            for k, (tr, te) in enumerate(sss.split(real, real.BAP1)):
                train = real.iloc[tr].reset_index(drop=True)
                test = real.iloc[te].reset_index(drop=True)
                syn, _ = synthesize(train, "BAP1", eps, seed=s * 100 + k, stratified=True)
                Xs = featurize(syn); Xt = featurize(test).reindex(columns=Xs.columns, fill_value=0)
                auc = np.nan
                if syn.BAP1.nunique() > 1:
                    clf = make_pipeline(StandardScaler(),
                                        LogisticRegression(max_iter=2000, class_weight="balanced"))
                    clf.fit(Xs, syn.BAP1)
                    auc = roc_auc_score(test.BAP1, clf.predict_proba(Xt)[:, 1])
                rows.append(dict(auc=auc, prevalence=float(syn.BAP1.mean()),
                                 cramers_v=cramers_v(syn.BAP1, syn.SEX),
                                 female=float(syn.loc[syn.BAP1 == 1, "SEX"].eq("Female").mean())
                                 if (syn.BAP1 == 1).any() else np.nan))
        def agg(k):
            v = [r[k] for r in rows if not np.isnan(r[k])]
            return (float(np.mean(v)), [float(x) for x in np.percentile(v, [2.5, 97.5])]) if v else (None, None)
        out[f"eps{eps}"] = {k: agg(k) for k in ["auc", "prevalence", "cramers_v", "female"]}
        out[f"eps{eps}"]["auc_n"] = int(np.sum(~np.isnan([r["auc"] for r in rows])))
        print(eps, out[f"eps{eps}"], flush=True)
    with open("dp_marginal_utility.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    run()
