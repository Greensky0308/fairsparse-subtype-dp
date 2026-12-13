"""Ablation: one CTGAN trained on the whole cohort, then post-hoc marginal
recombination (resampling to the true subtype prevalence). This isolates
marginal recombination from subtype-specific training."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from common import load_lihc, fit_generator, cramers_v, rate_gap, SEEDS

N_SPLITS = 5


def featurize(df):
    X = pd.get_dummies(df[["SEX", "GRADE"]], columns=["SEX", "GRADE"]).astype(float)
    X["AGE"] = df["AGE"].astype(float)
    return X


def run():
    real = load_lihc(); label = "BAP1"
    rows = []
    for s in SEEDS:
        skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=s)
        for tr, te in skf.split(real, real[label]):
            train = real.iloc[tr].reset_index(drop=True)
            test = real.iloc[te].reset_index(drop=True)
            n = len(train); n1 = max(1, int(round(n * train[label].mean())))
            m = fit_generator(train, "ctgan", s, epochs=200)
            pool = m.sample(max(2000, 4 * n))
            pool[label] = pool[label].round().clip(0, 1).astype(int)
            r1 = pool[pool[label] == 1]
            r0 = pool[pool[label] == 0]
            if len(r1) < n1 or len(r0) < n - n1:
                syn = pool.sample(n, replace=True, random_state=s).reset_index(drop=True)
            else:
                syn = pd.concat([r1.sample(n1, replace=True, random_state=s),
                                 r0.sample(n - n1, replace=True, random_state=s + 1)],
                                ignore_index=True)
            rare = syn[syn[label] == 1]
            auc = np.nan
            if syn[label].nunique() > 1:
                Xs = featurize(syn); Xt = featurize(test).reindex(columns=Xs.columns, fill_value=0)
                clf = make_pipeline(StandardScaler(),
                                    LogisticRegression(max_iter=2000, class_weight="balanced"))
                clf.fit(Xs, syn[label])
                auc = roc_auc_score(test[label], clf.predict_proba(Xt)[:, 1])
            rows.append(dict(prevalence=float(syn[label].mean()),
                             female=float(rare.SEX.eq("Female").mean()) if len(rare) else np.nan,
                             cramers_v=cramers_v(syn[label], syn.SEX),
                             rate_gap=rate_gap(syn, label, "SEX", "Female"),
                             auc=auc))
        print("seed", s, "done", flush=True)
    out = {}
    for k in rows[0]:
        vals = [r[k] for r in rows if not (isinstance(r[k], float) and np.isnan(r[k]))]
        out[k] = dict(mean=float(np.mean(vals)), ci=[float(x) for x in np.percentile(vals, [2.5, 97.5])])
    print(out)
    with open("posthoc.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    run()
