"""Downstream utility of the DP-SGD pipeline under a held-out patient split.
Generators see only the training patients; the classifier trained on synthetic
data is evaluated on held-out real patients."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score
from common import load_lihc
from dp_vae import encode, train_dp, sample, laplace_count

DELTA = 1e-5
SIGMAS = [1.0, 3.0, 6.0, 10.0]
SEEDS = [42, 123, 7]


def featurize(df):
    X = pd.get_dummies(df[["SEX", "GRADE"]], columns=["SEX", "GRADE"]).astype(float)
    X["AGE"] = df["AGE"].astype(float)
    return X


def run(splits=5):
    real = load_lihc()
    out = {}
    for sigma in SIGMAS:
        rows = []
        for s in SEEDS:
            sss = StratifiedShuffleSplit(n_splits=splits, test_size=0.2, random_state=s)
            for k, (tr, te) in enumerate(sss.split(real, real.BAP1)):
                train = real.iloc[tr].reset_index(drop=True)
                test = real.iloc[te].reset_index(drop=True)
                n = len(train); n1 = int(train.BAP1.sum())
                eps_count = 1.0
                n1_hat = min(laplace_count(n1, eps_count, s + k), n)
                n1_syn = max(1, int(round(300 * n1_hat / n)))
                eps_gen, parts = 0.0, []
                for value, count in [(0, 300 - n1_syn), (1, n1_syn)]:
                    sub = train[train.BAP1 == value]
                    X, meta = encode(sub, "BAP1")
                    model, eps = train_dp(X, sigma, s + k + value, epochs=150)
                    eps_gen += eps
                    parts.append(sample(model, meta, count, value, s + k))
                syn = pd.concat(parts, ignore_index=True)
                Xs = featurize(syn); Xt = featurize(test).reindex(columns=Xs.columns, fill_value=0)
                auc = np.nan
                if syn.BAP1.nunique() > 1:
                    clf = make_pipeline(StandardScaler(),
                                        LogisticRegression(max_iter=2000, class_weight="balanced"))
                    clf.fit(Xs, syn.BAP1)
                    auc = roc_auc_score(test.BAP1, clf.predict_proba(Xt)[:, 1])
                rows.append(dict(auc=auc, eps_total=eps_count + eps_gen))
                print(f"sigma={sigma} seed={s} split={k} eps={eps_count+eps_gen:.1f} auc={auc}", flush=True)
        vals = [r["auc"] for r in rows if not np.isnan(r["auc"])]
        out[f"sigma{sigma}"] = dict(auc_mean=float(np.mean(vals)) if vals else None,
                                    auc_ci=[float(x) for x in np.percentile(vals, [2.5, 97.5])] if vals else None,
                                    frac_defined=float(len(vals) / len(rows)),
                                    eps_mean=float(np.mean([r["eps_total"] for r in rows])))
        print(sigma, out[f"sigma{sigma}"], flush=True)
    with open("dp_utility.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    run()
