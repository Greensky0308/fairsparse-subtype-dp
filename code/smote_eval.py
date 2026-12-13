"""Oversampling baselines under the same patient-level CV: random oversampling
and SMOTE (continuous AGE interpolated, categorical features copied from the
nearest minority neighbour)."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from common import load_lihc, SEEDS


def featurize(df):
    X = pd.get_dummies(df[["SEX", "GRADE"]], columns=["SEX", "GRADE"]).astype(float)
    X["AGE"] = df["AGE"].astype(float)
    return X


def smote(df, label, k=5, seed=42):
    rng = np.random.default_rng(seed)
    rare = df[df[label] == 1].reset_index(drop=True)
    common = df[df[label] == 0].reset_index(drop=True)
    if len(rare) < 2:
        return pd.concat([common, rare], ignore_index=True)
    Xr = featurize(rare)
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(rare))).fit(Xr)
    n_new = len(common) - len(rare)
    new = []
    for _ in range(n_new):
        i = rng.integers(len(rare))
        neigh = nn.kneighbors(Xr.iloc[[i]], return_distance=False)[0]
        j = rng.choice([x for x in neigh if x != i]) if len(neigh) > 1 else i
        alpha = rng.random()
        age = rare.AGE.iloc[i] + alpha * (rare.AGE.iloc[j] - rare.AGE.iloc[i])
        donor = rare.iloc[rng.choice([i, j])]
        row = {"AGE": age, "SEX": donor.SEX, "GRADE": donor.GRADE, label: 1}
        new.append(row)
    return pd.concat([common, rare, pd.DataFrame(new)], ignore_index=True)


def random_oversample(df, label, seed=42):
    rare = df[df[label] == 1]; common = df[df[label] == 0]
    reps = int(np.ceil(len(common) / max(1, len(rare))))
    return pd.concat([common] + [rare] * reps, ignore_index=True)


def main():
    real = load_lihc()
    out = {}
    for name, fn in [("RandomOversample", random_oversample), ("SMOTE", smote)]:
        aucs = []
        for s in SEEDS:
            skf = StratifiedKFold(5, shuffle=True, random_state=s)
            for tr, te in skf.split(real, real.BAP1):
                train = real.iloc[tr].reset_index(drop=True)
                test = real.iloc[te].reset_index(drop=True)
                syn = fn(train, "BAP1", seed=s)
                clf = make_pipeline(StandardScaler(),
                                    LogisticRegression(max_iter=2000, class_weight="balanced"))
                Xs = featurize(syn); Xt = featurize(test).reindex(columns=Xs.columns, fill_value=0)
                clf.fit(Xs, syn.BAP1)
                aucs.append(roc_auc_score(test.BAP1, clf.predict_proba(Xt)[:, 1]))
        out[name] = dict(auc_mean=float(np.mean(aucs)),
                         auc_ci=[float(x) for x in np.percentile(aucs, [2.5, 97.5])],
                         n=len(aucs))
        print(name, out[name], flush=True)
    with open("smote_lihc.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
