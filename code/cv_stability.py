"""Per-split stability of downstream AUC: 5 seeds x 5 patient-level folds,
generators retrained per fold. Reports per-seed mean AUC so split-to-split
stability is explicit."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from common import load_lihc, SEEDS
from eval_cv import eval_fold
import conditional_tvae as CT

def featurize(df):
    X = pd.get_dummies(df[["SEX", "GRADE"]], columns=["SEX", "GRADE"]).astype(float)
    X["AGE"] = df["AGE"].astype(float)
    return X

def cvae_auc(train, test, seed):
    m = CT.fit(train, seed, epochs=800)
    syn = CT.sample(m, len(train), float(train.BAP1.mean()), seed + 7)
    Xs = featurize(syn); Xt = featurize(test).reindex(columns=Xs.columns, fill_value=0)
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed))
    clf.fit(Xs, syn.BAP1)
    return roc_auc_score(test.BAP1, clf.predict_proba(Xt)[:, 1])

def run():
    real = load_lihc(); rows = []
    for s in SEEDS:
        skf = StratifiedKFold(5, shuffle=True, random_state=s)
        for tr, te in skf.split(real, real.BAP1):
            train = real.iloc[tr].reset_index(drop=True)
            test = real.iloc[te].reset_index(drop=True)
            rec = {"seed": s}
            for m in ["CTGAN", "CondCTGAN", "FairSparse"]:
                rec[m] = eval_fold(train, test, "BAP1", m, s)["auc"]
            rec["CondTVAE"] = float(cvae_auc(train, test, s))
            rows.append(rec)
        print("seed", s, "done", flush=True)
    df = pd.DataFrame(rows)
    out = {"rows": rows, "per_seed": {}, "overall": {}}
    for m in ["CTGAN", "CondCTGAN", "FairSparse", "CondTVAE"]:
        g = df.groupby("seed")[m]
        per_seed = {int(k): dict(mean=float(v.mean()), sd=float(v.std())) for k, v in g}
        means = [v["mean"] for v in per_seed.values()]
        out["per_seed"][m] = per_seed
        out["overall"][m] = dict(mean=float(df[m].mean()), sd=float(df[m].std()),
                                 seed_mean_range=[float(min(means)), float(max(means))],
                                 seed_sd_of_means=float(np.std(means)))
        print(m, {k: round(v, 3) if isinstance(v, float) else v for k, v in out["overall"][m].items()}, flush=True)
    with open("cv_stability.json", "w") as f:
        json.dump(out, f, indent=2)

if __name__ == "__main__":
    run()
