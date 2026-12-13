"""Additional checks:
- multi-variable fidelity (AGE KS, SEX/GRADE total variation, joint JS)
- utility without AGE (SEX+GRADE only)
- direct empirical per-subtype sampling baseline
- subtype-balanced CTGAN training (class weighting by oversampling)
- per-fold subtype counts
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from common import load_lihc, sample_naive, sample_conditional, sample_stratified, fit_generator, SEEDS

N_SPLITS = 5


def featurize(df, with_age=True):
    X = pd.get_dummies(df[["SEX", "GRADE"]], columns=["SEX", "GRADE"]).astype(float)
    if with_age:
        X["AGE"] = df["AGE"].astype(float)
    return X


def clf(seed):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed))


def tv(p, q, cats):
    return 0.5 * sum(abs((p == c).mean() - (q == c).mean()) for c in cats)


def fidelity(real, syn):
    bins = np.array([15, 30, 45, 60, 75, 101])
    rh = np.histogram(real.AGE, bins=bins)[0] / len(real)
    sh = np.histogram(syn.AGE, bins=bins)[0] / len(syn)
    return dict(
        age_ks=float(stats.ks_2samp(real.AGE, syn.AGE).statistic),
        sex_tv=float(tv(real.SEX, syn.SEX, ["Female", "Male"])),
        grade_tv=float(tv(real.GRADE, syn.GRADE, ["G1", "G2", "G3", "G4"])),
        joint_js=float(jensenshannon(rh + 1e-9, sh + 1e-9)),
    )


def empirical(df, label, n, seed):
    rng = np.random.default_rng(seed)
    parts = []
    p = df[label].mean(); n1 = max(1, int(round(n * p)))
    for value, k in [(0, n - n1), (1, n1)]:
        sub = df[df[label] == value]
        parts.append(sub.sample(k, replace=True, random_state=int(rng.integers(1e9))))
    return pd.concat(parts, ignore_index=True)


def weighted_ctgan(df, label, n, seed):
    """Subtype-balanced training: bootstrap the rare class up to 50% before fitting."""
    rare = df[df[label] == 1]; common = df[df[label] == 0]
    reps = max(1, int(np.ceil(len(common) / max(1, len(rare)))))
    balanced = pd.concat([common] + [rare] * reps, ignore_index=True)
    m = fit_generator(balanced.sample(frac=1, random_state=seed).reset_index(drop=True), "ctgan", seed)
    return m.sample(n).reset_index(drop=True)


def run(seeds=SEEDS[:3], methods=("Empirical", "CTGAN", "CondCTGAN", "FairSparse", "BalancedCTGAN")):
    real = load_lihc()
    out = {"real": dict(n=len(real), n_rare=int(real.BAP1.sum()))}
    for method in methods:
        rows = []
        for s in seeds:
            skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=s)
            for tr, te in skf.split(real, real.BAP1):
                train = real.iloc[tr].reset_index(drop=True)
                test = real.iloc[te].reset_index(drop=True)
                n = len(train)
                if method == "Empirical":
                    syn = empirical(train, "BAP1", n, s)
                elif method == "CTGAN":
                    syn = sample_naive(train, "BAP1", n, s)
                elif method == "CondCTGAN":
                    syn = sample_conditional(train, "BAP1", n, s)
                elif method == "FairSparse":
                    syn = sample_stratified(train, "BAP1", n, s)
                else:
                    syn = weighted_ctgan(train, "BAP1", n, s)
                rec = dict(**fidelity(test, syn),
                           prevalence=float(syn.BAP1.mean()),
                           n_rare_test=int(test.BAP1.sum()), n_rare_train=int(train.BAP1.sum()),
                           female_in_rare=float(syn.loc[syn.BAP1 == 1, "SEX"].eq("Female").mean())
                           if (syn.BAP1 == 1).any() else None)
                cols = featurize(test, True).columns
                for tag, with_age in [("auc_age", True), ("auc_noage", False)]:
                    if syn.BAP1.nunique() < 2:
                        rec[tag] = None; continue
                    Xs = featurize(syn, with_age).reindex(columns=featurize(test, with_age).columns, fill_value=0)
                    c = clf(s); c.fit(Xs, syn.BAP1)
                    rec[tag] = float(roc_auc_score(test.BAP1, c.predict_proba(featurize(test, with_age))[:, 1]))
                rows.append(rec)
        agg = {}
        for k in rows[0]:
            vals = [r[k] for r in rows if r[k] is not None]
            agg[k] = float(np.mean(vals)) if vals else None
        out[method] = agg
        print(method, agg, flush=True)
    with open("extended_lihc.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    run()
