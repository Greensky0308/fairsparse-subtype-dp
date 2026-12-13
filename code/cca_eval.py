"""CCA cohort as a distinct conditional implementation (not a replication).
IDH-mutant n=7, so only the conditional form is feasible."""
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from common import load_cca, sample_naive, sample_conditional, cramers_v, SEEDS
from dp_marginal import synthesize

N_SPLITS = 5


def featurize(df):
    X = pd.get_dummies(df[["SEX", "GRADE"]], columns=["SEX", "GRADE"]).astype(float)
    X["AGE"] = df["AGE"].astype(float)
    return X


def make_clf(seed):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed))


def fold_metrics(train, test, method, seed):
    n = len(train)
    if method == "CTGAN":
        syn = sample_naive(train, "IDH", n, seed)
    else:
        syn = sample_conditional(train, "IDH", n, seed)
    cols = featurize(test).columns
    Xs = featurize(syn).reindex(columns=cols, fill_value=0)
    auc = np.nan
    if syn.IDH.nunique() > 1:
        clf = make_clf(seed); clf.fit(Xs, syn.IDH)
        auc = roc_auc_score(test.IDH, clf.predict_proba(featurize(test))[:, 1])
    rare_s = syn.loc[syn.IDH == 1, "AGE"]; rare_r = test.loc[test.IDH == 1, "AGE"]
    return dict(
        auc=float(auc) if not np.isnan(auc) else None,
        prevalence=float(syn.IDH.mean()),
        cramers_v=cramers_v(syn.IDH, syn.SEX),
        age_gap=float(rare_s.mean() - syn.loc[syn.IDH == 0, "AGE"].mean()) if len(rare_s) else None,
        rare_age_ks=float(stats.ks_2samp(rare_r, rare_s).statistic) if len(rare_s) >= 2 else None,
    )


def run():
    real = load_cca()
    out = {"real": dict(n=len(real), n_rare=int(real.IDH.sum()),
                        prevalence=float(real.IDH.mean()),
                        age_rare=float(real.loc[real.IDH == 1, "AGE"].mean()),
                        age_other=float(real.loc[real.IDH == 0, "AGE"].mean()),
                        age_p=float(stats.mannwhitneyu(real.loc[real.IDH == 1, "AGE"],
                                                       real.loc[real.IDH == 0, "AGE"]).pvalue))}
    # real patient-level CV comparator
    skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=42)
    aucs = []
    for tr, te in skf.split(real, real.IDH):
        Xtr = featurize(real.iloc[tr]); Xte = featurize(real.iloc[te]).reindex(columns=Xtr.columns, fill_value=0)
        clf = make_clf(42); clf.fit(Xtr, real.iloc[tr].IDH)
        aucs.append(roc_auc_score(real.iloc[te].IDH, clf.predict_proba(Xte)[:, 1]))
    out["real"]["cv_auc"] = float(np.mean(aucs)); out["real"]["cv_auc_sd"] = float(np.std(aucs))

    for method in ["CTGAN", "CondCTGAN"]:
        rows = []
        for s in SEEDS:
            skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=s)
            for tr, te in skf.split(real, real.IDH):
                rows.append(fold_metrics(real.iloc[tr].reset_index(drop=True),
                                         real.iloc[te].reset_index(drop=True), method, s))
        agg = {}
        for k in rows[0]:
            vals = [r[k] for r in rows if r[k] is not None]
            agg[k] = float(np.mean(vals)) if vals else None
        out[method] = agg
        print(method, agg, flush=True)

    # formal DP marginal (stratified by IDH) at a workable budget
    dp = []
    for s in range(10):
        syn, eps = synthesize(real, "IDH", 2.0, s, stratified=True)
        dp.append(dict(prevalence=float(syn.IDH.mean()),
                       age_gap=float(syn.loc[syn.IDH == 1, "AGE"].mean() - syn.loc[syn.IDH == 0, "AGE"].mean())
                       if (syn.IDH == 1).sum() else None))
    out["DPmarginal_eps2"] = {k: float(np.nanmean([d[k] for d in dp])) for k in dp[0]}
    out["DPmarginal_eps2"]["sd_prevalence"] = float(np.std([d["prevalence"] for d in dp]))
    print("DPmarginal", out["DPmarginal_eps2"], flush=True)
    with open("cca_eval.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    run()
