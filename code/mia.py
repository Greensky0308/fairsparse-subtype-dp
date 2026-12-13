"""Genuine membership inference: holdout member/non-member splits, DCR attack.

For each patient-level fold, the generator sees only the training fold (members);
the held-out fold patients are non-members. The attack score is the negative
distance to the closest synthetic record. A privacy-leaking generator gives
members smaller DCR -> AUC > 0.5.
"""
import json, sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from common import (load_lihc, load_cca, sample_naive, sample_stratified,
                    sample_conditional, dcr, SEEDS)
from dp_marginal import synthesize

N_SPLITS = 5


def attack_scores(synth, real, train_idx):
    d = dcr(synth, real)
    score = -d  # closer to synthetic -> more likely member
    y = np.zeros(len(real), dtype=int); y[train_idx] = 1
    med_non = float(np.median(d[y == 0]))
    nn_rate = float(np.mean(d[train_idx] < 0.5 * med_non)) if med_non > 0 else np.nan
    return roc_auc_score(y, score), float(np.mean(d[train_idx])), float(np.mean(d[y == 0])), nn_rate


def run(dataset="lihc", methods=("Empirical", "CTGAN", "CondCTGAN", "FairSparse", "DPmarginal"),
        seeds=SEEDS):
    real = load_lihc() if dataset == "lihc" else load_cca()
    label = "BAP1" if dataset == "lihc" else "IDH"
    out = {}
    for name in methods:
        aucs, dm, dn, nns = [], [], [], []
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
                elif name == "Empirical":
                    rng = np.random.default_rng(s)
                    n1 = int(round(n * train[label].mean()))
                    parts = []
                    for value, k in [(0, n - n1), (1, n1)]:
                        sub = train[train[label] == value]
                        parts.append(sub.sample(k, replace=True, random_state=int(rng.integers(1e9))))
                    syn = pd.concat(parts, ignore_index=True)
                else:
                    syn = sample_stratified(train, label, n, s)
                auc, m, nm, nn = attack_scores(syn, real, tr)
                aucs.append(auc); dm.append(m); dn.append(nm); nns.append(nn)
        lo, hi = np.percentile(aucs, [2.5, 97.5]) if len(aucs) > 1 else (np.nan, np.nan)
        out[name] = dict(auc_mean=float(np.mean(aucs)), auc_ci=[float(lo), float(hi)],
                         dcr_member=float(np.mean(dm)), dcr_nonmember=float(np.mean(dn)),
                         nn_disclosure_rate=float(np.mean(nns)), n_attacks=len(aucs))
        print(name, out[name], flush=True)
    return out


if __name__ == "__main__":
    ds = sys.argv[1] if len(sys.argv) > 1 else "lihc"
    res = run(ds)
    with open(f"mia_{ds}.json", "w") as f:
        json.dump(res, f, indent=2)
