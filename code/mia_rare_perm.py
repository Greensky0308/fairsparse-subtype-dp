"""Is the elevated rare-subtype MIA real? Per-split scores, pooled rank AUC,
and a within-split permutation test for FairSparse."""
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from common import load_lihc, sample_stratified, dcr, SEEDS

N_SPLITS = 5
N_PERM = 2000


def run():
    real = load_lihc(); label = "BAP1"
    rows = []
    for s in SEEDS:
        skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=s)
        for tr, te in skf.split(real, real[label]):
            train = real.iloc[tr].reset_index(drop=True)
            syn = sample_stratified(train, label, len(train), s)
            d = dcr(syn, real)
            rare_idx = np.where(real[label].to_numpy() == 1)[0]
            member = np.isin(rare_idx, tr)
            scores = -d[rare_idx]
            y = member.astype(int)
            if len(np.unique(y)) < 2:
                continue
            rows.append(dict(seed=s, scores=scores.tolist(), y=y.tolist(),
                             auc=float(roc_auc_score(y, scores))))

    # pooled rank AUC
    pooled_s, pooled_y = [], []
    for r in rows:
        sc = np.array(r["scores"]); yy = np.array(r["y"])
        ranks = stats.rankdata(sc) / len(sc)
        pooled_s.extend(ranks.tolist()); pooled_y.extend(yy.tolist())
    pooled_auc = roc_auc_score(pooled_y, pooled_s)

    # permutation: shuffle labels within each split, rebuild pooled ranks
    rng = np.random.default_rng(2024)
    null = []
    for _ in range(N_PERM):
        ps, py = [], []
        for r in rows:
            sc = np.array(r["scores"]); yy = np.array(r["y"]).copy()
            rng.shuffle(yy)
            ranks = stats.rankdata(sc) / len(sc)
            ps.extend(ranks.tolist()); py.extend(yy.tolist())
        null.append(roc_auc_score(py, ps))
    p_perm = float((np.sum(np.array(null) >= pooled_auc) + 1) / (N_PERM + 1))

    per_split = [r["auc"] for r in rows]
    out = dict(n_splits=len(rows), per_split_auc=float(np.mean(per_split)),
               per_split_ci=[float(x) for x in np.percentile(per_split, [2.5, 97.5])],
               pooled_auc=float(pooled_auc), permutation_p=p_perm,
               null_mean=float(np.mean(null)), null_sd=float(np.std(null)),
               mean_member=float(np.mean([np.mean(np.array(r["scores"])[np.array(r["y"]) == 1]) for r in rows])),
               mean_nonmember=float(np.mean([np.mean(np.array(r["scores"])[np.array(r["y"]) == 0]) for r in rows])))
    print(out)
    with open("mia_rare_perm.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    run()
