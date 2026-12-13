"""Nearest-neighbour disclosure: fraction of synthetic records that are close
to any training member."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from common import load_lihc, sample_naive, sample_stratified, dcr, SEEDS
from dp_marginal import synthesize

THRESH = 0.05
EXACT = 1e-6

def run(methods=("CTGAN", "FairSparse", "DPmarginal"), seeds=SEEDS):
    real = load_lihc(); label = "BAP1"; out = {}
    for m in methods:
        rows = []
        for s in seeds:
            skf = StratifiedKFold(5, shuffle=True, random_state=s)
            for tr, te in skf.split(real, real[label]):
                train = real.iloc[tr].reset_index(drop=True)
                n = len(train)
                if m == "CTGAN":
                    syn = sample_naive(train, label, n, s)
                elif m == "DPmarginal":
                    syn, _ = synthesize(train, label, 2.0, s, stratified=True)
                else:
                    syn = sample_stratified(train, label, n, s)
                d = dcr(train, syn)  # for each synthetic row: distance to closest member
                rows.append(dict(near_rate=float((d < THRESH).mean()),
                                 exact_rate=float((d < EXACT).mean()),
                                 median=float(np.median(d))))
        out[m] = {k: dict(mean=float(np.mean([r[k] for r in rows])),
                          ci=[float(x) for x in np.percentile([r[k] for r in rows], [2.5, 97.5])])
                  for k in rows[0]}
        print(m, out[m], flush=True)
    with open("nn_disclosure.json", "w") as f:
        json.dump(out, f, indent=2)

if __name__ == "__main__":
    run()
