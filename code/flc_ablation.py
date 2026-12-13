"""Stratification ablation on the FLC-spectrum cohort.

Subtype (fusion status) is perfectly confounded with source cohort, so
stratifying by subtype and stratifying by source operate on identical
partitions. This script quantifies the confound and shows that the two
stratifications are equivalent; the result is a source effect, not a subtype
effect.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from common import load_flc, fit_generator, cramers_v, SEEDS


def stratify_by(df, group_col, n, seed):
    parts = []
    groups = df[group_col].value_counts(normalize=True)
    alloc = {g: max(1, int(round(n * p))) for g, p in groups.items()}
    alloc[groups.index[0]] += n - sum(alloc.values())
    for i, (g, n_g) in enumerate(alloc.items()):
        sub = df[df[group_col] == g]
        m = fit_generator(sub[["AGE", "SEX", "fusion"]], "ctgan", seed + 500 * i)
        s = m.sample(n_g)
        s["group"] = g
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def metrics(syn):
    neg = syn[syn.fusion == 0]; pos = syn[syn.fusion == 1]
    return dict(
        neg_rate=float(1 - syn.fusion.mean()),
        neg_age=float(neg.AGE.median()) if len(neg) else None,
        pos_age=float(pos.AGE.median()) if len(pos) else None,
        corr=float(syn.fusion.corr(syn.AGE)) if syn.fusion.nunique() > 1 else None,
    )


def main():
    real = load_flc()
    out = {"real": dict(n=len(real),
                        neg_rate=float(1 - real.fusion.mean()),
                        neg_age=float(real.loc[real.fusion == 0, "AGE"].median()),
                        pos_age=float(real.loc[real.fusion == 1, "AGE"].median()),
                        corr=float(real.fusion.corr(real.AGE)),
                        crosstab=pd.crosstab(real.fusion, real.cohort).to_dict(),
                        cramers_v_confound=cramers_v(real.fusion, real.cohort))}
    # provenance check: subtype <-> source mapping
    out["source_by_subtype"] = {str(k): int(v) for k, v in real.groupby("fusion").cohort.value_counts().items()}
    for name, col in [("by_subtype", "fusion"), ("by_source", "cohort")]:
        runs = []
        for s in SEEDS[:3]:
            syn = stratify_by(real, col, 500, s)
            runs.append(metrics(syn))
        out[name] = {k: float(np.nanmean([r[k] for r in runs])) for k in runs[0]}
        print(name, out[name], flush=True)
    with open("flc_ablation.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
