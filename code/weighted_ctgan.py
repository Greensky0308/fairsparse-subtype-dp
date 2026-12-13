"""Class-weighted CTGAN: the discriminator's real-sample loss is weighted by
the rare-subtype indicator. Implemented by reusing the installed CTGAN training
loop with a weighted WGAN-GP discriminator objective."""
import ast, inspect, json, os, textwrap
import numpy as np
import pandas as pd
import torch
from ctgan import CTGAN
import ctgan.synthesizers.ctgan as ctgan_mod
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import sys
sys.path.insert(0, os.path.dirname(__file__))
from common import load_lihc, cramers_v, rate_gap, SEEDS


def _weighted_fit_source():
    path = inspect.getsourcefile(CTGAN)
    tree = ast.parse(open(path).read())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == 'CTGAN':
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name == 'fit':
                    src = ast.unparse(fn)
                    break
    # record the transformed rare-column index
    src = src.replace(
        "self._data_sampler = DataSampler(\n            train_data, self._transformer.output_info_list, self._log_frequency\n        )",
        "self._data_sampler = DataSampler(\n            train_data, self._transformer.output_info_list, self._log_frequency\n        )\n        self._rare_idx = None\n        _off = 0\n        for _info in self._transformer.output_info_list:\n            if _info.column_name == 'BAP1':\n                self._rare_idx = _off\n            _off += _info.output_dimensions")
    assert "_rare_idx" in src, "ctgan source changed; pin ctgan"
    # weighted discriminator loss
    src = src.replace(
        "loss_d = -(torch.mean(y_real) - torch.mean(y_fake))",
        "if getattr(self, '_rare_idx', None) is not None:\n                    _w = 1.0 + (self.class_weight - 1.0) * real_cat[:, self._rare_idx]\n                    _w = _w / _w.mean()\n                else:\n                    _w = torch.ones(real_cat.size(0), device=real_cat.device)\n                loss_d = -(torch.mean(y_real * _w) - torch.mean(y_fake))")
    assert "torch.mean(y_real * _w)" in src, "ctgan source changed; pin ctgan"
    return src


class WeightedCTGAN(CTGAN):
    def __init__(self, *args, class_weight=5.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weight = class_weight

    def fit(self, train_data, discrete_columns=(), epochs=None):
        return super().fit(train_data, discrete_columns=discrete_columns, epochs=epochs)


_ns = dict(ctgan_mod.__dict__)
exec(_weighted_fit_source(), _ns)
WeightedCTGAN.fit = _ns['fit']


def featurize(df):
    X = pd.get_dummies(df[["SEX", "GRADE"]], columns=["SEX", "GRADE"]).astype(float)
    X["AGE"] = df["AGE"].astype(float)
    return X


def run():
    real = load_lihc(); label = "BAP1"
    rows = []
    for s in SEEDS:
        skf = StratifiedKFold(5, shuffle=True, random_state=s)
        for tr, te in skf.split(real, real[label]):
            train = real.iloc[tr].reset_index(drop=True)
            test = real.iloc[te].reset_index(drop=True)
            m = WeightedCTGAN(epochs=200, verbose=False, class_weight=5.0)
            m.fit(train, discrete_columns=["SEX", "GRADE", label])
            syn = m.sample(len(train))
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
    with open("weighted_ctgan.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    run()
