"""Shared loaders and generators for the FairSparse experiments."""
import os, random, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer, GaussianCopulaSynthesizer
from sdv.metadata import SingleTableMetadata
from sdv.sampling import Condition

_here = os.path.dirname(os.path.abspath(__file__))
_cands = [os.path.abspath(os.path.join(_here, "..")), os.path.abspath(os.path.join(_here, "..", ".."))]
ROOT = os.environ.get("FAIRSPARSE_ROOT") or next((c for c in _cands if os.path.isdir(os.path.join(c, "data"))), _cands[-1])
SEEDS = [42, 123, 7, 2024, 99]


def load_lihc():
    """Single-source TCGA-LIHC. Rare subtype = BAP1-mutant (5.4%)."""
    df = pd.read_csv(os.path.join(ROOT, "data", "lihc", "cohort.tsv"), sep="\t")
    df = df[["AGE", "SEX", "GRADE", "mut_BAP1"]].dropna().copy()
    df["AGE"] = df["AGE"].astype(float)
    df["SEX"] = df["SEX"].astype(str)
    df["GRADE"] = df["GRADE"].astype(str)
    df["BAP1"] = df["mut_BAP1"].astype(int)
    return df[["AGE", "SEX", "GRADE", "BAP1"]].reset_index(drop=True)


def load_cca():
    """TCGA-CHOL (single source). Rare subtype = IDH-mutant (19%)."""
    df = pd.read_csv(os.path.join(ROOT, "data", "cohort.tsv"), sep="\t")
    df = df[["AGE", "SEX", "GRADE", "IDH_mutant"]].dropna().copy()
    df["AGE"] = df["AGE"].astype(float)
    df["SEX"] = df["SEX"].astype(str)
    df["GRADE"] = df["GRADE"].astype(str)
    df["IDH"] = df["IDH_mutant"].astype(int)
    return df[["AGE", "SEX", "GRADE", "IDH"]].reset_index(drop=True)


def load_flc():
    """FLC spectrum cohort. Subtype is fully confounded with source cohort."""
    df = pd.read_csv(os.path.join(ROOT, "data", "fibrolamellar", "cohort.tsv"), sep="\t")
    df["AGE"] = pd.to_numeric(df["AGE"])
    df["fusion"] = (df["fusion_status"] == "positive").astype(int)
    return df[["AGE", "SEX", "fusion", "cohort"]].dropna().reset_index(drop=True)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def _meta(df):
    md = SingleTableMetadata()
    md.detect_from_dataframe(df)
    return md


def fit_generator(df, kind, seed, epochs=200):
    seed_all(seed)
    md = _meta(df)
    if kind == "ctgan":
        m = CTGANSynthesizer(metadata=md, epochs=epochs, verbose=False)
    elif kind == "tvae":
        m = TVAESynthesizer(metadata=md, epochs=epochs, verbose=False)
    elif kind == "gc":
        m = GaussianCopulaSynthesizer(metadata=md)
    else:
        raise ValueError(kind)
    m.fit(df)
    return m


def sample_naive(df, label, n, seed, kind="ctgan"):
    return fit_generator(df, kind, seed).sample(n).reset_index(drop=True)


def sample_conditional(df, label, n, seed, kind="ctgan"):
    m = fit_generator(df, kind, seed)
    p = float(df[label].mean())
    n1 = max(1, int(round(n * p)))
    c1 = Condition(num_rows=n1, column_values={label: 1})
    c0 = Condition(num_rows=n - n1, column_values={label: 0})
    syn = m.sample_from_conditions(conditions=[c0, c1])
    return syn.reset_index(drop=True)


def sample_stratified(df, label, n, seed, kind="ctgan"):
    parts = []
    p = float(df[label].mean())
    n1 = max(1, int(round(n * p)))
    for value, n_part in [(0, n - n1), (1, n1)]:
        sub = df[df[label] == value].drop(columns=[])
        m = fit_generator(sub, kind, seed + 1000 * value)
        s = m.sample(n_part)
        s[label] = value
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def cramers_v(x, y):
    tab = pd.crosstab(x, y)
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return 0.0
    chi2 = 0.0
    n = tab.values.sum()
    exp = np.outer(tab.sum(1), tab.sum(0)) / n
    chi2 = ((tab.values - exp) ** 2 / exp).sum()
    return float(np.sqrt(chi2 / (n * (min(tab.shape) - 1))))


def rate_gap(df, label, attr, value):
    """Absolute difference in P(attr=value | label=1) vs P(attr=value | label=0)."""
    a = df.loc[df[label] == 1, attr]
    b = df.loc[df[label] == 0, attr]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float((a == value).mean() - (b == value).mean())


def dcr(synth, real):
    """Distance to closest synthetic record, all features standardized."""
    cols = [c for c in real.columns]
    re, sy = [], []
    for c in cols:
        if pd.api.types.is_numeric_dtype(real[c]):
            mu, sd = real[c].mean(), real[c].std() or 1.0
            re.append(((real[c] - mu) / sd).to_numpy())
            sy.append(((synth[c] - mu) / sd).to_numpy())
        else:
            cats = pd.Index(sorted(set(real[c]) | set(synth[c])))
            re.append(pd.Categorical(real[c], categories=cats).codes / max(1, len(cats) - 1))
            sy.append(pd.Categorical(synth[c], categories=cats).codes / max(1, len(cats) - 1))
    R = np.column_stack(re); S = np.column_stack(sy)
    d = np.sqrt(((R[:, None, :] - S[None, :, :]) ** 2).sum(-1))
    return d.min(1)
