"""Conditional TVAE: TVAE architecture with the subtype label supplied to both
encoder and decoder, sampled at requested subtype proportions. SDV's TVAE has
no conditional sampling API, so we implement the conditional variant directly."""
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from common import load_lihc, cramers_v, rate_gap, SEEDS, seed_all

GRADES = ["G1", "G2", "G3", "G4"]


def encode(df, age_mu, age_sd):
    age = ((df.AGE.to_numpy(float) - age_mu) / age_sd).astype(np.float32)
    sex = (df.SEX == "Male").to_numpy(np.float32)
    grade = np.zeros((len(df), 4), np.float32)
    for i, g in enumerate(df.GRADE):
        grade[i, GRADES.index(g)] = 1
    label = df.BAP1.to_numpy(np.float32)
    return torch.tensor(age), torch.tensor(sex), torch.tensor(grade), torch.tensor(label)


class Encoder(nn.Module):
    def __init__(self, d_in, h=64, z=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.mu = nn.Linear(h, z); self.lv = nn.Linear(h, z)

    def forward(self, x):
        h = self.net(x)
        return self.mu(h), self.lv(h)


class Decoder(nn.Module):
    def __init__(self, z, d_out, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(z, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.out = nn.Linear(h, d_out)

    def forward(self, z):
        return self.out(self.net(z))


def fit(train, seed, epochs=400):
    seed_all(seed)
    torch.manual_seed(seed)
    age_mu, age_sd = float(train.AGE.mean()), float(train.AGE.std() or 1.0)
    a, s, g, b = encode(train, age_mu, age_sd)
    x = torch.cat([a[:, None], s[:, None], g, b[:, None]], 1)
    y = nn.functional.one_hot(b.long(), 2).float()
    xin = torch.cat([x, y], 1)
    enc = Encoder(xin.shape[1]); dec = Decoder(18, 6)
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.Adam(params, lr=1e-3)
    n = len(x); bs = 64
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            mu, lv = enc(xin[idx])
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
            rec = dec(torch.cat([z, y[idx]], 1))
            loss = (nn.functional.mse_loss(rec[:, 0], x[idx, 0])
                    + nn.functional.binary_cross_entropy_with_logits(rec[:, 1], x[idx, 1])
                    + nn.functional.cross_entropy(rec[:, 2:6], g[idx].argmax(1))
                    + 0.1 * (-0.5 * torch.sum(1 + lv - mu ** 2 - lv.exp()) / len(idx)))
            opt.zero_grad(); loss.backward(); opt.step()
    return dict(enc=enc, dec=dec, mu=age_mu, sd=age_sd)


def sample(model, n, p1, seed):
    torch.manual_seed(seed)
    n1 = max(1, int(round(n * p1)))
    y = torch.cat([torch.zeros(n - n1), torch.ones(n1)]).long()
    y = nn.functional.one_hot(y, 2).float()
    with torch.no_grad():
        z = torch.randn(n, 16)
        rec = model["dec"](torch.cat([z, y], 1))
    age = (rec[:, 0] * model["sd"] + model["mu"]).numpy()
    sex = np.where(torch.sigmoid(rec[:, 1]).numpy() > np.random.default_rng(seed).random(n),
                   "Male", "Female")
    grade = np.array(GRADES)[rec[:, 2:6].argmax(1).numpy()]
    out = pd.DataFrame(dict(AGE=age, SEX=sex, GRADE=grade, BAP1=y[:, 1].numpy().astype(int)))
    return out


def featurize(df):
    X = pd.get_dummies(df[["SEX", "GRADE"]], columns=["SEX", "GRADE"]).astype(float)
    X["AGE"] = df["AGE"].astype(float)
    return X


def run(epochs=400, out_name="conditional_tvae.json"):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    real = load_lihc(); rows = []
    for sd in SEEDS:
        skf = StratifiedKFold(5, shuffle=True, random_state=sd)
        for tr, te in skf.split(real, real.BAP1):
            train = real.iloc[tr].reset_index(drop=True)
            test = real.iloc[te].reset_index(drop=True)
            m = fit(train, sd, epochs=epochs)
            syn = sample(m, len(train), float(train.BAP1.mean()), sd + 7)
            rare = syn[syn.BAP1 == 1]
            Xs = featurize(syn); Xt = featurize(test).reindex(columns=Xs.columns, fill_value=0)
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=2000, class_weight="balanced", random_state=sd))
            clf.fit(Xs, syn.BAP1)
            auc = roc_auc_score(test.BAP1, clf.predict_proba(Xt)[:, 1])
            rows.append(dict(prevalence=float(syn.BAP1.mean()),
                             female=float(rare.SEX.eq("Female").mean()),
                             cramers_v=cramers_v(syn.BAP1, syn.SEX),
                             gap=rate_gap(syn, "BAP1", "SEX", "Female"),
                             auc=float(auc)))
        print("seed", sd, "done", flush=True)
    out = {k: dict(mean=float(np.nanmean([r[k] for r in rows])),
                   sd=float(np.nanstd([r[k] for r in rows]))) for k in rows[0]}
    aucs = [r["auc"] for r in rows]
    out["auc"]["ci"] = [float(x) for x in np.percentile(aucs, [2.5, 97.5])]
    print(out, flush=True)
    with open(out_name, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    import sys
    ep = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    name = sys.argv[2] if len(sys.argv) > 2 else "conditional_tvae.json"
    run(ep, name)
