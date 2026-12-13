"""Patient-level DP pipeline: noisy subtype counts (Laplace) + DP-SGD VAE per
subtype (Opacus), with explicit budget composition. Every record is one patient,
so the unit of privacy is the patient by construction."""
import json, math, sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from common import load_lihc, cramers_v, rate_gap

DELTA = 1e-5


def encode(df, label, meta=None):
    if meta is None:
        meta = dict(age_mean=float(df.AGE.mean()), age_std=float(df.AGE.std()),
                    grades=sorted(df.GRADE.astype(str).unique()),
                    sexes=["Female", "Male"])
    age = (df.AGE.to_numpy(float) - meta["age_mean"]) / meta["age_std"]
    sex = np.stack([(df.SEX.astype(str) == s).astype(float) for s in meta["sexes"]], 1)
    grades = df.GRADE.astype(str).to_numpy()
    g = np.stack([(grades == x).astype(float) for x in meta["grades"]], 1)
    y = df[label].to_numpy(int)[:, None].astype(float)
    return np.column_stack([age, sex, g, y]).astype(np.float32), meta


class VAE(nn.Module):
    def __init__(self, d_in, d_hid=32, d_z=8):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(),
                                 nn.Linear(d_hid, d_hid), nn.ReLU())
        self.mu = nn.Linear(d_hid, d_z); self.lv = nn.Linear(d_hid, d_z)
        self.dec = nn.Sequential(nn.Linear(d_z, d_hid), nn.ReLU(),
                                 nn.Linear(d_hid, d_hid), nn.ReLU(), nn.Linear(d_hid, d_in))
        self.d_in, self.d_z = d_in, d_z

    def forward(self, x):
        h = self.enc(x); mu, lv = self.mu(h), self.lv(h)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
        return self.dec(z), mu, lv


def train_dp(X, sigma, seed, epochs=200):
    torch.manual_seed(seed); np.random.seed(seed)
    n, d = X.shape
    model = VAE(d)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xt = torch.tensor(X)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(Xt),
                                         batch_size=min(n, 64), shuffle=True)
    from opacus import PrivacyEngine
    pe = PrivacyEngine()
    model, opt, loader = pe.make_private(module=model, optimizer=opt, data_loader=loader,
                                         noise_multiplier=sigma, max_grad_norm=1.0)
    model.train()
    for _ in range(epochs):
        for (xb,) in loader:
            opt.zero_grad(); xr, mu, lv = model(xb)
            age_loss = nn.functional.mse_loss(xr[:, 0], xb[:, 0])
            cat_loss = nn.functional.binary_cross_entropy_with_logits(xr[:, 1:], xb[:, 1:])
            kl = -0.5 * torch.sum(1 + lv - mu.pow(2) - lv.exp()) / xb.size(0)
            (age_loss + cat_loss + 0.1 * kl).backward(); opt.step()
    eps = float(pe.get_epsilon(delta=DELTA))
    return model, eps


def sample(model, meta, n, label_value, seed):
    base = getattr(model, "_module", model)
    torch.manual_seed(seed)
    with torch.no_grad():
        z = torch.randn(n, base.d_z)
        xr = base.dec(z).numpy()
    age = xr[:, 0] * meta["age_std"] + meta["age_mean"]
    sex_i = xr[:, 1:3].argmax(1)
    g0 = 3; g_idx = xr[:, g0:g0 + len(meta["grades"])].argmax(1)
    return pd.DataFrame({
        "AGE": age,
        "SEX": np.array(meta["sexes"])[sex_i],
        "GRADE": np.array(meta["grades"])[g_idx],
        "BAP1": label_value,
    })


def laplace_count(n1, epsilon, seed):
    rng = np.random.default_rng(seed)
    noisy = n1 + rng.laplace(0, 1.0 / epsilon)
    return int(min(max(round(noisy), 0), 10 ** 9))


def run(eps_count=1.0, sigmas=(0.5, 1.0, 3.0, 6.0, 10.0), seeds=(42, 123, 7)):
    real = load_lihc()
    label = "BAP1"
    n = len(real)
    n1 = int(real[label].sum())
    out = {"real": dict(n=n, n1=n1, prevalence=n1 / n,
                        female_in_rare=float(real.loc[real[label] == 1, "SEX"].eq("Female").mean()),
                        cramers_v=cramers_v(real[label], real.SEX),
                        rate_gap=rate_gap(real, label, "SEX", "Female"))}
    for sigma in sigmas:
        rows = []
        for s in seeds:
            # 1) private release of the rare-subtype count
            n1_hat = laplace_count(n1, eps_count, s)
            n1_hat = min(n1_hat, n)
            prev_hat = n1_hat / n
            n1_syn = max(1, int(round(500 * prev_hat)))
            # 2) per-subtype DP-SGD generators
            eps_gen, parts = 0.0, []
            for value, count in [(0, 500 - n1_syn), (1, n1_syn)]:
                sub = real[real[label] == value]
                X, meta = encode(sub, label)
                model, eps = train_dp(X, sigma, s + value)
                eps_gen += eps
                parts.append(sample(model, meta, count, value, s))
            syn = pd.concat(parts, ignore_index=True)
            from scipy.stats import ks_2samp
            rows.append(dict(
                eps_counts=eps_count, eps_generators=eps_gen,
                eps_total=eps_count + eps_gen,
                prevalence=float(syn[label].mean()),
                female_in_rare=float(syn.loc[syn[label] == 1, "SEX"].eq("Female").mean()),
                cramers_v=cramers_v(syn[label], syn.SEX),
                rate_gap=rate_gap(syn, label, "SEX", "Female"),
                age_ks=float(ks_2samp(real.AGE, syn.AGE).statistic),
                sex_tv=float(0.5 * (abs(real.SEX.eq("Female").mean() - syn.SEX.eq("Female").mean())
                                    + abs(real.SEX.eq("Male").mean() - syn.SEX.eq("Male").mean()))),
            ))
            print(f"sigma={sigma} seed={s} eps_total={eps_count+eps_gen:.2f}", rows[-1], flush=True)
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        out[f"sigma{sigma}"] = {"agg": agg, "runs": rows}
    with open("dp_lihc.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()
