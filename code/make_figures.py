"""Major-revision figures. House style: Arial 6.2-7 pt, Okabe-Ito, PDF + LZW TIF."""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(__file__)
OUT = os.path.join(HERE, "..", "figures")
os.makedirs(OUT, exist_ok=True)
_cands = [os.path.abspath(os.path.join(HERE, "..")), os.path.abspath(os.path.join(HERE, "..", ".."))]
ROOT = next((c for c in _cands if os.path.isdir(os.path.join(c, "data"))), _cands[-1])

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica"],
                     "font.size": 7, "axes.linewidth": 0.6, "axes.labelsize": 6.2,
                     "xtick.labelsize": 6.2, "ytick.labelsize": 6.2, "legend.fontsize": 6.2,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})
CB = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#999999"]
GREY = "#666666"


def J(name):
    return json.load(open(os.path.join(HERE, name)))


def despine(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)


def plab(ax, L):
    ax.text(-0.18, 1.04, L, transform=ax.transAxes, fontsize=8, va="bottom", ha="left")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), dpi=600)
    fig.savefig(os.path.join(OUT, name + ".tif"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(os.path.join(OUT, name + "_preview.png"), dpi=200)
    plt.close(fig); print("saved", name)


cv = J("cv_lihc.json")
ext = J("extended_lihc.json")
dpm = J("dp_marginal_lihc.json")
dpu = J("dp_marginal_utility.json")
dpg = J("dp_lihc.json")
dpsu = J("dp_utility.json")
ns = J("nstar_lihc.json")
mia = J("mia_lihc.json")
mia_ext = J("mia_extended_lihc.json")
cca = J("cca_eval.json")
flc = json.load(open(os.path.join(ROOT, "data", "fibrolamellar", "fibrolamellar_results.json")))
seed = J("seed_stability.json")

# ---------------------------------------------------------------- panel set 2
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6))
A, B, C, D = axs.ravel()
plt.subplots_adjust(left=0.09, right=0.985, top=0.93, bottom=0.10, wspace=0.38, hspace=0.55)
# a FLC prevalence
names = ["Real", "TVAE", "GaussCopula", "CTGAN", "FairSparse"]
vals = [flc["prevalence"][n] for n in names]
A.bar(range(len(names)), vals, color=[GREY, CB[1], CB[4], CB[0], CB[2]], width=0.66)
A.axhline(36, color="black", lw=0.7, ls="--")
for i, v in enumerate(vals): A.text(i, v + 1.2, f"{v:.1f}", ha="center", fontsize=5.8)
A.set_ylim(0, 48); A.set_ylabel("Fusion-negative (%)")
A.set_xticks(range(len(names))); A.set_xticklabels(["Real", "TVAE", "Copula", "CTGAN", "FairSparse"], rotation=30, ha="right")
A.set_title("FLC spectrum (n = 50)", fontsize=6.8, pad=3); despine(A); plab(A, "a")
# b age by source
f = pd.read_csv(os.path.join(ROOT, "data", "fibrolamellar", "cohort.tsv"), sep="\t")
for i, (coh, col, lab) in enumerate([("Francisco2022", CB[0], "Fusion+\n(Francisco)"), ("Hirsch2020", CB[1], "Fusion−\n(Hirsch)")]):
    ages = f.loc[f.cohort == coh, "AGE"].astype(float)
    x = np.random.default_rng(1).normal(i, 0.055, len(ages))
    B.scatter(x, ages, s=9, color=col, alpha=0.85, linewidths=0)
    B.plot([i - 0.18, i + 0.18], [ages.median()] * 2, color="black", lw=0.9)
B.set_xticks([0, 1]); B.set_xticklabels(["Fusion+\n(Francisco)", "Fusion−\n(Hirsch)"])
B.set_ylabel("Age (years)"); B.set_ylim(5, 80)
B.text(0.03, 0.80, "subtype–source\nCramér's V = 1.00", transform=B.transAxes, fontsize=5.8, color=CB[1],
       bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
B.set_title("Age is inseparable from source", fontsize=6.8, pad=3); despine(B); plab(B, "b")
# c LIHC prevalence
order = ["CTGAN", "CondCTGAN", "FairSparse", "TVAE", "CondTVAE"]
pv = [cv["CTGAN"]["prevalence"], cv["CondCTGAN"]["prevalence"], cv["FairSparse"]["prevalence"],
      cv["TVAE"]["prevalence"], cv["CondTVAE"]["prevalence"]]
C.bar(range(5), [v * 100 for v in pv], color=[CB[0], CB[5], CB[2], CB[1], CB[3]], width=0.66)
C.axhline(cv["real"]["prevalence"] * 100, color="black", lw=0.7, ls="--")
for i, v in enumerate(pv):
    C.text(i, v * 100 + 0.35, f"{v*100:.1f}", ha="center", fontsize=5.8)
C.set_ylim(0, 16); C.set_ylabel("BAP1-mutant (%)")
C.set_xticks(range(5)); C.set_xticklabels(["CTGAN", "Cond\nCTGAN", "Fair\nSparse", "TVAE", "Cond\nVAE"], fontsize=5.9)
C.set_title("Single-source LIHC (n = 366)", fontsize=6.8, pad=3); despine(C); plab(C, "c")
# d CCA prevalence
vals = [cca["real"]["prevalence"], cca["CTGAN"]["prevalence"], cca["CondCTGAN"]["prevalence"],
        cca["DPmarginal_eps2"]["prevalence"]]
D.bar(range(4), [v * 100 for v in vals], color=[GREY, CB[0], CB[5], CB[2]], width=0.62)
D.axhline(cca["real"]["prevalence"] * 100, color="black", lw=0.7, ls="--")
for i, v in enumerate(vals): D.text(i, v * 100 + 0.8, f"{v*100:.1f}", ha="center", fontsize=5.8)
D.set_ylim(0, 36); D.set_ylabel("IDH-mutant (%)")
D.set_xticks(range(4)); D.set_xticklabels(["Real", "CTGAN", "Cond\nCTGAN", "DP\nmarginal"], fontsize=5.9)
D.set_title("CCA, conditional form (n = 36)", fontsize=6.8, pad=3); despine(D); plab(D, "d")
save(fig, "Fig2_erasure_and_confound")

# ---------------------------------------------------------------- panel set 3
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6))
A, B, C, D = axs.ravel()
plt.subplots_adjust(left=0.09, right=0.985, top=0.93, bottom=0.11, wspace=0.40, hspace=0.58)
meth = ["Real", "CTGAN", "CondCTGAN", "FairSparse", "CondTVAE", "Empirical"]
cols = [GREY, CB[0], CB[5], CB[2], CB[3], CB[6]]
fem = [cv["real"]["female_in_rare"], cv["CTGAN"]["female_in_rare"], cv["CondCTGAN"]["female_in_rare"],
       cv["FairSparse"]["female_in_rare"], cv["CondTVAE"]["female_in_rare"], ext["Empirical"]["female_in_rare"]]
A.bar(range(6), [v * 100 for v in fem], color=cols, width=0.66)
A.axhline(cv["real"]["female_in_rare"] * 100, color="black", lw=0.7, ls="--")
for i, v in enumerate(fem): A.text(i, v * 100 + 1.5, f"{v*100:.0f}", ha="center", fontsize=5.8)
A.set_ylim(0, 108); A.set_ylabel("Female among BAP1+ (%)")
A.set_xticks(range(6)); A.set_xticklabels(["Real", "CTGAN", "Cond\nCTGAN", "Fair\nSparse", "Cond\nTVAE", "Empirical"], fontsize=5.8)
A.set_title("Conditional sex distribution", fontsize=6.8, pad=3); despine(A); plab(A, "a")
v = [cv["real"]["cramers_v"], cv["CTGAN"]["cramers_v"], cv["CondCTGAN"]["cramers_v"],
     cv["FairSparse"]["cramers_v"], cv["CondTVAE"]["cramers_v"]]
B.bar(range(5), v, color=cols[:5], width=0.66)
B.axhline(cv["real"]["cramers_v"], color="black", lw=0.7, ls="--")
for i, x in enumerate(v): B.text(i, x + 0.008, f"{x:.2f}", ha="center", fontsize=5.8)
B.set_ylim(0, 0.42); B.set_ylabel("Cramér's V (BAP1 × sex)")
B.set_xticks(range(5)); B.set_xticklabels(["Real", "CTGAN", "Cond\nCTGAN", "Fair\nSparse", "Cond\nTVAE"], fontsize=5.8)
B.set_title("Association strength", fontsize=6.8, pad=3); despine(B); plab(B, "b")
# c AUC with CI
aucs = [cv["real"]["auc_mean"], cv["CTGAN"]["auc"], cv["CondCTGAN"]["auc"], cv["FairSparse"]["auc"],
        cv["CondTVAE"]["auc"], ext["BalancedCTGAN"]["auc_age"]]
err = []
for m in ["CTGAN", "CondCTGAN", "FairSparse", "CondTVAE"]:
    ci = cv[m]["auc_ci"]; err.append((aucs[["CTGAN", "CondCTGAN", "FairSparse", "CondTVAE"].index(m) + 1] - ci[0], ci[1] - aucs[["CTGAN", "CondCTGAN", "FairSparse", "CondTVAE"].index(m) + 1]))
err = [(0, 0)] + err + [(0, 0)]
C.errorbar(range(6), aucs, yerr=np.array(err).T, fmt="none", ecolor=GREY, lw=0.8, capsize=2)
C.scatter(range(6), aucs, color=cols, s=24, zorder=3)
C.errorbar([0], [aucs[0]], yerr=[[cv["real"]["auc_sd"]], [cv["real"]["auc_sd"]]], fmt="none", ecolor=GREY, lw=0.8, capsize=2)
C.axhline(0.5, color="black", lw=0.6, ls=":")
C.set_ylim(0.15, 1.0); C.set_ylabel("Patient-level CV AUC")
C.set_xticks(range(6)); C.set_xticklabels(["Real", "CTGAN", "Cond\nCTGAN", "Fair\nSparse", "Cond\nTVAE", "Balanced"], fontsize=5.8)
C.set_title("Downstream utility (95% CI)", fontsize=6.8, pad=3); despine(C); plab(C, "c")
# d fidelity
x = np.arange(4); w = 0.2
keys = ["Empirical", "CTGAN", "CondCTGAN", "FairSparse"]
for j, (metric, lab) in enumerate([("age_ks", "Age KS"), ("sex_tv", "Sex TV"), ("grade_tv", "Grade TV"), ("joint_js", "Joint JS")]):
    D.bar(x + (j - 1.5) * w, [ext[m][metric] for m in keys], width=w, color=CB[j], label=lab)
D.set_xticks(x); D.set_xticklabels(["Empirical", "CTGAN", "CondCTGAN", "FairSparse"], rotation=20, ha="right", fontsize=5.8)
D.set_ylabel("Distance (lower is better)"); D.set_ylim(0, 0.45)
D.legend(frameon=False, ncol=2, loc="upper right", fontsize=5.6)
D.set_title("Multi-variable fidelity", fontsize=6.8, pad=3); despine(D); plab(D, "d")
save(fig, "Fig3_association_utility")

# ---------------------------------------------------------------- panel set 4
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6))
A, B, C, D = axs.ravel()
plt.subplots_adjust(left=0.10, right=0.985, top=0.93, bottom=0.11, wspace=0.42, hspace=0.58)
eps = [2, 5, 10, 20]
for tag, col, lab in [("stratified", CB[2], "Subtype-conditioned"), ("unconditional", CB[1], "Unconditional")]:
    m = [dpm[tag][f"eps{float(e)}"]["female_in_rare"] * 100 for e in eps]
    sd = [dpm[tag][f"eps{float(e)}"]["sd_female_in_rare"] * 100 for e in eps]
    A.errorbar(eps, m, yerr=sd, marker="o", ms=3, lw=1, color=col, capsize=2, label=lab)
A.axhline(cv["real"]["female_in_rare"] * 100, color="black", lw=0.7, ls="--")
A.set_xticks(eps); A.set_xticklabels([str(e) for e in eps])
A.set_ylim(0, 110); A.set_xlabel("ε (δ = 0)"); A.set_ylabel("Female among BAP1+ (%)")
A.legend(frameon=False, loc="lower right", fontsize=5.8)
A.set_title("Formal DP marginal release", fontsize=6.8, pad=3); despine(A); plab(A, "a")
# DP-SGD per seed
sig = ["sigma0.5", "sigma1.0", "sigma3.0", "sigma6.0", "sigma10.0"]
epsv = [dpg[s]["agg"]["eps_total"] for s in sig]
for i in range(3):
    y = [dpg[s]["runs"][i]["female_in_rare"] * 100 for s in sig]
    B.plot(epsv, y, marker="o", ms=2.6, lw=0.7, color=CB[0], alpha=0.45)
mean = [dpg[s]["agg"]["female_in_rare"] * 100 for s in sig]
B.plot(epsv, mean, marker="s", ms=3.2, lw=1.2, color=CB[0], label="mean (3 seeds)")
B.plot([], [], color=CB[0], lw=0.7, alpha=0.45, label="individual seeds")
B.axhline(cv["real"]["female_in_rare"] * 100, color="black", lw=0.7, ls="--")
B.set_xscale("log"); B.set_ylim(0, 110); B.set_xlabel("ε (DP-SGD, δ = 1e-5)")
B.set_ylabel("Female among BAP1+ (%)"); B.legend(frameon=False, fontsize=5.6, loc="lower right")
B.set_title("DP-SGD is seed-unstable", fontsize=6.8, pad=3); despine(B); plab(B, "b")
# n*
for eps, col in [(2.0, CB[2]), (5.0, CB[0])]:
    nsr = [3, 5, 8, 12, 16, 19]
    y = [ns[f"eps{eps}"][str(n)]["cramers_mean"] for n in nsr]
    sd = [ns[f"eps{eps}"][str(n)]["cramers_sd"] for n in nsr]
    C.errorbar(nsr, y, yerr=sd, marker="o", ms=2.8, lw=0.9, color=col, capsize=2, label=f"ε = {eps:g}")
C.axhline(cv["real"]["cramers_v"], color="black", lw=0.7, ls="--")
C.axhline(cv["real"]["cramers_v"] - 0.10, color="black", lw=0.7, ls=":")
C.text(3.1, cv["real"]["cramers_v"] + 0.006, "real 0.234", fontsize=5.4)
C.text(3.1, cv["real"]["cramers_v"] - 0.10 - 0.014, "tolerance 0.134", fontsize=5.4)
C.plot([12], [ns["eps2.0"]["12"]["cramers_mean"]], marker="*", ms=7, color=CB[2], zorder=4)
C.plot([8], [ns["eps5.0"]["8"]["cramers_mean"]], marker="*", ms=7, color=CB[0], zorder=4)
C.set_xlabel("Rare-subtype patients (n)"); C.set_ylabel("Cramér's V"); C.set_ylim(0, 0.27)
C.legend(frameon=False, fontsize=5.8, loc="lower right")
C.set_title("n* boundary", fontsize=6.8, pad=3); despine(C); plab(C, "c")
# held-out AUC vs epsilon
xm = [dpu[f"eps{float(e)}"]["auc"][0] for e in [2, 5]]
xe = [2, 5]
ds_eps = [dpsu[f"sigma{s}"]["eps_mean"] for s in ["1.0", "3.0", "6.0", "10.0"]]
ds_auc = [dpsu[f"sigma{s}"]["auc_mean"] for s in ["1.0", "3.0", "6.0", "10.0"]]
D.plot(xe, xm, marker="o", ms=3.4, lw=1.1, color=CB[2], label="Subtype-conditioned marginals")
D.plot(ds_eps, ds_auc, marker="s", ms=3.0, lw=0.9, color=CB[0], label="DP-SGD")
D.axhline(cv["real"]["auc_mean"], color="black", lw=0.6, ls="--")
D.axhline(0.5, color=GREY, lw=0.6, ls=":")
D.set_xscale("log"); D.set_ylim(0.2, 0.9); D.set_xlabel("ε"); D.set_ylabel("Held-out AUC")
D.legend(frameon=False, fontsize=5.6, loc="lower right")
D.set_title("Privacy–utility boundary", fontsize=6.8, pad=3); despine(D); plab(D, "d")
save(fig, "Fig4_formal_dp")

# ---------------------------------------------------------------- panel set 5
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
A, B, C = axs
plt.subplots_adjust(left=0.09, right=0.985, top=0.86, bottom=0.20, wspace=0.42)
order = ["Empirical", "CTGAN", "CondCTGAN", "FairSparse", "DPmarginal"]
labs = ["Empirical", "CTGAN", "Cond\nCTGAN", "Fair\nSparse", "DP\nmarginal"]
m = [mia[k]["auc_mean"] for k in order]
lo = [mia[k]["auc_mean"] - mia[k]["auc_ci"][0] for k in order]
hi = [mia[k]["auc_ci"][1] - mia[k]["auc_mean"] for k in order]
x0 = np.arange(5)
A.errorbar(x0 - 0.12, m, yerr=[lo, hi], fmt="none", ecolor=GREY, lw=0.7, capsize=2)
A.scatter(x0 - 0.12, m, color=[CB[6], CB[0], CB[5], CB[2], CB[3]], s=22, zorder=3, label="Overall")
mk = {"CTGAN": 1, "CondCTGAN": 2, "FairSparse": 3, "DPmarginal": 4}
xs, ys, el, eh, cols = [], [], [], [], []
for k, i in mk.items():
    v, ci = mia_ext[k]["auc_rare"]
    xs.append(i + 0.12); ys.append(v); el.append(v - ci[0]); eh.append(ci[1] - v)
    cols.append([CB[6], CB[0], CB[5], CB[2], CB[3]][i])
A.errorbar(xs, ys, yerr=[el, eh], fmt="none", ecolor=GREY, lw=0.7, capsize=2)
A.scatter(xs, ys, marker="^", color=cols, s=24, zorder=3, label="Rare subgroup")
A.axhline(0.5, color="black", lw=0.6, ls=":"); A.set_ylim(0.3, 0.92)
A.set_xticks(range(5)); A.set_xticklabels(labs, fontsize=5.8); A.set_ylabel("MIA AUC")
A.legend(frameon=False, fontsize=5.2, loc="upper left", ncol=2)
A.set_title("Membership inference", fontsize=6.8, pad=3); despine(A); plab(A, "a")
dm = [mia[k]["dcr_member"] for k in order]; dn = [mia[k]["dcr_nonmember"] for k in order]
B.bar(np.arange(5) - 0.18, dm, width=0.34, color=CB[0], label="Members")
B.bar(np.arange(5) + 0.18, dn, width=0.34, color=CB[4], label="Non-members")
B.set_xticks(range(5)); B.set_xticklabels(labs, fontsize=5.8); B.set_ylabel("Distance to synthetic")
B.legend(frameon=False, fontsize=5.6)
B.set_title("Closest-record distance", fontsize=6.8, pad=3); despine(B); plab(B, "b")
# prevalence bias vs utility-loss summary
labels = ["CTGAN", "CondCTGAN", "FairSparse", "CondTVAE"]
bias = [abs(cv[k]["prevalence"] - cv["real"]["prevalence"]) * 100 for k in labels]
loss = [abs(cv[k]["auc"] - cv["real"]["auc_mean"]) for k in labels]
bias.append(abs(ext["Empirical"]["prevalence"] - cv["real"]["prevalence"]) * 100)
loss.append(abs(ext["Empirical"]["auc_age"] - cv["real"]["auc_mean"]))
C.scatter(bias, loss, color=[CB[0], CB[5], CB[2], CB[3], CB[6]], s=26)
for i, lab in enumerate(["CTGAN", "CondCTGAN", "FairSparse", "CondTVAE", "Empirical"]):
    C.annotate(lab, (bias[i], loss[i]), textcoords="offset points", xytext=(3, 2), fontsize=5.4)
C.set_xlabel("|prevalence error| (pp)"); C.set_ylabel("|AUC − real|"); C.set_xlim(-0.6, 10.5)
C.set_title("Prevalence bias and utility", fontsize=6.8, pad=3); despine(C); plab(C, "c")
save(fig, "Fig5_privacy")
print("done")

# ---------------------------------------------------------------- panel set 1
fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")

def box(x, y, w, h, title, body, fc="#F4F4F4", ec=GREY, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.08",
                                fc=fc, ec=ec, lw=0.7))
    ax.text(x + w / 2, y + h - 0.20, title, ha="center", va="top", fontsize=6.6,
            fontweight="bold" if bold else "normal")
    ax.text(x + w / 2, y + h - 0.48, body, ha="center", va="top", fontsize=5.9, linespacing=1.35)

box(0.12, 3.05, 2.55, 1.65, "FLC spectrum (n = 50)",
    "fusion+ 32 (Francisco)\nfusion− 18 (Hirsch)\nsubtype ≡ source", fc="#FDE7D8")
box(0.12, 1.15, 2.55, 1.55, "TCGA-CHOL (n = 36)",
    "IDH 19% · FGFR2 6%\nKRAS 6% · single source", fc="#E3F0F7")
box(0.12, 0.10, 2.55, 0.82, "TCGA-LIHC (n = 366)",
    "BAP1 5.2% · single source", fc="#E2F2E9")
box(3.55, 2.05, 2.75, 2.20, "FairSparse",
    "(i) subtype-stratified generator\n    one model per subtype\n\n"
    "(ii) subtype-conditioned DP\n    marginals (Laplace, ε, δ=0)", fc="#FFFFFF", bold=True)
box(7.05, 3.40, 2.80, 1.30, "Preservation tests",
    "prevalence · conditional distribution\nsubtype–feature association", fc="#F4F4F4")
box(7.05, 1.85, 2.80, 1.30, "Patient-level evaluation",
    "retrain per fold · 95% CI\nAUC with / without age", fc="#F4F4F4")
box(7.05, 0.30, 2.80, 1.30, "Privacy",
    "holdout MIA · DCR attack\nformal ε/δ accounting", fc="#F4F4F4")

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8,
                                 lw=0.7, color=GREY, shrinkA=2, shrinkB=2))

arrow(2.70, 3.88, 3.52, 3.55)
arrow(2.70, 1.93, 3.52, 2.40)
arrow(2.70, 0.55, 3.52, 2.18)
arrow(6.32, 3.70, 7.02, 3.95)
arrow(6.32, 3.20, 7.02, 2.50)
arrow(6.32, 2.60, 7.02, 1.05)
ax.text(3.02, 4.02, "erasure +\nconfound", fontsize=5.2, color=CB[1], ha="center", va="bottom", bbox=dict(facecolor="white", edgecolor="none", pad=1))
ax.text(3.12, 2.78, "conditional\nimplementation", fontsize=5.2, color=CB[0], ha="center", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=1))
ax.text(3.12, 0.78, "association\ntest", fontsize=5.2, color=CB[2], ha="center", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=1))
ax.text(0.01, 0.98, "a", transform=ax.transAxes, fontsize=8, ha="left", va="top")
save(fig, "Fig1_framework")
