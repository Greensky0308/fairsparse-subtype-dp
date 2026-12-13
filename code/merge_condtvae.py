"""Merge the 800-epoch conditional-TVAE run into cv_lihc.json for the conditional-TVAE comparison."""
import json
cv = json.load(open("cv_lihc.json"))
ct = json.load(open("conditional_tvae_800.json"))
cv["CondTVAE"] = {
    "auc": ct["auc"]["mean"], "auc_ci": ct["auc"]["ci"],
    "prevalence": ct["prevalence"]["mean"], "cramers_v": ct["cramers_v"]["mean"],
    "rate_gap": ct["gap"]["mean"], "female_in_rare": ct["female"]["mean"],
    "sd_female_in_rare": ct["female"]["sd"], "sd_cramers_v": ct["cramers_v"]["sd"],
    "sd_auc": ct["auc"]["sd"],
}
json.dump(cv, open("cv_lihc.json", "w"), indent=2)
print("updated CondTVAE in cv_lihc.json")
