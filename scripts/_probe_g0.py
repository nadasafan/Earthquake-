import pandas as pd

c = pd.read_csv(r"results/paper_multiregion/table_C_g_curves.csv")
z = c[c.g == 0]
print("g0", len(z))
print(z[["region", "model", "auc", "boot_p2.5"]].to_string(index=False))
print("lo_not_above", int((z["boot_p2.5"] <= 0.5).sum()))
p = pd.read_csv(r"results/multiregion_paired.csv")
print("experiments", sorted(p.experiment.unique()))
print(p.columns.tolist())
sub = p[p.experiment == "pooled"]
print(sub[["region", "model", "best_control"]].drop_duplicates().to_string(index=False))
