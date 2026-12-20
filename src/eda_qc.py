import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from data_loader import load_gse99039

os.makedirs("figures", exist_ok=True)
X, meta = load_gse99039()

# 1. Inspect Diagnosis across Original Study Splits & Batches
print("\n=== Diagnosis vs. Original Learning Set ===")
print(pd.crosstab(meta["disease_label"], meta["learning_set"]))

print("\n=== Top 10 Batches vs. Diagnosis (IPD vs CONTROL) ===")
sub = meta[meta["disease_label"].isin(["CONTROL", "IPD"])].copy()
print(pd.crosstab(sub["batch"], sub["disease_label"]).head(12))

# 2. Check Age and Sex Confounders
sub["age_num"] = pd.to_numeric(sub["age_at_exam"], errors="coerce")
print("\n=== Age at Exam Summary (IPD vs CONTROL) ===")
print(sub.groupby("disease_label")["age_num"].describe()[["count", "mean", "std", "50%"]])

print("\n=== Sex Distribution (IPD vs CONTROL) ===")
print(pd.crosstab(sub["disease_label"], sub["sex"], dropna=False))

# 3. PCA: Disease Status vs. Batch Effect (on top 2,000 most variable genes)
top_var_genes = X.var().nlargest(2000).index
X_scaled = StandardScaler().fit_transform(X[top_var_genes])

pca = PCA(n_components=2, random_state=42)
pcs = pca.fit_transform(X_scaled)
pca_df = pd.DataFrame(pcs, index=X.index, columns=["PC1", "PC2"]).join(meta)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

# Plot A: Colored by Disease Group
focus_groups = ["CONTROL", "IPD", "GPD", "PSP", "MSA"]
pca_focus = pca_df[pca_df["disease_label"].isin(focus_groups)]
sns.scatterplot(
    data=pca_focus, x="PC1", y="PC2", hue="disease_label",
    alpha=0.75, s=45, ax=axes[0], palette="Set2"
)
axes[0].set_title(f"PCA by Diagnosis (PC1: {pca.explained_variance_ratio_[0]:.1%}, PC2: {pca.explained_variance_ratio_[1]:.1%})")
axes[0].legend(title="Diagnosis", frameon=True)

# Plot B: Colored by Batch Prefix (Neuro vs E7R vs E8R)
sns.scatterplot(
    data=pca_df, x="PC1", y="PC2", hue="batch_prefix",
    alpha=0.75, s=45, ax=axes[1], palette="Dark2"
)
axes[1].set_title("PCA by Consortium Batch Prefix")
axes[1].legend(title="Batch Prefix", frameon=True)

plt.tight_layout()
plt.savefig("figures/01_pca_batch_vs_disease.png")
print("\nSaved PCA figure to figures/01_pca_batch_vs_disease.png")
