import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# =========================
# PATHS
# =========================

PROCESSED_DIR = "data/processed"
ML_RESULTS_DIR = "data/processed/ml_results"
FIGURES_DIR = "data/processed/figures"

os.makedirs(FIGURES_DIR, exist_ok=True)

EXPRESSION_PATH = os.path.join(PROCESSED_DIR, "expression_matrix_GSE53441.csv")
METADATA_PATH = os.path.join(PROCESSED_DIR, "metadata_GSE53441.csv")
DE_PATH = os.path.join(PROCESSED_DIR, "differential_expression_annotated.csv")

RF_IMPORTANCE_PATH = os.path.join(ML_RESULTS_DIR, "rf_feature_importance.csv")
RF_SHAP_PATH = os.path.join(ML_RESULTS_DIR, "shap_importance.csv")
MLP_SHAP_PATH = os.path.join(ML_RESULTS_DIR, "shap_mlp_importance_annotated.csv")

ROBUSTNESS_PATH = os.path.join(ML_RESULTS_DIR, "robustness_summary.csv")
PERMUTATION_PATH = os.path.join(ML_RESULTS_DIR, "permutation_scores.csv")
MLP_CV_PATH = os.path.join(ML_RESULTS_DIR, "mlp_cv_results.csv")


# =========================
# HELPERS
# =========================

def savefig(filename):
    path = os.path.join(FIGURES_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def load_required_csv(path, name):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name} not found: {path}")
    return pd.read_csv(path)


def get_top_variable_genes(expression_df, n=2000):
    variance = expression_df.var(axis=0)
    return variance.sort_values(ascending=False).head(n).index


# =========================
# LOAD DATA
# =========================

print("Loading data...")

expression_df = pd.read_csv(EXPRESSION_PATH, index_col=0)
metadata_df = pd.read_csv(METADATA_PATH)
de_df = pd.read_csv(DE_PATH)

rf_importance_df = load_required_csv(RF_IMPORTANCE_PATH, "RF feature importance")
rf_shap_df = load_required_csv(RF_SHAP_PATH, "RF SHAP")
mlp_shap_df = load_required_csv(MLP_SHAP_PATH, "MLP SHAP")
robustness_df = load_required_csv(ROBUSTNESS_PATH, "Robustness summary")
permutation_df = load_required_csv(PERMUTATION_PATH, "Permutation scores")
mlp_cv_df = load_required_csv(MLP_CV_PATH, "MLP CV results")

metadata_df["label"] = metadata_df["characteristics_ch1"].apply(
    lambda x: "SCD" if "sickle" in str(x).lower() else "control"
)

metadata_df = metadata_df.set_index("sample_id").loc[expression_df.index]

expression_df = expression_df.apply(pd.to_numeric, errors="coerce")
expression_df = expression_df.fillna(expression_df.mean())

print("Expression:", expression_df.shape)
print("Metadata:", metadata_df.shape)


# =========================
# 1. PCA
# =========================

print("Plotting PCA...")

top_genes = get_top_variable_genes(expression_df, n=2000)
X_pca_input = expression_df[top_genes]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_pca_input)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame({
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1],
    "label": metadata_df["label"].values,
    "sample_id": expression_df.index
})

plt.figure(figsize=(8, 6))

for label in ["SCD", "control"]:
    subset = pca_df[pca_df["label"] == label]
    plt.scatter(subset["PC1"], subset["PC2"], label=label, s=60)

plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
plt.title("PCA of GSE53441 expression profiles")
plt.legend()
savefig("01_pca_scd_vs_control.png")


# =========================
# 2. MODEL COMPARISON RF vs MLP
# =========================

print("Plotting model comparison...")

metrics = ["Accuracy", "Precision", "Recall", "F1-score"]

rf_values = [0.971, 0.967, 1.000, 0.982]
mlp_values = [
    mlp_cv_df["accuracy"].mean(),
    mlp_cv_df["precision"].mean(),
    mlp_cv_df["recall"].mean(),
    mlp_cv_df["f1"].mean(),
]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(8, 6))
plt.bar(x - width / 2, rf_values, width, label="Random Forest")
plt.bar(x + width / 2, mlp_values, width, label="MLP")

plt.xticks(x, metrics)
plt.ylim(0, 1.1)
plt.ylabel("Score")
plt.title("Model performance comparison")
plt.legend()

for i, value in enumerate(rf_values):
    plt.text(i - width / 2, value + 0.02, f"{value:.2f}", ha="center", fontsize=8)

for i, value in enumerate(mlp_values):
    plt.text(i + width / 2, value + 0.02, f"{value:.2f}", ha="center", fontsize=8)

savefig("02_model_comparison_rf_vs_mlp.png")


# =========================
# 3. CV ACCURACY BOXPLOT
# =========================

print("Plotting CV stability...")

rf_cv_path = os.path.join(ML_RESULTS_DIR, "cv_rf_top_2000.csv")
rf_cv_df = load_required_csv(rf_cv_path, "RF CV top 2000")

plt.figure(figsize=(7, 6))
plt.boxplot(
    [rf_cv_df["accuracy"], mlp_cv_df["accuracy"]],
    labels=["Random Forest", "MLP"]
)
plt.ylabel("Accuracy")
plt.title("Cross-validation accuracy stability")
savefig("03_cv_accuracy_boxplot.png")


# =========================
# 4. ROBUSTNESS TO FEATURE COUNT
# =========================

print("Plotting robustness to feature count...")

rf_rows = robustness_df[
    robustness_df["experiment"].isin(["RF top 2000", "RF top 500", "RF top 200"])
].copy()

rf_rows["n_features"] = rf_rows["experiment"].str.extract(r"(\d+)").astype(int)

rf_rows = rf_rows.sort_values("n_features", ascending=False)

plt.figure(figsize=(8, 6))
plt.errorbar(
    rf_rows["n_features"],
    rf_rows["accuracy_mean"],
    yerr=rf_rows["accuracy_std"],
    marker="o",
    capsize=5,
    label="RF"
)

plt.gca().invert_xaxis()
plt.xlabel("Number of selected genes")
plt.ylabel("Accuracy")
plt.ylim(0.8, 1.05)
plt.title("Robustness to feature count")
plt.legend()
savefig("04_feature_count_robustness.png")


# =========================
# 5. CENTERING ROBUSTNESS
# =========================

print("Plotting centering robustness...")

selected_experiments = [
    "RF top 2000",
    "RF top 500",
    "RF top 200",
    "RF centered top 2000",
    "RF centered top 500",
    "RF centered top 200",
]

center_df = robustness_df[robustness_df["experiment"].isin(selected_experiments)].copy()

plt.figure(figsize=(10, 6))
plt.bar(center_df["experiment"], center_df["accuracy_mean"])
plt.xticks(rotation=45, ha="right")
plt.ylabel("Accuracy")
plt.ylim(0.8, 1.05)
plt.title("Effect of sample-centering on RF performance")
savefig("05_centering_robustness.png")


# =========================
# 6. PERMUTATION TEST
# =========================

print("Plotting permutation test...")

real_accuracy = 0.971
perm_scores = permutation_df["permutation_accuracy"]

plt.figure(figsize=(8, 6))
plt.hist(perm_scores, bins=20, alpha=0.8)
plt.axvline(real_accuracy, linestyle="--", linewidth=2, label=f"Real accuracy = {real_accuracy:.3f}")
plt.xlabel("Accuracy under permuted labels")
plt.ylabel("Frequency")
plt.title("Permutation test for Random Forest")
plt.legend()
savefig("06_permutation_test.png")


# =========================
# 7. RF FEATURE IMPORTANCE TOP GENES
# =========================

print("Plotting RF feature importance...")

top_rf = rf_importance_df.head(20).copy()
top_rf["gene_label"] = top_rf["gene_symbol_clean"].fillna(top_rf["gene"])

top_rf = top_rf.sort_values("rf_importance")

plt.figure(figsize=(8, 8))
plt.barh(top_rf["gene_label"], top_rf["rf_importance"])
plt.xlabel("RF feature importance")
plt.title("Top 20 Random Forest important genes")
savefig("07_rf_feature_importance_top20.png")


# =========================
# 8. RF SHAP TOP GENES
# =========================

print("Plotting RF SHAP importance...")

top_rf_shap = rf_shap_df.head(20).copy()
top_rf_shap["gene_label"] = top_rf_shap["gene_symbol_clean"].fillna(top_rf_shap["gene"])
top_rf_shap = top_rf_shap.sort_values("shap_importance")

plt.figure(figsize=(8, 8))
plt.barh(top_rf_shap["gene_label"], top_rf_shap["shap_importance"])
plt.xlabel("Mean |SHAP value|")
plt.title("Top 20 RF SHAP genes")
savefig("08_rf_shap_top20.png")


# =========================
# 9. MLP SHAP TOP GENES
# =========================

print("Plotting MLP SHAP importance...")

top_mlp_shap = mlp_shap_df.head(20).copy()
top_mlp_shap["gene_label"] = top_mlp_shap["gene_readable"].fillna(top_mlp_shap["gene"])
top_mlp_shap = top_mlp_shap.sort_values("shap_importance")

plt.figure(figsize=(8, 8))
plt.barh(top_mlp_shap["gene_label"], top_mlp_shap["shap_importance"])
plt.xlabel("Mean |SHAP value|")
plt.title("Top 20 MLP SHAP genes")
savefig("09_mlp_shap_top20.png")


# =========================
# 10. RF vs MLP SHAP COMPARISON
# =========================

print("Plotting RF vs MLP SHAP comparison...")

rf_tmp = rf_shap_df.copy()
rf_tmp["gene_readable"] = rf_tmp["gene_symbol_clean"].fillna(rf_tmp["gene"])

mlp_tmp = mlp_shap_df.copy()
mlp_tmp["gene_readable"] = mlp_tmp["gene_readable"].fillna(mlp_tmp["gene"])

merged = rf_tmp[["gene_readable", "shap_importance"]].merge(
    mlp_tmp[["gene_readable", "shap_importance"]],
    on="gene_readable",
    how="inner",
    suffixes=("_rf", "_mlp")
)

plt.figure(figsize=(7, 6))
plt.scatter(merged["shap_importance_rf"], merged["shap_importance_mlp"], s=50)

for _, row in merged.sort_values("shap_importance_rf", ascending=False).head(10).iterrows():
    plt.text(
        row["shap_importance_rf"],
        row["shap_importance_mlp"],
        row["gene_readable"],
        fontsize=8
    )

plt.xlabel("RF mean |SHAP value|")
plt.ylabel("MLP mean |SHAP value|")
plt.title("Comparison of RF and MLP SHAP gene importance")
savefig("10_rf_vs_mlp_shap_comparison.png")


# =========================
# 11. HEATMAP TOP RF SHAP GENES
# =========================

print("Plotting heatmap...")

top_genes_rf = rf_shap_df.head(20)["gene"].tolist()
available_genes = [g for g in top_genes_rf if g in expression_df.columns]

heatmap_df = expression_df[available_genes].copy()
heatmap_df = heatmap_df.sub(heatmap_df.mean(axis=0), axis=1)
heatmap_df = heatmap_df.div(heatmap_df.std(axis=0), axis=1)
heatmap_df = heatmap_df.fillna(0)

# sort samples by label
sample_order = metadata_df.sort_values("label").index
heatmap_df = heatmap_df.loc[sample_order]

gene_labels = (
    rf_shap_df.set_index("gene")
    .loc[available_genes]["gene_symbol_clean"]
    .fillna(pd.Series(available_genes, index=available_genes))
    .tolist()
)

plt.figure(figsize=(12, 8))
plt.imshow(heatmap_df.values, aspect="auto")
plt.colorbar(label="Z-score expression")
plt.yticks(range(len(heatmap_df.index)), metadata_df.loc[heatmap_df.index, "label"], fontsize=6)
plt.xticks(range(len(gene_labels)), gene_labels, rotation=90)
plt.title("Expression heatmap of top RF SHAP genes")
savefig("11_heatmap_top_rf_shap_genes.png")


# =========================
# 12. GENE EXPRESSION BOXPLOTS
# =========================

print("Plotting selected gene boxplots...")

selected_gene_symbols = ["IFI44L", "RSAD2", "HBA1", "HBG1", "KLF1", "SLC4A1"]

annotation = de_df[["gene", "gene_symbol_clean"]].drop_duplicates(subset=["gene"])

for symbol in selected_gene_symbols:
    probes = annotation[annotation["gene_symbol_clean"] == symbol]["gene"].tolist()
    probes = [p for p in probes if p in expression_df.columns]

    if not probes:
        print(f"Skipping {symbol}: no probe found in expression matrix.")
        continue

    probe = probes[0]

    plot_df = pd.DataFrame({
        "expression": expression_df[probe],
        "label": metadata_df["label"]
    })

    groups = ["control", "SCD"]
    data = [plot_df[plot_df["label"] == g]["expression"] for g in groups]

    plt.figure(figsize=(6, 5))
    plt.boxplot(data, labels=groups)
    plt.ylabel("Expression")
    plt.title(f"{symbol} expression ({probe})")
    savefig(f"12_boxplot_{symbol}.png")


print("\nAll plots saved.")