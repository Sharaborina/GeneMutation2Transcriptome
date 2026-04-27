import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
from sklearn.model_selection import StratifiedKFold


# =========================
# 0. Paths
# =========================

EXPRESSION_PATH = "data/processed/expression_matrix_GSE53441.csv"
METADATA_PATH = "data/processed/metadata_GSE53441.csv"
DE_PATH = "data/processed/differential_expression_annotated.csv"

OUT_DIR = "data/processed/ml_results"
os.makedirs(OUT_DIR, exist_ok=True)


# =========================
# 1. Load data
# =========================

print("Loading data...")

expression_df = pd.read_csv(EXPRESSION_PATH, index_col=0)
metadata_df = pd.read_csv(METADATA_PATH)
de_df = pd.read_csv(DE_PATH)

print("Expression:", expression_df.shape)
print("Metadata:", metadata_df.shape)


# =========================
# 2. Labels
# =========================

metadata_df["label"] = metadata_df["characteristics_ch1"].apply(
    lambda x: "SCD" if "sickle" in str(x).lower() else "control"
)

metadata_df = metadata_df.set_index("sample_id")
metadata_df = metadata_df.loc[expression_df.index]

y = metadata_df["label"].map({"control": 0, "SCD": 1})

if y.isna().any():
    raise ValueError("Some labels are NaN!")

print(y.value_counts())


# =========================
# 3. Clean data
# =========================

expression_df = expression_df.apply(pd.to_numeric, errors="coerce")
expression_df = expression_df.fillna(expression_df.mean())

X_full = expression_df.copy()


# =========================
# 4. Cross-validation (RF)
# =========================

print("\n=== Cross-validation (Random Forest) ===")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

acc_scores = []
precision_scores = []
recall_scores = []
f1_scores = []

for fold, (train_idx, test_idx) in enumerate(skf.split(X_full, y)):
    print(f"\nFold {fold+1}")

    X_train = X_full.iloc[train_idx]
    X_test = X_full.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # Feature selection (no leakage)
    variance = X_train.var(axis=0)
    top_genes = variance.sort_values(ascending=False).head(2000).index

    X_train = X_train[top_genes]
    X_test = X_test[top_genes]

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"Accuracy:  {acc:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1-score:  {f1:.3f}")

    acc_scores.append(acc)
    precision_scores.append(precision)
    recall_scores.append(recall)
    f1_scores.append(f1)


print("\n=== CV Results ===")
print(f"Accuracy:  {np.mean(acc_scores):.3f} ± {np.std(acc_scores):.3f}")
print(f"Precision: {np.mean(precision_scores):.3f} ± {np.std(precision_scores):.3f}")
print(f"Recall:    {np.mean(recall_scores):.3f} ± {np.std(recall_scores):.3f}")
print(f"F1-score:  {np.mean(f1_scores):.3f} ± {np.std(f1_scores):.3f}")


# =========================
# 5. Final model (ALL data)
# =========================

print("\nTraining final model on ALL data...")

variance = X_full.var(axis=0)
top_genes = variance.sort_values(ascending=False).head(2000).index

X = X_full[top_genes]

rf_model = RandomForestClassifier(
    n_estimators=500,
    random_state=42,
    class_weight="balanced"
)

rf_model.fit(X, y)


# =========================
# 6. Feature importance
# =========================

print("\nFeature importance...")

importance_df = pd.DataFrame({
    "gene": X.columns,
    "rf_importance": rf_model.feature_importances_
})

annotation_df = (
    de_df[["gene", "gene_symbol_clean"]]
    .drop_duplicates(subset=["gene"])
)

importance_df = importance_df.merge(annotation_df, on="gene", how="left")
importance_df = importance_df.sort_values(by="rf_importance", ascending=False)

print(importance_df.head(20))

importance_df.to_csv(os.path.join(OUT_DIR, "rf_feature_importance.csv"), index=False)


# =========================
# 7. SHAP
# =========================

print("\nRunning SHAP on full model...")

explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X)

# универсальная обработка форматов SHAP
if isinstance(shap_values, list):
    shap_values_scd = shap_values[1]
elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
    shap_values_scd = shap_values[:, :, 1]
else:
    shap_values_scd = shap_values

if shap_values_scd.shape != X.shape:
    raise ValueError(f"SHAP shape mismatch: {shap_values_scd.shape} vs {X.shape}")

print("SHAP shape:", shap_values_scd.shape)


# =========================
# SHAP plots
# =========================

plt.figure()
shap.summary_plot(shap_values_scd, X, show=False, max_display=20)
plt.savefig(os.path.join(OUT_DIR, "shap_summary.png"), dpi=300, bbox_inches="tight")
plt.close()

plt.figure()
shap.summary_plot(shap_values_scd, X, plot_type="bar", show=False, max_display=20)
plt.savefig(os.path.join(OUT_DIR, "shap_bar.png"), dpi=300, bbox_inches="tight")
plt.close()


# =========================
# SHAP importance table
# =========================

shap_importance = np.abs(shap_values_scd).mean(axis=0)

shap_df = pd.DataFrame({
    "gene": X.columns,
    "shap_importance": shap_importance
})

shap_df = shap_df.merge(annotation_df, on="gene", how="left")
shap_df = shap_df.sort_values(by="shap_importance", ascending=False)

print("\nTop SHAP genes:")
print(shap_df.head(20))

shap_df.to_csv(os.path.join(OUT_DIR, "shap_importance.csv"), index=False)

print("\nDone")
