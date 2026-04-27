import os
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# =========================
# CONFIG
# =========================

EXPRESSION_PATH = "data/processed/expression_matrix_GSE53441.csv"
METADATA_PATH = "data/processed/metadata_GSE53441.csv"
DE_PATH = "data/processed/differential_expression_annotated.csv"

OUT_DIR = "data/processed/ml_results"
os.makedirs(OUT_DIR, exist_ok=True)

N_SPLITS = 5
RANDOM_STATE = 42
TOP_N_GENES = 200


# =========================
# 1. LOAD + CLEAN
# =========================

def load_and_prepare_data():
    expression_df = pd.read_csv(EXPRESSION_PATH, index_col=0)
    metadata_df = pd.read_csv(METADATA_PATH)

    metadata_df["label"] = metadata_df["characteristics_ch1"].apply(
        lambda x: "SCD" if "sickle" in str(x).lower() else "control"
    )

    metadata_df = metadata_df.set_index("sample_id").loc[expression_df.index]
    y = metadata_df["label"].map({"control": 0, "SCD": 1})

    if y.isna().any():
        raise ValueError("Some labels could not be mapped.")

    expression_df = expression_df.apply(pd.to_numeric, errors="coerce")
    expression_df = expression_df.fillna(expression_df.mean())

    if expression_df.isna().sum().sum() > 0:
        raise ValueError("Expression matrix still contains NaN values.")

    return expression_df, y


# =========================
# 2. LOAD ANNOTATION
# =========================

def load_annotation():
    de_df = pd.read_csv(DE_PATH)

    required_cols = {"gene", "gene_symbol_clean"}
    missing_cols = required_cols - set(de_df.columns)

    if missing_cols:
        raise ValueError(f"Missing columns in annotation file: {missing_cols}")

    annotation_df = (
        de_df[["gene", "gene_symbol_clean"]]
        .drop_duplicates(subset=["gene"])
        .copy()
    )

    return annotation_df


# =========================
# 3. FEATURE SELECTION
# =========================

def select_features(X_train, X_test, n_features=200):
    variance = X_train.var(axis=0)
    top_genes = variance.sort_values(ascending=False).head(n_features).index

    return X_train[top_genes], X_test[top_genes], top_genes


# =========================
# 4. SCALING
# =========================

def scale_data(X_train, X_test):
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled


# =========================
# 5. MODEL
# =========================

def build_model():
    return MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=0.001,
        max_iter=500,
        random_state=RANDOM_STATE,
        early_stopping=True,
        validation_fraction=0.2,
        n_iter_no_change=20
    )


# =========================
# 6. CROSS-VALIDATION
# =========================

def run_mlp_cv(X, y):
    skf = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    results = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        print(f"\n=== Fold {fold} ===")

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        # Feature selection inside fold — no leakage
        X_train, X_test, genes = select_features(X_train, X_test, TOP_N_GENES)

        # Scaling inside fold
        X_train, X_test = scale_data(X_train, X_test)

        model = build_model()
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        print(f"Accuracy:  {acc:.3f}")
        print(f"Precision: {precision:.3f}")
        print(f"Recall:    {recall:.3f}")
        print(f"F1:        {f1:.3f}")

        results.append({
            "fold": fold,
            "accuracy": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1
        })

    return pd.DataFrame(results)


# =========================
# 7. SUMMARY
# =========================

def summarize(df):
    print("\n=== MLP Results ===")
    print(f"Accuracy:  {df['accuracy'].mean():.3f} ± {df['accuracy'].std():.3f}")
    print(f"Precision: {df['precision'].mean():.3f} ± {df['precision'].std():.3f}")
    print(f"Recall:    {df['recall'].mean():.3f} ± {df['recall'].std():.3f}")
    print(f"F1:        {df['f1'].mean():.3f} ± {df['f1'].std():.3f}")


# =========================
# 8. SHAP FOR MLP
# =========================

def run_shap_for_mlp(X, y, annotation_df):
    print("\n=== SHAP for MLP ===")

    # Feature selection on all data for final interpretability model
    variance = X.var(axis=0)
    top_genes = variance.sort_values(ascending=False).head(TOP_N_GENES).index

    X_selected = X[top_genes]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_selected)

    X_scaled_df = pd.DataFrame(
        X_scaled,
        index=X_selected.index,
        columns=top_genes
    )

    model = build_model()
    model.fit(X_scaled_df, y)

    sample_size = min(20, len(X_scaled_df))
    background_size = min(10, sample_size)

    X_sample = X_scaled_df.sample(n=sample_size, random_state=RANDOM_STATE)
    background = X_sample.sample(n=background_size, random_state=RANDOM_STATE)

    print("Running SHAP KernelExplainer...")

    explainer = shap.KernelExplainer(model.predict_proba, background)
    shap_values = explainer.shap_values(X_sample)

    # Handle SHAP formats
    if isinstance(shap_values, list):
        shap_values_scd = shap_values[1]
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_values_scd = shap_values[:, :, 1]
    else:
        shap_values_scd = shap_values

    if shap_values_scd.shape != X_sample.shape:
        raise ValueError(
            f"Unexpected SHAP shape: {shap_values_scd.shape}, expected {X_sample.shape}"
        )

    shap_importance = np.abs(shap_values_scd).mean(axis=0)

    shap_df = pd.DataFrame({
        "gene": X_sample.columns,
        "shap_importance": shap_importance
    })

    # Annotation: probe ID → gene symbol
    shap_df = shap_df.merge(
        annotation_df,
        on="gene",
        how="left"
    )

    shap_df["gene_readable"] = shap_df["gene_symbol_clean"].fillna(shap_df["gene"])

    shap_df = shap_df.sort_values(by="shap_importance", ascending=False)

    print("\nTop SHAP genes for MLP:")
    print(
        shap_df[["gene", "gene_readable", "shap_importance"]]
        .head(20)
        .to_string(index=False)
    )

    shap_df.to_csv(
        os.path.join(OUT_DIR, "shap_mlp_importance_annotated.csv"),
        index=False
    )

    # For plot: rename columns to readable symbols where possible
    readable_columns = []
    for col in X_sample.columns:
        match = annotation_df.loc[annotation_df["gene"] == col, "gene_symbol_clean"]
        if len(match) > 0 and pd.notna(match.iloc[0]):
            readable_columns.append(match.iloc[0])
        else:
            readable_columns.append(col)

    X_sample_readable = X_sample.copy()
    X_sample_readable.columns = readable_columns

    plt.figure()
    shap.summary_plot(
        shap_values_scd,
        X_sample_readable,
        show=False,
        max_display=20
    )

    plt.savefig(
        os.path.join(OUT_DIR, "shap_mlp_summary_annotated.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nSHAP for MLP done.")


# =========================
# RUN
# =========================

X, y = load_and_prepare_data()
annotation_df = load_annotation()

print("Data shape:", X.shape)
print("Labels:")
print(y.value_counts())

results = run_mlp_cv(X, y)
summarize(results)

results.to_csv(
    os.path.join(OUT_DIR, "mlp_cv_results.csv"),
    index=False
)

run_shap_for_mlp(X, y, annotation_df)
