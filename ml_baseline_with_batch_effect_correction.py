import os
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold


EXPRESSION_PATH = "data/processed/expression_matrix_GSE53441.csv"
METADATA_PATH = "data/processed/metadata_GSE53441.csv"

OUT_DIR = "data/processed/ml_results"
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5
N_PERMUTATIONS = 100


def load_data():
    expression_df = pd.read_csv(EXPRESSION_PATH, index_col=0)
    metadata_df = pd.read_csv(METADATA_PATH)

    metadata_df["label"] = metadata_df["characteristics_ch1"].apply(
        lambda x: "SCD" if "sickle" in str(x).lower() else "control"
    )

    metadata_df = metadata_df.set_index("sample_id").loc[expression_df.index]

    y = metadata_df["label"].map({"control": 0, "SCD": 1})

    if y.isna().any():
        raise ValueError("Some labels could not be mapped to numeric values.")

    expression_df = expression_df.apply(pd.to_numeric, errors="coerce")
    expression_df = expression_df.fillna(expression_df.mean())

    if expression_df.isna().sum().sum() > 0:
        raise ValueError("Expression matrix still contains NaN values after imputation.")

    return expression_df, metadata_df, y


def sample_center(X: pd.DataFrame) -> pd.DataFrame:
    X_centered = X.sub(X.mean(axis=1), axis=0)

    if X_centered.isna().sum().sum() > 0:
        X_centered = X_centered.fillna(0)

    return X_centered


def apply_combat_if_possible(
    X: pd.DataFrame,
    metadata_df: pd.DataFrame
) -> tuple[pd.DataFrame, bool]:
    """
    ComBat можно применять только если в metadata есть batch column.
    Сейчас в GSE53441 явной batch-колонки нет, поэтому функция безопасно пропускает этот шаг.
    """
    batch_col = None

    for candidate in ["batch", "Batch", "batch_id", "platform", "date"]:
        if candidate in metadata_df.columns:
            batch_col = candidate
            break

    if batch_col is None:
        print("ComBat skipped: no batch column found in metadata.")
        return X, False

    try:
        from neurocombat_sklearn import CombatModel

        print(f"Applying ComBat using batch column: {batch_col}")

        combat = CombatModel()
        X_corrected = combat.fit_transform(
            X.values,
            metadata_df[[batch_col]].values
        )

        X_corrected = pd.DataFrame(
            X_corrected,
            index=X.index,
            columns=X.columns
        )

        return X_corrected, True

    except ImportError:
        print("ComBat skipped: install neurocombat-sklearn to enable it.")
        return X, False


def evaluate_rf_cv(
    X_full: pd.DataFrame,
    y: pd.Series,
    n_features: int = 2000,
    random_state: int = 42
) -> pd.DataFrame:
    skf = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=random_state
    )

    rows = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X_full, y), start=1):
        X_train = X_full.iloc[train_idx]
        X_test = X_full.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        # Feature selection only on train — no leakage
        variance = X_train.var(axis=0)
        top_genes = variance.sort_values(ascending=False).head(n_features).index

        X_train = X_train[top_genes]
        X_test = X_test[top_genes]

        model = RandomForestClassifier(
            n_estimators=300,
            random_state=random_state,
            class_weight="balanced",
            max_features="sqrt",
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        rows.append({
            "fold": fold,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
        })

    return pd.DataFrame(rows)


def permutation_test(
    X_full: pd.DataFrame,
    y: pd.Series,
    n_features: int = 2000,
    n_permutations: int = 100
) -> np.ndarray:
    rng = np.random.default_rng(RANDOM_STATE)
    perm_scores = []

    for i in range(n_permutations):
        y_perm = pd.Series(
            rng.permutation(y.values),
            index=y.index
        )

        cv_df = evaluate_rf_cv(
            X_full=X_full,
            y=y_perm,
            n_features=n_features,
            random_state=RANDOM_STATE + i,
        )

        perm_scores.append(cv_df["accuracy"].mean())

    return np.array(perm_scores)


def summarize_cv(name: str, cv_df: pd.DataFrame) -> dict:
    summary = {
        "experiment": name,
        "accuracy_mean": cv_df["accuracy"].mean(),
        "accuracy_std": cv_df["accuracy"].std(),
        "precision_mean": cv_df["precision"].mean(),
        "precision_std": cv_df["precision"].std(),
        "recall_mean": cv_df["recall"].mean(),
        "recall_std": cv_df["recall"].std(),
        "f1_mean": cv_df["f1"].mean(),
        "f1_std": cv_df["f1"].std(),
    }

    print(f"\n=== {name} ===")
    print(f"Accuracy:  {summary['accuracy_mean']:.3f} ± {summary['accuracy_std']:.3f}")
    print(f"Precision: {summary['precision_mean']:.3f} ± {summary['precision_std']:.3f}")
    print(f"Recall:    {summary['recall_mean']:.3f} ± {summary['recall_std']:.3f}")
    print(f"F1-score:  {summary['f1_mean']:.3f} ± {summary['f1_std']:.3f}")

    return summary


def main():
    expression_df, metadata_df, y = load_data()

    print("Expression:", expression_df.shape)
    print("Labels:")
    print(y.value_counts())

    experiments = []

    # Variant 1: feature robustness
    for n_features in [2000, 500, 200]:
        cv_df = evaluate_rf_cv(expression_df, y, n_features=n_features)
        cv_df.to_csv(
            os.path.join(OUT_DIR, f"cv_rf_top_{n_features}.csv"),
            index=False
        )
        experiments.append(summarize_cv(f"RF top {n_features}", cv_df))

    # Variant 3: sample-centering
    X_centered = sample_center(expression_df)

    for n_features in [2000, 500, 200]:
        cv_df = evaluate_rf_cv(X_centered, y, n_features=n_features)
        cv_df.to_csv(
            os.path.join(OUT_DIR, f"cv_rf_centered_top_{n_features}.csv"),
            index=False
        )
        experiments.append(summarize_cv(f"RF centered top {n_features}", cv_df))

    # Variant 4: ComBat if possible
    X_combat, combat_applied = apply_combat_if_possible(expression_df, metadata_df)

    if combat_applied:
        for n_features in [2000, 500, 200]:
            cv_df = evaluate_rf_cv(X_combat, y, n_features=n_features)
            cv_df.to_csv(
                os.path.join(OUT_DIR, f"cv_rf_combat_top_{n_features}.csv"),
                index=False
            )
            experiments.append(summarize_cv(f"RF ComBat top {n_features}", cv_df))

    summary_df = pd.DataFrame(experiments)
    summary_df.to_csv(
        os.path.join(OUT_DIR, "robustness_summary.csv"),
        index=False
    )

    # Permutation test on main setting
    print("\n=== Permutation test ===")
    real_cv = evaluate_rf_cv(expression_df, y, n_features=2000)
    real_accuracy = real_cv["accuracy"].mean()

    perm_scores = permutation_test(
        expression_df,
        y,
        n_features=2000,
        n_permutations=N_PERMUTATIONS
    )

    p_value = (np.sum(perm_scores >= real_accuracy) + 1) / (len(perm_scores) + 1)

    print(f"Real accuracy: {real_accuracy:.3f}")
    print(f"Permutation mean accuracy: {perm_scores.mean():.3f}")
    print(f"Permutation std accuracy: {perm_scores.std():.3f}")
    print(f"Permutation p-value: {p_value:.4f}")

    pd.DataFrame({
        "permutation_accuracy": perm_scores
    }).to_csv(
        os.path.join(OUT_DIR, "permutation_scores.csv"),
        index=False
    )

    with open(os.path.join(OUT_DIR, "permutation_result.txt"), "w") as f:
        f.write(f"Real accuracy: {real_accuracy:.4f}\n")
        f.write(f"Permutation mean accuracy: {perm_scores.mean():.4f}\n")
        f.write(f"Permutation std accuracy: {perm_scores.std():.4f}\n")
        f.write(f"Permutation p-value: {p_value:.4f}\n")

    print("\nDone.")


main()