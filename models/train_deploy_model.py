"""
Train the deployment model for the FastAPI app.

Loads the outlier-cleaned interim data (02_outliers_removed_chauvenet.pkl),
rebuilds features using the *fast* feature set (see pipeline.py docstring),
fits a Random Forest via grid search, evaluates with a participant held out,
then refits on all data and saves a single artifact file:

    model_artifact.joblib
        {
            "model": trained RandomForestClassifier,
            "feature_columns": [...],
            "pca_model": fitted sklearn PCA(n_components=3),
            "pca_stats": {col: {"mean":.., "range":..}, ...},
        }
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report

from pipeline import (
    BASIC_COLS,
    TEMPORAL_WINDOW,
    apply_lowpass,
    add_vector_magnitudes,
    add_temporal_features,
)



def build_training_features(df: pd.DataFrame):
    df = df.copy()
    for col in BASIC_COLS:
        df[col] = df[col].interpolate()
    df = df.dropna(subset=BASIC_COLS)

    # Low-pass filter (matches build_features.py: applied across full df)
    df_lp = apply_lowpass(df, BASIC_COLS)

    # PCA (fit on the full training set; save stats + model for inference)
    norm = pd.DataFrame(index=df_lp.index)
    pca_stats = {}
    for col in BASIC_COLS:
        mean = df_lp[col].mean()
        rng = df_lp[col].max() - df_lp[col].min()
        pca_stats[col] = {"mean": float(mean), "range": float(rng)}
        norm[col] = (df_lp[col] - mean) / rng if rng != 0 else 0.0

    pca_model = PCA(n_components=3)
    pca_model.fit(norm[BASIC_COLS])
    comps = pca_model.transform(norm[BASIC_COLS])
    df_pca = df_lp.copy()
    for i in range(3):
        df_pca[f"pca_{i+1}"] = comps[:, i]

    df_sq = add_vector_magnitudes(df_pca)

    # Temporal features computed PER SET (no leakage across set boundaries)
    temporal_cols = BASIC_COLS + ["acc_r", "gyr_r"]
    parts = []
    for s in df_sq["set"].unique():
        subset = df_sq[df_sq["set"] == s].copy()
        subset = add_temporal_features(subset, temporal_cols, TEMPORAL_WINDOW)
        parts.append(subset)
    df_temp = pd.concat(parts).sort_index()
    df_temp = df_temp.dropna(subset=[c for c in df_temp.columns if "_temp_" in c])

    feature_columns = (
        BASIC_COLS
        + ["acc_r", "gyr_r", "pca_1", "pca_2", "pca_3"]
        + [f"{c}_temp_mean_ws_{TEMPORAL_WINDOW}" for c in temporal_cols]
        + [f"{c}_temp_std_ws_{TEMPORAL_WINDOW}" for c in temporal_cols]
    )

    return df_temp, feature_columns, pca_model, pca_stats


def main():
    print("Loading data...")
    df = pd.read_pickle("../data/interim/02_outliers_removed_chauvenet.pkl")

    print("Building features...")
    df_feat, feature_columns, pca_model, pca_stats = build_training_features(df)
    print(f"Feature frame shape: {df_feat.shape}, {len(feature_columns)} features")

    # --- Held-out-participant evaluation (mirrors train_model.py's approach) ---
    held_out_participant = "A"
    train_mask = df_feat["participant"] != held_out_participant
    test_mask = df_feat["participant"] == held_out_participant

    X_train = df_feat.loc[train_mask, feature_columns]
    y_train = df_feat.loc[train_mask, "label"]
    X_test = df_feat.loc[test_mask, feature_columns]
    y_test = df_feat.loc[test_mask, "label"]

    print(f"Train rows: {len(X_train)}, Test rows (held-out participant '{held_out_participant}'): {len(X_test)}")

    print("Grid-searching Random Forest hyperparameters...")
    tuned_parameters = [
        {
            "min_samples_leaf": [2, 10, 50],
            "n_estimators": [50, 100],
            "criterion": ["gini", "entropy"],
        }
    ]
    grid = GridSearchCV(
        RandomForestClassifier(random_state=0),
        tuned_parameters,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    print("Best params:", grid.best_params_)
    best_rf = grid.best_estimator_

    y_pred = best_rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nHeld-out participant accuracy: {acc:.3f}\n")
    print(classification_report(y_test, y_pred))

    # --- Refit on ALL data for the deployed model ---
    print("Refitting final model on all available data...")
    X_all = df_feat[feature_columns]
    y_all = df_feat["label"]
    final_model = RandomForestClassifier(random_state=0, **grid.best_params_)
    final_model.fit(X_all, y_all)

    artifact = {
        "model": final_model,
        "feature_columns": feature_columns,
        "pca_model": pca_model,
        "pca_stats": pca_stats,
        "held_out_accuracy": acc,
        "classes": list(final_model.classes_),
    }
    joblib.dump(artifact, "../data/processed/model_artifact.joblib")
    print(f"\nSaved artifact to {"../data/processed/model_artifact.joblib"}")


if __name__ == "__main__":
    main()