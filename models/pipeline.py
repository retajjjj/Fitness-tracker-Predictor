"""
Barbell exercise recognition + rep counting pipeline.

This module adapts the original notebook-style scripts
(build_features.py, remove_outliers.py, count_repetitions.py,
DataTransformation.py, TemporalAbstraction.py) into a single,
inference-ready pipeline that can go from a raw uploaded CSV
(accelerometer + gyroscope) to a predicted exercise label,
confidence score, and rep count.

To keep live inference fast, the per-timestamp Fourier ("frequency")
features from the original build_features.py are intentionally
excluded from the deployed model (they use a slow nested Python loop
over every row and are not practical for a live web request). The
deployed model instead uses: raw axes, vector magnitudes (acc_r/gyr_r),
PCA components, and rolling temporal (mean/std) features. In local
back-testing this retains the large majority of the accuracy of the
full feature set at a fraction of the compute cost.
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, argrelextrema

# ----------------------------------------------------------------------
# Constants (must match training — see train_deploy_model.py)
# ----------------------------------------------------------------------
SAMPLING_MS = 200          # data is expected resampled to 200ms (5 Hz)
FS = 1000 / SAMPLING_MS    # 5 Hz
LOWPASS_CUTOFF = 1.3
LOWPASS_ORDER = 5
TEMPORAL_WINDOW = 5        # rolling window (in samples) for temporal features

BASIC_COLS = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
REQUIRED_INPUT_COLS = BASIC_COLS  # columns the uploaded CSV must contain

# Rep-counting parameters per exercise label (from count_repetitions.py)
REP_PARAMS = {
    "bench": {"cutoff": 0.4, "column": "acc_r"},
    "squat": {"cutoff": 0.35, "column": "acc_r"},
    "row": {"cutoff": 0.65, "column": "gyr_x"},
    "ohp": {"cutoff": 0.35, "column": "acc_r"},
    "dead": {"cutoff": 0.4, "column": "acc_r"},
}
REP_FS = 5  # sampling frequency used for the rep-counting low-pass filter


def low_pass_filter(series: pd.Series, sampling_frequency: float, cutoff_frequency: float, order: int = 5) -> np.ndarray:
    nyq = 0.5 * sampling_frequency
    cut = cutoff_frequency / nyq
    b, a = butter(order, cut, btype="low", output="ba", analog=False)

    n = len(series)
    default_padlen = 3 * max(len(a), len(b))

    if n <= default_padlen:
        # scipy's filtfilt requires len(x) > padlen. For short uploads,
        # shrink padlen to fit rather than raising scipy's cryptic error.
        min_usable = max(len(a), len(b)) + 1  # smallest padlen filtfilt allows
        if n <= min_usable:
            raise ValueError(
                f"Not enough data points ({n} rows) to apply the low-pass filter. "
                f"Please upload at least {default_padlen + 1} rows "
                f"(~{round((default_padlen + 1) * SAMPLING_MS / 1000, 1)}s of data at 5Hz) "
                "for reliable results."
            )
        safe_padlen = n - 1
        return filtfilt(b, a, series, padlen=safe_padlen)

    return filtfilt(b, a, series)


def add_vector_magnitudes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["acc_r"] = np.sqrt(df["acc_x"] ** 2 + df["acc_y"] ** 2 + df["acc_z"] ** 2)
    df["gyr_r"] = np.sqrt(df["gyr_x"] ** 2 + df["gyr_y"] ** 2 + df["gyr_z"] ** 2)
    return df


def apply_lowpass(df: pd.DataFrame, cols) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        df[col] = low_pass_filter(df[col], FS, LOWPASS_CUTOFF, LOWPASS_ORDER)
    return df


def apply_pca(df: pd.DataFrame, cols, pca_stats: dict, pca_model) -> pd.DataFrame:
    """Normalize using saved training-set stats, then project with the saved PCA model."""
    df = df.copy()
    norm = pd.DataFrame(index=df.index)
    for col in cols:
        mean = pca_stats[col]["mean"]
        rng = pca_stats[col]["range"]
        norm[col] = (df[col] - mean) / rng if rng != 0 else 0.0
    comps = pca_model.transform(norm[cols])
    for i in range(comps.shape[1]):
        df[f"pca_{i+1}"] = comps[:, i]
    return df


def add_temporal_features(df: pd.DataFrame, cols, window_size: int = TEMPORAL_WINDOW) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        df[f"{col}_temp_mean_ws_{window_size}"] = df[col].rolling(window_size).mean()
        df[f"{col}_temp_std_ws_{window_size}"] = df[col].rolling(window_size).std()
    return df


def build_feature_frame(raw_df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    """
    Full inference feature-engineering pipeline. `raw_df` must contain
    BASIC_COLS, indexed (ideally) by a datetime index at ~200ms spacing.
    Returns a dataframe with all model feature columns, one row per
    timestamp (rows in the initial warm-up window will be dropped).
    """
    df = raw_df.copy()

    for col in BASIC_COLS:
        df[col] = df[col].interpolate().bfill().ffill()

    df_lp = apply_lowpass(df, BASIC_COLS)

    df_pca = apply_pca(df_lp, BASIC_COLS, artifact["pca_stats"], artifact["pca_model"])

    df_sq = add_vector_magnitudes(df_pca)

    temporal_cols = BASIC_COLS + ["acc_r", "gyr_r"]
    df_temp = add_temporal_features(df_sq, temporal_cols, TEMPORAL_WINDOW)

    df_temp = df_temp.dropna(subset=[c for c in df_temp.columns if "_temp_" in c])
    return df_temp


def predict_exercise(raw_df: pd.DataFrame, artifact: dict):
    """
    Returns (label, confidence, per_class_probabilities_dict, n_rows_used)
    """
    feats = build_feature_frame(raw_df, artifact)
    if feats.empty:
        raise ValueError(
            f"Not enough rows after feature warm-up (need > {TEMPORAL_WINDOW} rows of clean data)."
        )

    feature_cols = artifact["feature_columns"]
    missing = [c for c in feature_cols if c not in feats.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing}")

    X = feats[feature_cols]
    model = artifact["model"]
    proba = model.predict_proba(X)
    classes = model.classes_

    mean_proba = proba.mean(axis=0)
    top_idx = int(np.argmax(mean_proba))
    label = classes[top_idx]
    confidence = float(mean_proba[top_idx])
    proba_dict = {cls: float(p) for cls, p in zip(classes, mean_proba)}
    return label, confidence, proba_dict, len(feats)


def count_reps(raw_df: pd.DataFrame, label: str) -> int:
    """Count repetitions for a given predicted exercise label using the
    peak-counting approach from count_repetitions.py."""
    if label not in REP_PARAMS:
        # "rest" or unknown labels have no reps
        return 0

    df = raw_df.copy()
    df = add_vector_magnitudes(df.interpolate().bfill().ffill())

    params = REP_PARAMS[label]
    column = params["column"]
    cutoff = params["cutoff"]

    filtered = low_pass_filter(df[column], REP_FS, cutoff, order=10)
    peaks_idx = argrelextrema(filtered, comparator=np.greater)[0]
    return int(len(peaks_idx))