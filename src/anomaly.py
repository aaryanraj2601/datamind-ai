"""Anomaly detection using Isolation Forest with explainable row-level reasons."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.ml import detect_id_columns


def detect_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.05,
    feature_cols: list[str] | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Flag anomalous rows using Isolation Forest and explain which features drove each flag."""
    if len(df) < 5:
        raise ValueError("At least 5 rows are required for anomaly detection.")
    if not (0.005 <= contamination <= 0.5):
        raise ValueError("Contamination sensitivity must be between 0.005 and 0.50.")

    if feature_cols is None:
        id_cols = set(detect_id_columns(df))
        feature_cols = [
            c
            for c in df.select_dtypes(include=[np.number]).columns
            if c not in id_cols and not df[c].isna().all()
        ]
    else:
        feature_cols = [
            c
            for c in feature_cols
            if c in df.columns
            and pd.api.types.is_numeric_dtype(df[c])
            and not df[c].isna().all()
        ]

    if not feature_cols:
        raise ValueError(
            "No usable numeric columns found for anomaly detection."
        )

    X = df[feature_cols].copy()
    pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "iso",
                IsolationForest(
                    contamination=contamination,
                    random_state=random_state,
                    n_estimators=150,
                ),
            ),
        ]
    )

    pipe.fit(X)
    iso: IsolationForest = pipe.named_steps["iso"]
    scaler: StandardScaler = pipe.named_steps["scaler"]
    imputer: SimpleImputer = pipe.named_steps["imputer"]

    X_imp = imputer.transform(X)
    X_scaled = scaler.transform(X_imp)

    preds = iso.predict(X_scaled)  # -1 = anomaly, 1 = normal
    scores = -iso.decision_function(X_scaled)  # higher = more anomalous

    means = np.nanmean(X_imp, axis=0)
    is_anomaly = preds == -1

    reasons: list[str] = []
    for idx, flagged in enumerate(is_anomaly):
        if not flagged:
            reasons.append("Normal")
            continue
        z_vals = X_scaled[idx]
        abs_z = np.abs(z_vals)
        top_indices = np.argsort(abs_z)[::-1][:2]
        parts: list[str] = []
        for col_idx in top_indices:
            if abs_z[col_idx] >= 1.5:
                direction = "above" if z_vals[col_idx] > 0 else "below"
                col_name = feature_cols[col_idx]
                parts.append(
                    f"{col_name} is {abs_z[col_idx]:.1f} SD {direction} mean "
                    f"({X_imp[idx, col_idx]:.2f} vs {means[col_idx]:.2f})"
                )
        reasons.append("; ".join(parts) if parts else "Unusual multi-feature combination")

    result_df = df.copy()
    result_df["Is_Anomaly"] = is_anomaly
    result_df["Anomaly_Score"] = np.round(scores, 4)
    result_df["Anomaly_Reason"] = reasons

    flagged_df = result_df[result_df["Is_Anomaly"]].sort_values(
        "Anomaly_Score", ascending=False
    )

    return {
        "full_df": result_df,
        "flagged_df": flagged_df,
        "n_anomalies": int(is_anomaly.sum()),
        "n_total": int(len(df)),
        "anomaly_pct": round(float(is_anomaly.mean() * 100), 2),
        "features_used": feature_cols,
    }
