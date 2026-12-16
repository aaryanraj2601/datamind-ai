"""Rule-based smart insights derived strictly from calculated dataset statistics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def generate_insights(
    df: pd.DataFrame,
    anomaly_result: dict[str, Any] | None = None,
    ml_result: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Generate deterministic, rule-based insights and recommendations from calculated metrics."""
    insights: list[dict[str, str]] = []
    n_rows, n_cols = df.shape
    total_cells = max(n_rows * n_cols, 1)

    # 1. Missingness check
    missing_cells = int(df.isna().sum().sum())
    missing_pct = (missing_cells / total_cells) * 100
    if missing_cells > 0:
        col_missing = df.isna().mean().sort_values(ascending=False)
        worst_col = str(col_missing.index[0])
        worst_pct = float(col_missing.iloc[0] * 100)
        insights.append(
            {
                "category": "Data Quality",
                "severity": "warning" if missing_pct >= 5 else "info",
                "finding": (
                    f"Dataset has {missing_cells:,} missing cells ({missing_pct:.2f}% of all cells). "
                    f"'{worst_col}' has the highest missing rate at {worst_pct:.1f}%."
                ),
                "recommendation": (
                    "Use the Data Cleaning page to impute missing values (median for skewed numeric columns, "
                    "mode/Unknown for categories) or drop columns with excessive missingness."
                ),
            }
        )
    else:
        insights.append(
            {
                "category": "Data Quality",
                "severity": "success",
                "finding": f"Zero missing values detected across all {n_rows:,} rows and {n_cols} columns.",
                "recommendation": "No imputation is required; proceed directly to Analysis or Prediction.",
            }
        )

    # 2. Duplicates check
    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        dup_pct = (dup_count / max(n_rows, 1)) * 100
        insights.append(
            {
                "category": "Data Quality",
                "severity": "warning",
                "finding": f"Found {dup_count:,} exact duplicate rows ({dup_pct:.2f}% of rows).",
                "recommendation": "Remove duplicate rows in Data Cleaning to avoid biasing statistics and train/test splits.",
            }
        )

    # 3. Constant columns
    constant_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if constant_cols:
        insights.append(
            {
                "category": "Data Quality",
                "severity": "warning",
                "finding": f"{len(constant_cols)} column(s) carry zero variance: {', '.join(constant_cols[:5])}.",
                "recommendation": "Exclude constant columns from modeling and anomaly detection as they add no predictive signal.",
            }
        )

    # 4. Skewness in numeric columns
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    skewed: list[tuple[str, float]] = []
    for col in num_cols:
        s = df[col].dropna()
        if len(s) >= 8 and s.std() > 0:
            sk = float(s.skew())
            if abs(sk) >= 1.0:
                skewed.append((col, sk))
    if skewed:
        skewed.sort(key=lambda x: abs(x[1]), reverse=True)
        top_col, top_skew = skewed[0]
        insights.append(
            {
                "category": "Distributions",
                "severity": "info",
                "finding": (
                    f"{len(skewed)} numeric column(s) are strongly skewed (|skew| >= 1.0); "
                    f"'{top_col}' has skewness {top_skew:.2f}."
                ),
                "recommendation": (
                    "Prefer median over mean when imputing skewed columns, and inspect outliers on the Anomaly Detection page."
                ),
            }
        )

    # 5. Strong correlations
    if len(num_cols) >= 2:
        corr = df[num_cols].corr(numeric_only=True)
        best_pair: tuple[str, str, float] | None = None
        for i, c1 in enumerate(corr.columns):
            for j in range(i + 1, len(corr.columns)):
                c2 = corr.columns[j]
                val = corr.iloc[i, j]
                if pd.notna(val) and abs(val) >= 0.7:
                    if best_pair is None or abs(val) > abs(best_pair[2]):
                        best_pair = (str(c1), str(c2), float(val))
        if best_pair is not None:
            c1, c2, r_val = best_pair
            direction = "positive" if r_val > 0 else "negative"
            insights.append(
                {
                    "category": "Correlations",
                    "severity": "info",
                    "finding": f"Strong {direction} linear correlation between '{c1}' and '{c2}' (r = {r_val:.3f}).",
                    "recommendation": (
                        "Verify whether one feature is a direct proxy or leakage source before using it to predict the other."
                    ),
                }
            )

    # 6. Dominant categories
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    for col in cat_cols:
        vc = df[col].dropna().value_counts(normalize=True)
        if not vc.empty and float(vc.iloc[0]) >= 0.75 and len(vc) > 1:
            insights.append(
                {
                    "category": "Distributions",
                    "severity": "info",
                    "finding": (
                        f"Category '{vc.index[0]}' dominates column '{col}' at {float(vc.iloc[0]) * 100:.1f}% of rows."
                    ),
                    "recommendation": (
                        "If predicting this column, monitor weighted F1 and class-level performance rather than accuracy alone."
                    ),
                }
            )
            break

    # 7. Anomaly detection summary
    if anomaly_result is not None:
        n_anom = anomaly_result["n_anomalies"]
        pct = anomaly_result["anomaly_pct"]
        insights.append(
            {
                "category": "Anomalies",
                "severity": "warning" if n_anom > 0 else "success",
                "finding": (
                    f"Isolation Forest flagged {n_anom} anomalous row(s) ({pct:.2f}% of {anomaly_result['n_total']:,} rows)."
                ),
                "recommendation": (
                    "Review flagged rows and their driver reasons in Anomaly Detection to separate data-entry errors from true edge cases."
                ),
            }
        )

    # 8. ML model lift over baseline
    if ml_result is not None:
        mdf: pd.DataFrame = ml_result["metrics_df"]
        metric = ml_result["primary_metric"]
        best_name = ml_result["best_model_name"]
        base_score = float(mdf[mdf["Model"].str.startswith("Baseline")][metric].iloc[0])
        best_score = float(mdf[mdf["Model"] == best_name][metric].iloc[0])
        lift = best_score - base_score
        insights.append(
            {
                "category": "Modeling",
                "severity": "success" if lift > 0.05 else "warning",
                "finding": (
                    f"Best model '{best_name}' achieved {metric} = {best_score:.4f} on the test split "
                    f"vs baseline {base_score:.4f} (lift: {lift:+.4f})."
                ),
                "recommendation": (
                    "Inspect top feature importances and verify no target leakage"
                    if lift > 0.05
                    else "Model lift over baseline is small; consider collecting stronger features or tuning data cleaning."
                ),
            }
        )

    return insights
