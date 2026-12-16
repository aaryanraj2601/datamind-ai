"""Leak-free machine learning pipeline: task detection, baseline comparison, and inference."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

_ID_NAME_PATTERN = re.compile(r"(^id$|_id$|^uuid$|^guid$|_key$|_code$|^index$)", re.IGNORECASE)


def detect_id_columns(df: pd.DataFrame, target_col: str | None = None) -> list[str]:
    """Identify ID-like columns that should be excluded from ML features."""
    n_rows = len(df)
    if n_rows == 0:
        return []

    id_cols: list[str] = []
    for col in df.columns:
        if col == target_col:
            continue
        series = df[col]
        non_null = series.dropna()
        if non_null.empty:
            continue

        unique_ratio = non_null.nunique() / max(len(non_null), 1)
        if _ID_NAME_PATTERN.search(str(col).strip()) and unique_ratio >= 0.8:
            id_cols.append(col)
            continue

        # High-cardinality unique string/int identifiers
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            if n_rows >= 15 and unique_ratio >= 0.95:
                id_cols.append(col)
        elif pd.api.types.is_integer_dtype(series):
            if n_rows >= 15 and unique_ratio == 1.0 and series.is_monotonic_increasing:
                id_cols.append(col)

    return id_cols


def detect_task_type(target: pd.Series) -> str:
    """Auto-detect 'classification' or 'regression' from the target series."""
    non_null = target.dropna()
    if non_null.empty:
        raise ValueError("Target column has no non-missing values.")
    if non_null.nunique() < 2:
        raise ValueError("Target column must have at least 2 distinct values.")

    if pd.api.types.is_bool_dtype(non_null) or not pd.api.types.is_numeric_dtype(non_null):
        return "classification"

    n_unique = non_null.nunique()
    is_integer_like = bool(np.all(np.isclose(non_null.to_numpy(dtype=float) % 1, 0)))
    if is_integer_like and n_unique <= min(10, max(2, len(non_null) // 4)):
        return "classification"
    return "regression"


def _expand_datetime_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministically expand datetime columns into numeric year/month/day/dayofweek."""
    out = df.copy()
    for col in list(out.columns):
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            dt = out[col]
            out[f"{col}_year"] = dt.dt.year
            out[f"{col}_month"] = dt.dt.month
            out[f"{col}_day"] = dt.dt.day
            out[f"{col}_dayofweek"] = dt.dt.dayofweek
            out = out.drop(columns=[col])
    return out


def _build_preprocessor(X_train: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    """Create a ColumnTransformer that fits imputers/encoders strictly on training data."""
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    transformers = []
    if num_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, num_cols))

    if cat_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    if not transformers:
        raise ValueError("No usable feature columns remain after dropping IDs and target.")

    return ColumnTransformer(transformers=transformers, remainder="drop"), num_cols, cat_cols


def _extract_feature_importance(
    pipeline: Pipeline,
    num_cols: list[str],
    cat_cols: list[str],
) -> pd.DataFrame:
    """Aggregate transformed feature importances back to original input feature names."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    if hasattr(model, "feature_importances_"):
        raw_imp = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        raw_imp = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])

    feature_names = preprocessor.get_feature_names_out()
    aggregated: dict[str, float] = {}
    for name, val in zip(feature_names, raw_imp):
        if name.startswith("num__"):
            orig = name[len("num__") :]
        elif name.startswith("cat__"):
            rest = name[len("cat__") :]
            orig = next((c for c in cat_cols if rest.startswith(f"{c}_")), rest)
        else:
            orig = name
        aggregated[orig] = aggregated.get(orig, 0.0) + float(val)

    imp_df = pd.DataFrame(
        [{"Feature": k, "Importance": v} for k, v in aggregated.items()]
    ).sort_values("Importance", ascending=False)

    total = imp_df["Importance"].sum()
    if total > 0:
        imp_df["Importance (%)"] = (imp_df["Importance"] / total * 100).round(2)
    else:
        imp_df["Importance (%)"] = 0.0
    return imp_df.reset_index(drop=True)


def train_and_evaluate(
    df: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train a baseline and 2 models with leak-free preprocessing on train split only."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    work_df = df.dropna(subset=[target_col]).copy()
    if len(work_df) < 10:
        raise ValueError(
            f"At least 10 non-missing target rows are required for training (found {len(work_df)})."
        )

    dropped_ids = detect_id_columns(work_df, target_col=target_col)
    feature_cols = [c for c in work_df.columns if c != target_col and c not in dropped_ids]
    if not feature_cols:
        raise ValueError("No feature columns remain after removing target and ID-like columns.")

    y_raw = work_df[target_col]
    task_type = detect_task_type(y_raw)

    X_raw = work_df[feature_cols].copy()
    # Drop columns that are 100% missing
    all_missing = [c for c in X_raw.columns if X_raw[c].isna().all()]
    if all_missing:
        X_raw = X_raw.drop(columns=all_missing)

    X = _expand_datetime_features(X_raw)
    if X.shape[1] == 0:
        raise ValueError("No usable features available for modeling.")

    label_encoder: LabelEncoder | None = None
    if task_type == "classification":
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y_raw.astype(str))
        class_counts = pd.Series(y).value_counts()
        stratify = y if int(class_counts.min()) >= 2 else None
    else:
        y = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)
        valid_mask = ~np.isnan(y)
        X = X.loc[valid_mask]
        y = y[valid_mask]
        stratify = None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    if task_type == "regression":
        candidates = {
            "Baseline (Mean)": DummyRegressor(strategy="mean"),
            "Ridge Regression": Ridge(alpha=1.0),
            "Random Forest Regressor": RandomForestRegressor(
                n_estimators=100, random_state=random_state, n_jobs=-1
            ),
        }
        primary_metric = "R²"
    else:
        candidates = {
            "Baseline (Most Frequent)": DummyClassifier(strategy="most_frequent"),
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
            "Random Forest Classifier": RandomForestClassifier(
                n_estimators=100, random_state=random_state, n_jobs=-1
            ),
        }
        primary_metric = "F1 (Weighted)"

    results_rows: list[dict[str, Any]] = []
    pipelines: dict[str, Pipeline] = {}
    last_num_cols: list[str] = []
    last_cat_cols: list[str] = []

    for model_name, estimator in candidates.items():
        preprocessor, num_cols, cat_cols = _build_preprocessor(X_train)
        last_num_cols, last_cat_cols = num_cols, cat_cols
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        pipelines[model_name] = pipe

        if task_type == "regression":
            results_rows.append(
                {
                    "Model": model_name,
                    "R²": round(float(r2_score(y_test, preds)), 4),
                    "MAE": round(float(mean_absolute_error(y_test, preds)), 4),
                    "RMSE": round(float(root_mean_squared_error(y_test, preds)), 4),
                }
            )
        else:
            results_rows.append(
                {
                    "Model": model_name,
                    "Accuracy": round(float(accuracy_score(y_test, preds)), 4),
                    "F1 (Weighted)": round(float(f1_score(y_test, preds, average="weighted", zero_division=0)), 4),
                    "Precision": round(float(precision_score(y_test, preds, average="weighted", zero_division=0)), 4),
                    "Recall": round(float(recall_score(y_test, preds, average="weighted", zero_division=0)), 4),
                }
            )

    metrics_df = pd.DataFrame(results_rows)
    non_baseline = metrics_df[~metrics_df["Model"].str.startswith("Baseline")]
    best_model_name = str(
        non_baseline.sort_values(primary_metric, ascending=False).iloc[0]["Model"]
    )
    best_pipeline = pipelines[best_model_name]
    feature_importance = _extract_feature_importance(best_pipeline, last_num_cols, last_cat_cols)

    return {
        "task_type": task_type,
        "target_col": target_col,
        "dropped_id_cols": dropped_ids,
        "feature_cols": [c for c in X_raw.columns],
        "expanded_feature_cols": X.columns.tolist(),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "metrics_df": metrics_df,
        "primary_metric": primary_metric,
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "pipelines": pipelines,
        "label_encoder": label_encoder,
        "feature_importance": feature_importance,
    }


def predict_single(
    model_bundle: dict[str, Any],
    input_values: dict[str, Any],
) -> dict[str, Any]:
    """Run inference on a single user-provided record using the trained best pipeline."""
    raw_df = pd.DataFrame([input_values])
    # Convert any datetime-like columns that were expanded during training
    for col in raw_df.columns:
        if any(c.startswith(f"{col}_year") for c in model_bundle["expanded_feature_cols"]):
            raw_df[col] = pd.to_datetime(raw_df[col], errors="coerce")

    expanded = _expand_datetime_features(raw_df)
    for col in model_bundle["expanded_feature_cols"]:
        if col not in expanded.columns:
            expanded[col] = np.nan
    expanded = expanded[model_bundle["expanded_feature_cols"]]

    pipeline: Pipeline = model_bundle["best_pipeline"]
    pred = pipeline.predict(expanded)[0]

    result: dict[str, Any] = {"prediction": pred}
    if model_bundle["task_type"] == "classification" and model_bundle["label_encoder"] is not None:
        le: LabelEncoder = model_bundle["label_encoder"]
        result["prediction"] = le.inverse_transform([int(pred)])[0]
        if hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba(expanded)[0]
            result["probabilities"] = {
                str(cls): round(float(p), 4) for cls, p in zip(le.classes_, probs)
            }
    else:
        result["prediction"] = round(float(pred), 4)

    return result
