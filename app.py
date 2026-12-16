"""DataMind AI – Smart Data Intelligence & Prediction Platform."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.anomaly import detect_anomalies
from src.data import (
    MAX_FILE_SIZE_MB,
    assess_dataset_health,
    clean_dataset,
    get_dataset_summary,
    get_excel_sheets,
    load_dataset,
    load_sample_dataset,
)
from src.insights import generate_insights
from src.ml import predict_single, train_and_evaluate

st.set_page_config(
    page_title="DataMind AI – Make Data Think",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, static metric-card styling (no animations)
st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PAGES = [
    "Home",
    "Data Upload",
    "Data Cleaning",
    "Data Analysis",
    "Prediction",
    "Anomaly Detection",
    "Smart Insights",
    "About Project",
]


def _init_session_state() -> None:
    defaults = {
        "df": None,
        "raw_df": None,
        "dataset_name": None,
        "upload_token": None,
        "cleaning_report": None,
        "ml_result": None,
        "anomaly_result": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _set_active_dataset(df: pd.DataFrame, name: str, token: str) -> None:
    """Store a newly loaded dataset and reset downstream model/analysis state."""
    st.session_state["df"] = df
    st.session_state["raw_df"] = df.copy()
    st.session_state["dataset_name"] = name
    st.session_state["upload_token"] = token
    st.session_state["cleaning_report"] = None
    st.session_state["ml_result"] = None
    st.session_state["anomaly_result"] = None


@st.cache_data(show_spinner=False)
def _cached_sample() -> pd.DataFrame:
    return load_sample_dataset()


@st.cache_data(show_spinner=False)
def _cached_summary(df: pd.DataFrame) -> dict:
    return get_dataset_summary(df)


@st.cache_data(show_spinner=False)
def _cached_corr(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    return df[list(cols)].corr(numeric_only=True)


def _require_data() -> pd.DataFrame | None:
    df = st.session_state.get("df")
    if df is None:
        st.info("No dataset is currently loaded. Go to **Data Upload** to upload a CSV/Excel file or load the sample dataset.")
        return None
    return df


def _render_sidebar() -> str:
    with st.sidebar:
        st.title("DataMind AI")
        st.caption("Make Data Think")
        st.divider()
        page = st.radio("Navigation", PAGES, key="nav_page")
        st.divider()
        df = st.session_state.get("df")
        if df is not None:
            st.success(f"Loaded: **{st.session_state['dataset_name']}**")
            st.caption(f"{df.shape[0]:,} rows × {df.shape[1]} columns")
        else:
            st.caption("No dataset loaded yet.")
    return page


def render_home() -> None:
    st.title("DataMind AI – Smart Data Intelligence & Prediction Platform")
    st.subheader("Make Data Think")
    st.write(
        "Upload any valid tabular CSV or Excel file and run a complete, leak-free analytics "
        "workflow—from validation and cleaning to visual exploration, machine learning, anomaly "
        "detection, and rule-based insights."
    )

    st.markdown(
        "**Pipeline:** `Upload` → `Validate` → `Clean` → `Analyze` → `Predict` → `Detect anomalies` → `Insights` → `Download`"
    )

    df = st.session_state.get("df")
    if df is None:
        st.info("Get started on **Data Upload** or load the bundled sample dataset below.")
        if st.button("Load Sample Dataset", type="primary"):
            try:
                sample_df = _cached_sample()
                _set_active_dataset(sample_df, "sample.csv", "sample")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not load sample dataset: {exc}")
        return

    summary = _cached_summary(df)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{summary['rows']:,}")
    c2.metric("Columns", f"{summary['columns']:,}")
    c3.metric("Missing Cells", f"{summary['missing_cells']:,}", f"{summary['missing_pct']}%")
    c4.metric("Duplicates", f"{summary['duplicate_rows']:,}")
    c5.metric("Memory", f"{summary['memory_kb']:.1f} KB")

    health = assess_dataset_health(df)
    if health["is_single_column"]:
        st.warning("This dataset has only 1 column. Multi-column analysis and prediction require at least 2 columns.")
    if health["is_too_small"]:
        st.warning("This dataset has fewer than 10 rows. Machine learning requires at least 10 rows.")
    if health["all_missing_cols"]:
        st.warning(f"All-missing column(s) detected: {', '.join(health['all_missing_cols'])}")

    st.subheader("Active Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)


def render_upload() -> None:
    st.title("Data Upload")
    st.write(f"Upload a `.csv` or `.xlsx` file (max {MAX_FILE_SIZE_MB} MB), or load the built-in sample dataset.")

    col_up, col_sample = st.columns([3, 1])
    with col_sample:
        st.write("")
        st.write("")
        if st.button("Use Sample Data", use_container_width=True):
            try:
                sample_df = _cached_sample()
                _set_active_dataset(sample_df, "sample.csv", f"sample_{pd.Timestamp.now().value}")
                st.success("Loaded `data/sample.csv`.")
            except Exception as exc:
                st.error(f"Failed to load sample dataset: {exc}")

    with col_up:
        uploaded = st.file_uploader(
            "Choose a CSV or Excel file",
            type=["csv", "xlsx", "xlsm", "xls"],
            help=f"Maximum supported file size is {MAX_FILE_SIZE_MB} MB.",
        )

    if uploaded is not None:
        file_bytes = uploaded.getvalue()
        selected_sheet: str | None = None
        ext = uploaded.name.rsplit(".", 1)[-1].lower() if "." in uploaded.name else ""

        if ext in {"xlsx", "xlsm", "xls"}:
            try:
                sheets = get_excel_sheets(file_bytes)
                selected_sheet = st.selectbox("Select Excel Sheet", sheets, key="excel_sheet_select")
            except ValueError as exc:
                st.error(str(exc))
                return

        token = f"{uploaded.name}:{len(file_bytes)}:{selected_sheet}"
        if st.session_state.get("upload_token") != token:
            try:
                loaded_df = load_dataset(file_bytes, uploaded.name, sheet_name=selected_sheet)
                display_name = f"{uploaded.name} ({selected_sheet})" if selected_sheet else uploaded.name
                _set_active_dataset(loaded_df, display_name, token)
                st.success(f"Loaded **{display_name}** successfully.")
            except ValueError as exc:
                st.error(str(exc))
                return
            except Exception as exc:
                st.error(f"Unexpected error reading file: {exc}")
                return

    df = st.session_state.get("df")
    if df is None:
        return

    summary = _cached_summary(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{summary['rows']:,}")
    c2.metric("Columns", f"{summary['columns']:,}")
    c3.metric("Missing Cells", f"{summary['missing_cells']:,}")
    c4.metric("Memory Size", f"{summary['memory_kb']:.1f} KB")

    st.subheader("Data Preview (First 20 Rows)")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Column Types & Completeness")
    st.dataframe(summary["profile_df"], use_container_width=True, hide_index=True)


def render_cleaning() -> None:
    st.title("Data Cleaning")
    df = _require_data()
    if df is None:
        return

    st.write("Configure how missing values, duplicates, and inferred column types should be handled.")

    c1, c2 = st.columns(2)
    with c1:
        num_strategy = st.selectbox(
            "Numeric Missing Values",
            ["median", "mean", "zero", "custom", "drop_rows", "none"],
            index=0,
        )
        custom_num = 0.0
        if num_strategy == "custom":
            custom_num = st.number_input("Custom numeric fill value", value=0.0)

        drop_dups = st.checkbox("Remove duplicate rows", value=True)

    with c2:
        cat_strategy = st.selectbox(
            "Categorical / Text Missing Values",
            ["mode", "unknown", "custom", "drop_rows", "none"],
            index=0,
        )
        custom_cat = "Unknown"
        if cat_strategy == "custom":
            custom_cat = st.text_input("Custom text fill value", value="Unknown")

        convert_types = st.checkbox("Auto-convert numeric/date text columns", value=True)

    if st.button("Apply Cleaning", type="primary"):
        try:
            cleaned_df, report = clean_dataset(
                df,
                drop_duplicates=drop_dups,
                numeric_strategy=num_strategy,
                categorical_strategy=cat_strategy,
                custom_numeric_value=float(custom_num),
                custom_categorical_value=custom_cat,
                convert_types=convert_types,
            )
            if cleaned_df.empty:
                st.warning("Cleaning would leave 0 rows. Try imputation instead of dropping rows.")
            else:
                st.session_state["df"] = cleaned_df
                st.session_state["cleaning_report"] = report
                st.session_state["ml_result"] = None
                st.session_state["anomaly_result"] = None
                st.success("Cleaning applied to the active dataset.")
        except Exception as exc:
            st.error(f"Cleaning failed: {exc}")

    report = st.session_state.get("cleaning_report")
    if report:
        st.subheader("Before vs. After Comparison")
        before = report["before"]
        after = report["after"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rows", f"{after['rows']:,}", delta=after["rows"] - before["rows"])
        m2.metric("Columns", f"{after['columns']:,}", delta=after["columns"] - before["columns"])
        m3.metric(
            "Missing Cells",
            f"{after['missing_cells']:,}",
            delta=after["missing_cells"] - before["missing_cells"],
            delta_color="inverse",
        )
        m4.metric(
            "Duplicates",
            f"{after['duplicate_rows']:,}",
            delta=after["duplicate_rows"] - before["duplicate_rows"],
            delta_color="inverse",
        )

        if report["dtype_changes"]:
            st.info("Converted column types: " + ", ".join(report["dtype_changes"]))
        if report["dropped_all_missing_cols"]:
            st.info("Dropped 100%-missing columns: " + ", ".join(report["dropped_all_missing_cols"]))

    active_df = st.session_state["df"]
    st.subheader("Current Dataset Preview")
    st.dataframe(active_df.head(15), use_container_width=True)

    csv_bytes = active_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Cleaned CSV",
        data=csv_bytes,
        file_name="cleaned_data.csv",
        mime="text/csv",
    )


def render_analysis() -> None:
    st.title("Data Analysis")
    df = _require_data()
    if df is None:
        return

    summary = _cached_summary(df)
    num_cols = summary["numeric_columns"]
    cat_cols = summary["categorical_columns"]

    st.subheader("Descriptive Statistics")
    if num_cols:
        stats_rows = []
        for col in num_cols:
            s = df[col].dropna()
            if s.empty:
                continue
            modes = s.mode()
            stats_rows.append(
                {
                    "Column": col,
                    "Mean": round(float(s.mean()), 4),
                    "Median": round(float(s.median()), 4),
                    "Mode": round(float(modes.iloc[0]), 4) if not modes.empty else np.nan,
                    "Min": round(float(s.min()), 4),
                    "Max": round(float(s.max()), 4),
                    "Std Dev": round(float(s.std()), 4) if len(s) > 1 else 0.0,
                }
            )
        if stats_rows:
            st.dataframe(pd.DataFrame(stats_rows), use_container_width=True, hide_index=True)
        else:
            st.info("Numeric columns contain only missing values.")
    else:
        st.info("No numeric columns available for numeric summary statistics.")

    st.subheader("Correlation Heatmap")
    if len(num_cols) >= 2:
        corr = _cached_corr(df, tuple(num_cols))
        fig_corr = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.info("At least 2 numeric columns are needed for a correlation heatmap.")

    st.subheader("Interactive Visual Explorer")
    chart_type = st.selectbox(
        "Select Chart Type",
        ["Histogram", "Scatter", "Box", "Bar", "Trend"],
    )

    if chart_type == "Histogram":
        if not num_cols:
            st.warning("Histogram requires at least one numeric column.")
            return
        col = st.selectbox("Numeric Column", num_cols, key="hist_col")
        bins = st.slider("Bins", 5, 60, 25)
        fig = px.histogram(df, x=col, nbins=bins, title=f"Distribution of {col}")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Scatter":
        if len(num_cols) < 2:
            st.warning("Scatter plot requires at least two numeric columns.")
            return
        x_col = st.selectbox("X Axis", num_cols, index=0, key="scat_x")
        y_col = st.selectbox("Y Axis", num_cols, index=1, key="scat_y")
        color_col = st.selectbox("Color (optional)", ["None"] + cat_cols, key="scat_c")
        fig = px.scatter(
            df,
            x=x_col,
            y=y_col,
            color=None if color_col == "None" else color_col,
            title=f"{y_col} vs {x_col}",
        )
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Box":
        if not num_cols:
            st.warning("Box plot requires at least one numeric column.")
            return
        y_col = st.selectbox("Numeric Column", num_cols, key="box_y")
        x_col = st.selectbox("Group By (optional)", ["None"] + cat_cols, key="box_x")
        fig = px.box(
            df,
            x=None if x_col == "None" else x_col,
            y=y_col,
            title=f"Box Plot of {y_col}",
        )
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Bar":
        if not cat_cols:
            st.warning("Bar chart requires at least one categorical/text column.")
            return
        c_col = st.selectbox("Category Column", cat_cols, key="bar_c")
        top_n = st.slider("Top Categories", 3, 30, 12)
        counts = df[c_col].astype(str).value_counts().head(top_n).reset_index()
        counts.columns = [c_col, "Count"]
        fig = px.bar(counts, x=c_col, y="Count", title=f"Top {c_col} Counts")
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Trend":
        if not num_cols:
            st.warning("Trend chart requires at least one numeric column.")
            return
        date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        candidate_x = date_cols + [c for c in df.columns if c not in date_cols]
        x_col = st.selectbox("Sequence / Date Column", candidate_x, key="trend_x")
        y_col = st.selectbox("Metric Column", num_cols, key="trend_y")
        trend_df = df[[x_col, y_col]].dropna().sort_values(x_col)
        fig = px.line(trend_df, x=x_col, y=y_col, title=f"{y_col} Trend over {x_col}")
        st.plotly_chart(fig, use_container_width=True)


def render_prediction() -> None:
    st.title("Prediction")
    df = _require_data()
    if df is None:
        return

    health = assess_dataset_health(df)
    if health["is_single_column"]:
        st.warning("Prediction requires at least 2 columns (features + target).")
        return
    if health["is_too_small"]:
        st.warning("Prediction requires at least 10 rows.")
        return

    target_col = st.selectbox("Select Target Column", df.columns.tolist(), index=len(df.columns) - 1)
    test_pct = st.slider("Test Split (%)", 10, 40, 20, step=5)

    if st.button("Train & Compare Models", type="primary"):
        with st.spinner("Training baseline and candidate models..."):
            try:
                ml_res = train_and_evaluate(df, target_col=target_col, test_size=test_pct / 100.0)
                st.session_state["ml_result"] = ml_res
            except ValueError as exc:
                st.error(str(exc))
                return
            except Exception as exc:
                st.error(f"Model training failed: {exc}")
                return

    ml_res = st.session_state.get("ml_result")
    if ml_res is None:
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Task Type", ml_res["task_type"].title())
    c2.metric("Best Model", ml_res["best_model_name"])
    c3.metric("Train Rows", f"{ml_res['train_rows']:,}")
    c4.metric("Test Rows", f"{ml_res['test_rows']:,}")

    if ml_res["dropped_id_cols"]:
        st.info("Automatically excluded ID-like column(s): " + ", ".join(ml_res["dropped_id_cols"]))

    st.subheader("Model Comparison (vs. Baseline)")
    st.dataframe(ml_res["metrics_df"], use_container_width=True, hide_index=True)

    imp_df = ml_res["feature_importance"]
    if not imp_df.empty:
        st.subheader(f"Feature Importance ({ml_res['best_model_name']})")
        fig_imp = px.bar(
            imp_df.head(15).sort_values("Importance (%)", ascending=True),
            x="Importance (%)",
            y="Feature",
            orientation="h",
            title="Top Feature Contributions (%)",
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    st.subheader("Predict on New Input")
    with st.form("prediction_form"):
        input_values: dict = {}
        cols = st.columns(2)
        for idx, feat in enumerate(ml_res["feature_cols"]):
            col_ui = cols[idx % 2]
            series = df[feat].dropna()
            if pd.api.types.is_numeric_dtype(df[feat]):
                default_val = float(series.median()) if not series.empty else 0.0
                input_values[feat] = col_ui.number_input(feat, value=default_val)
            elif pd.api.types.is_datetime64_any_dtype(df[feat]):
                default_dt = str(series.iloc[0])[:10] if not series.empty else "2025-01-01"
                input_values[feat] = col_ui.text_input(f"{feat} (YYYY-MM-DD)", value=default_dt)
            else:
                options = sorted(series.astype(str).unique().tolist())[:50]
                if options:
                    input_values[feat] = col_ui.selectbox(feat, options)
                else:
                    input_values[feat] = col_ui.text_input(feat, value="")

        submitted = st.form_submit_button("Predict", type="primary")
        if submitted:
            try:
                pred_out = predict_single(ml_res, input_values)
                st.success(f"Predicted **{ml_res['target_col']}**: `{pred_out['prediction']}`")
                if "probabilities" in pred_out:
                    st.write("Class Probabilities:", pred_out["probabilities"])
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

    with st.expander("Model Limitations & Methodology"):
        st.markdown(
            "- **Leak-free preprocessing**: Imputation, scaling, and one-hot encoding are fit strictly on the training split.\n"
            "- **Sample size & generalization**: Small datasets (< 100 rows) produce higher-variance test metrics.\n"
            "- **No causal claims**: Feature importance reflects statistical association in this dataset, not causation.\n"
            "- **Unseen categories**: Rare or unseen categorical values at inference time are ignored by one-hot encoding."
        )


def render_anomaly() -> None:
    st.title("Anomaly Detection")
    df = _require_data()
    if df is None:
        return

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(df) < 5:
        st.warning("Anomaly detection requires at least 5 rows.")
        return
    if not num_cols:
        st.warning("Anomaly detection requires at least one numeric column.")
        return

    sensitivity = st.slider(
        "Contamination Sensitivity (Expected Anomaly Share)",
        min_value=0.01,
        max_value=0.25,
        value=0.05,
        step=0.01,
    )
    selected_cols = st.multiselect(
        "Numeric Features to Inspect (leave default for auto-selected)",
        options=num_cols,
        default=num_cols,
    )

    if st.button("Run Anomaly Detection", type="primary"):
        try:
            res = detect_anomalies(df, contamination=sensitivity, feature_cols=selected_cols)
            st.session_state["anomaly_result"] = res
        except ValueError as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            st.error(f"Anomaly detection failed: {exc}")
            return

    res = st.session_state.get("anomaly_result")
    if res is None:
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Rows", f"{res['n_total']:,}")
    c2.metric("Flagged Anomalies", f"{res['n_anomalies']:,}")
    c3.metric("Anomaly Rate", f"{res['anomaly_pct']:.2f}%")

    if len(res["features_used"]) >= 2:
        fx, fy = res["features_used"][0], res["features_used"][1]
        fig = px.scatter(
            res["full_df"],
            x=fx,
            y=fy,
            color="Is_Anomaly",
            hover_data=["Anomaly_Score", "Anomaly_Reason"],
            title=f"Anomaly Map ({fx} vs {fy})",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Flagged Rows & Reasons")
    flagged_df = res["flagged_df"]
    if flagged_df.empty:
        st.info("No anomalies flagged at the current sensitivity.")
    else:
        st.dataframe(flagged_df, use_container_width=True)
        csv_bytes = flagged_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Flagged Anomalies CSV",
            data=csv_bytes,
            file_name="anomalies_flagged.csv",
            mime="text/csv",
        )


def render_insights() -> None:
    st.title("Smart Insights")
    df = _require_data()
    if df is None:
        return

    st.write("Deterministic, rule-based findings computed directly from your dataset statistics (no LLM or external APIs).")

    insights = generate_insights(
        df,
        anomaly_result=st.session_state.get("anomaly_result"),
        ml_result=st.session_state.get("ml_result"),
    )

    for item in insights:
        badge = item["category"]
        msg = f"**[{badge}]** {item['finding']}\n\n*Recommendation:* {item['recommendation']}"
        if item["severity"] == "warning":
            st.warning(msg)
        elif item["severity"] == "success":
            st.success(msg)
        else:
            st.info(msg)


def render_about() -> None:
    st.title("About Project")
    st.subheader("DataMind AI – Make Data Think")
    st.write(
        "DataMind AI is a local-first tabular data intelligence and prediction platform built with "
        "Python, Streamlit, Pandas, NumPy, Scikit-learn, Plotly, and openpyxl."
    )
    st.markdown(
        """
        ### Workflow
        `Upload` → `Validate` → `Clean` → `Analyze` → `Predict` → `Detect anomalies` → `Insights` → `Download`

        ### Core Engineering Principles
        - **Real calculations only**: Every metric, chart, model score, and insight is computed live from your uploaded data.
        - **Leak-free ML**: Imputation, scaling, and encoding are fit strictly on training splits inside Scikit-learn pipelines.
        - **Graceful edge-case handling**: Empty, corrupt, single-column, all-missing, and tiny datasets show clear messages.
        - **Privacy-friendly**: No external LLM calls or API keys required.
        """
    )


def main() -> None:
    _init_session_state()
    page = _render_sidebar()

    if page == "Home":
        render_home()
    elif page == "Data Upload":
        render_upload()
    elif page == "Data Cleaning":
        render_cleaning()
    elif page == "Data Analysis":
        render_analysis()
    elif page == "Prediction":
        render_prediction()
    elif page == "Anomaly Detection":
        render_anomaly()
    elif page == "Smart Insights":
        render_insights()
    elif page == "About Project":
        render_about()


if __name__ == "__main__":
    main()
