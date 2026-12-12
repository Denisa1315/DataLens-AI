import hashlib
import json
import re
from pathlib import Path
from typing import Any

import streamlit as st

from frontend.api_client import APIClientError, DataLensAPIClient
from frontend.components import (
    build_recommendation_markdown,
    render_data_quality,
    render_overview,
    render_recommendations,
    render_suitability,
)
from frontend.styles import APP_CSS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DATASETS = {
    "Classification: customer response": (
        "classification.csv",
        "Synthetic binary classification with numeric and categorical features.",
    ),
    "Regression: energy demand": (
        "regression.csv",
        "Synthetic numeric regression target with a smooth trend.",
    ),
    "Missing values and duplicates": (
        "missing_duplicates.csv",
        "Synthetic data containing missing cells and repeated records.",
    ),
    "Class imbalance": (
        "class_imbalance.csv",
        "Synthetic binary target with a 10:2 class-count imbalance.",
    ),
    "Potential target leakage": (
        "target_leakage.csv",
        "Synthetic example containing a target copy and post-outcome field.",
    ),
}
UPLOAD_OPTION = "Upload your own CSV"
PROBLEM_TYPES = ["classification", "regression"]


def _initialize_session_state() -> None:
    defaults: dict[str, Any] = {
        "dataset_source": UPLOAD_OPTION,
        "problem_type": "classification",
        "target_column": "",
        "dataset_fingerprint": None,
        "dataset_bytes": None,
        "dataset_name": None,
        "dataset_size": 0,
        "inspection": None,
        "inspection_attempt_signature": None,
        "inspection_error": None,
        "analysis": None,
        "analysis_context": None,
        "analysis_error": None,
        "recommendation_response": None,
        "recommendation_context": None,
        "recommendation_error": None,
        "overview_distribution_column": "",
        "quality_boxplot_column": "",
        "reset_notice": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _analysis_context(fingerprint: str, problem_type: str, target: str) -> tuple[str, str, str]:
    return fingerprint, problem_type, target


def _clear_analysis() -> None:
    st.session_state.analysis = None
    st.session_state.analysis_context = None
    st.session_state.analysis_error = None
    st.session_state.recommendation_response = None
    st.session_state.recommendation_context = None
    st.session_state.recommendation_error = None


def _reset_analysis() -> None:
    _clear_analysis()
    st.session_state.reset_notice = True


def _sync_dataset(content: bytes | None, filename: str | None, client: DataLensAPIClient) -> None:
    if content is None or filename is None:
        fingerprint = None
    else:
        fingerprint = hashlib.sha256(filename.encode("utf-8") + b"\0" + content).hexdigest()

    if fingerprint == st.session_state.dataset_fingerprint:
        return

    st.session_state.dataset_fingerprint = fingerprint
    st.session_state.dataset_bytes = content
    st.session_state.dataset_name = filename
    st.session_state.dataset_size = len(content) if content else 0
    st.session_state.inspection = None
    st.session_state.inspection_attempt_signature = None
    st.session_state.inspection_error = None
    st.session_state.target_column = ""
    st.session_state.overview_distribution_column = ""
    st.session_state.quality_boxplot_column = ""
    _clear_analysis()

    if content is None or filename is None:
        return

    st.session_state.inspection_attempt_signature = fingerprint
    try:
        with st.spinner("Inspecting the CSV with the DataLens backend..."):
            st.session_state.inspection = client.inspect_dataset(content, filename)
    except APIClientError as error:
        st.session_state.inspection_error = str(error)


def _read_sample(filename: str) -> bytes:
    return (PROJECT_ROOT / "datasets" / filename).read_bytes()


def _format_size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.2f} MB"


def _slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(value).stem).strip("_") or "dataset"


def _render_upload_and_configuration(client: DataLensAPIClient) -> None:
    st.markdown('<div class="section-eyebrow">01 · Dataset</div>', unsafe_allow_html=True)
    st.subheader("Upload and configure")
    source_names = [UPLOAD_OPTION, *SAMPLE_DATASETS]
    source = st.selectbox(
        "Dataset source",
        source_names,
        key="dataset_source",
    )
    if source == UPLOAD_OPTION:
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=["csv"],
            help="The file is uploaded to your configured FastAPI backend for analysis.",
            key="uploaded_csv",
        )
        content = uploaded_file.getvalue() if uploaded_file is not None else None
        filename = uploaded_file.name if uploaded_file is not None else None
    else:
        filename, description = SAMPLE_DATASETS[source]
        content = _read_sample(filename)
        st.caption(description)

    _sync_dataset(content, filename, client)
    if content is not None and filename is not None:
        st.write(f"**Dataset name:** {filename} · **File size:** {_format_size(len(content))}")
    elif st.session_state.inspection_error:
        st.error(st.session_state.inspection_error)

    if st.session_state.inspection_error and content is not None:
        st.error(st.session_state.inspection_error)
        if st.button("Retry dataset inspection", key="retry_inspection"):
            st.session_state.inspection_attempt_signature = st.session_state.dataset_fingerprint
            try:
                with st.spinner("Retrying dataset inspection..."):
                    st.session_state.inspection = client.inspect_dataset(
                        st.session_state.dataset_bytes,
                        st.session_state.dataset_name,
                    )
                st.session_state.inspection_error = None
            except APIClientError as error:
                st.session_state.inspection_error = str(error)

    inspection = st.session_state.inspection
    if inspection is not None:
        st.success(
            f"Inspected {inspection.get('rows', 0):,} rows and "
            f"{inspection.get('columns_count', 0):,} columns."
        )
        options = inspection.get("columns", [])
        if options and st.session_state.target_column not in options:
            st.session_state.target_column = options[0]

        config_columns = st.columns([1, 2])
        with config_columns[0]:
            st.selectbox(
                "Problem type",
                PROBLEM_TYPES,
                format_func=str.title,
                key="problem_type",
                on_change=_clear_analysis,
            )
        with config_columns[1]:
            if options:
                st.selectbox(
                    "Target variable",
                    options,
                    key="target_column",
                    on_change=_clear_analysis,
                )
            else:
                st.warning("The inspected dataset does not contain selectable columns.")

        with st.expander("Preview uploaded dataset", expanded=False):
            preview = inspection.get("preview", [])
            if preview:
                st.dataframe(preview, width="stretch", hide_index=True)
            else:
                st.info("No preview rows were returned.")

        if st.session_state.reset_notice:
            st.info("Statistical results and recommendations were reset. Your dataset is still loaded.")
            st.session_state.reset_notice = False

        analyze_col, reset_col = st.columns([1, 1])
        can_analyze = bool(
            st.session_state.dataset_bytes
            and st.session_state.target_column
            and st.session_state.target_column in options
        )
        with analyze_col:
            analyze_clicked = st.button(
                "Analyze Dataset",
                type="primary",
                disabled=not can_analyze,
                width="stretch",
                key="analyze_dataset_button",
            )
        with reset_col:
            st.button(
                "Reset Analysis",
                on_click=_reset_analysis,
                width="stretch",
                key="reset_analysis_button",
            )

        current_context = _analysis_context(
            st.session_state.dataset_fingerprint,
            st.session_state.problem_type,
            st.session_state.target_column,
        )
        if (
            st.session_state.analysis is not None
            and st.session_state.analysis_context != current_context
        ):
            _clear_analysis()

        if analyze_clicked:
            if not can_analyze:
                st.error("Select a valid target variable before starting analysis.")
            else:
                try:
                    with st.spinner("Running statistical analysis..."):
                        result = client.analyze_dataset(
                            st.session_state.dataset_bytes,
                            st.session_state.dataset_name,
                            st.session_state.problem_type,
                            st.session_state.target_column,
                        )
                    st.session_state.analysis = result
                    st.session_state.analysis_context = current_context
                    st.session_state.analysis_error = None
                    st.session_state.recommendation_response = None
                    st.session_state.recommendation_context = None
                    st.session_state.recommendation_error = None
                except APIClientError as error:
                    st.session_state.analysis_error = str(error)

        if st.session_state.analysis_error:
            st.error(f"Analysis could not be completed: {st.session_state.analysis_error}")
    elif not st.session_state.inspection_error:
        st.caption("Upload a CSV or select a demonstration dataset to begin.")


def _prepare_visualization_widget_state() -> None:
    inspection = st.session_state.inspection or {}
    distributions = inspection.get("numerical_distributions", {})
    distribution_options = [
        column
        for column, values in distributions.items()
        if values.get("counts") and values.get("bin_edges")
    ]
    if (
        distribution_options
        and st.session_state.overview_distribution_column not in distribution_options
    ):
        st.session_state.overview_distribution_column = distribution_options[0]

    analysis = st.session_state.analysis or {}
    boxplots = analysis.get("dataset", {}).get("numerical_boxplot_statistics", {})
    boxplot_options = [
        column
        for column, values in boxplots.items()
        if values.get("q1") is not None
        and values.get("outlier_analysis_applicable", True)
    ]
    if boxplot_options and st.session_state.quality_boxplot_column not in boxplot_options:
        st.session_state.quality_boxplot_column = boxplot_options[0]


def _render_dashboard() -> None:
    overview_tab, quality_tab, suitability_tab, recommendations_tab = st.tabs(
        [
            "Dataset Overview",
            "Data Quality",
            "ML Suitability Analysis",
            "AI Recommendations and Report",
        ]
    )
    inspection = st.session_state.inspection
    analysis = st.session_state.analysis

    with overview_tab:
        if inspection is None:
            st.info("Upload or select a dataset to inspect its structure.")
        else:
            render_overview(inspection, st.session_state.target_column)

    with quality_tab:
        if analysis is None:
            st.info("Run statistical analysis to see data quality findings.")
        else:
            render_data_quality(analysis)

    with suitability_tab:
        if analysis is None:
            st.info("Run statistical analysis to see target suitability and feature relationships.")
        else:
            render_suitability(
                analysis,
                st.session_state.problem_type,
                st.session_state.target_column,
            )

    with recommendations_tab:
        _render_recommendation_panel(analysis)


def _render_recommendation_panel(analysis: dict[str, Any] | None) -> None:
    if analysis is None:
        st.info("Complete statistical analysis before requesting recommendations.")
        return

    current_context = st.session_state.analysis_context
    existing = st.session_state.recommendation_response
    already_available = bool(
        existing
        and st.session_state.recommendation_context == current_context
        and existing.get("ai_availability", {}).get("status") == "available"
    )
    button_label = (
        "Recommendations generated"
        if already_available
        else "Generate AI recommendations"
        if existing is None
        else "Retry AI recommendations"
    )
    if st.button(
        button_label,
        type="primary",
        disabled=already_available,
        key="generate_recommendations_button",
    ):
        request = {
            **analysis,
            "problem_type": st.session_state.problem_type,
            "target_column": st.session_state.target_column,
        }
        try:
            with st.spinner("Calculating readiness and requesting structured recommendations..."):
                result = DataLensAPIClient().get_recommendations(request)
            st.session_state.recommendation_response = result
            st.session_state.recommendation_context = current_context
            st.session_state.recommendation_error = None
        except APIClientError as error:
            st.session_state.recommendation_error = str(error)

    if st.session_state.recommendation_error:
        st.error(
            "The recommendation endpoint could not be reached. Your statistical "
            f"analysis is still available. Details: {st.session_state.recommendation_error}"
        )

    response = st.session_state.recommendation_response
    if response is None or st.session_state.recommendation_context != current_context:
        st.caption(
            "Recommendations are requested only after you press the button. "
            "Statistical analysis does not depend on Gemini."
        )
        return

    render_recommendations(response)
    _render_downloads(response, analysis)


def _render_downloads(
    recommendation_response: dict[str, Any], analysis: dict[str, Any]
) -> None:
    st.divider()
    st.subheader("Download reports")
    name = _slug(st.session_state.dataset_name or "dataset")
    dataset_export = {
        "dataset_name": st.session_state.dataset_name,
        "problem_type": st.session_state.problem_type,
        "target_column": st.session_state.target_column,
        "statistical_analysis": analysis,
    }
    combined_export = {
        **dataset_export,
        "readiness": recommendation_response.get("readiness"),
        "ai_availability": recommendation_response.get("ai_availability"),
        "recommendations": recommendation_response.get("recommendations"),
    }
    try:
        analysis_json = json.dumps(analysis, indent=2, ensure_ascii=False, allow_nan=False)
        combined_json = json.dumps(
            combined_export, indent=2, ensure_ascii=False, allow_nan=False
        )
    except (TypeError, ValueError) as error:
        st.error(f"Reports could not be serialized as JSON: {error}")
        return

    columns = st.columns(3)
    columns[0].download_button(
        "Statistical analysis JSON",
        analysis_json,
        file_name=f"{name}_analysis.json",
        mime="application/json",
        key="download_analysis_json",
    )
    markdown = build_recommendation_markdown(
        recommendation_response,
        st.session_state.dataset_name or name,
        st.session_state.problem_type,
        st.session_state.target_column,
    )
    columns[1].download_button(
        "AI report Markdown",
        markdown,
        file_name=f"{name}_recommendations.md",
        mime="text/markdown",
        key="download_recommendation_markdown",
    )
    columns[2].download_button(
        "Combined readiness JSON",
        combined_json,
        file_name=f"{name}_readiness_report.json",
        mime="application/json",
        key="download_readiness_json",
    )


def main() -> None:
    st.set_page_config(
        page_title="DataLens AI",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _initialize_session_state()
    st.markdown(APP_CSS, unsafe_allow_html=True)

    st.title("DataLens AI")
    st.markdown(
        '<p class="datalens-subtitle">Intelligent Dataset Suitability Analyzer</p>',
        unsafe_allow_html=True,
    )
    client = DataLensAPIClient()
    with st.sidebar:
        st.markdown("### Analysis workspace")
        st.caption(f"FastAPI backend: `{client.base_url}`")
        st.markdown(
            "Upload a CSV to inspect data quality, explore feature relationships, "
            "and request optional AI recommendations."
        )

    _render_upload_and_configuration(client)
    _prepare_visualization_widget_state()
    _render_dashboard()


if __name__ == "__main__":
    main()
