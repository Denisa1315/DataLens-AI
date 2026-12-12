from typing import Any

import streamlit as st

from frontend import visualization


def _empty_state(message: str) -> None:
    st.info(message)


def render_overview(inspection: dict[str, Any], target_column: str) -> None:
    dataset = inspection
    semantic_types = dataset.get("semantic_feature_types", {})
    feature_types = [
        item
        for column, item in semantic_types.items()
        if column != target_column
    ]
    row_count = dataset.get("rows", 0)
    column_count = dataset.get("columns_count", 0)

    metrics = st.columns(5)
    metrics[0].metric("Rows", f"{row_count:,}")
    metrics[1].metric("Columns", f"{column_count:,}")
    metrics[2].metric(
        "Quantitative features",
        f"{sum(bool(item.get('is_quantitative')) for item in feature_types):,}",
    )
    metrics[3].metric(
        "Discrete / categorical",
        f"{sum(item.get('semantic_type') in {'discrete', 'binary', 'categorical', 'ordinal'} for item in feature_types):,}",
    )
    metrics[4].metric(
        "Date / identifier",
        f"{sum(item.get('semantic_type') in {'datetime', 'identifier'} for item in feature_types):,}",
    )
    st.caption(
        "Semantic roles are heuristics inferred from observed values and pandas dtypes; "
        "confirm them against your data dictionary, especially for encoded categories."
    )

    st.subheader("Dataset preview")
    preview = dataset.get("preview", [])
    if preview:
        st.dataframe(preview, width="stretch", hide_index=True)
    else:
        _empty_state("The backend did not return preview rows.")

    left, right = st.columns(2)
    with left:
        st.subheader("Column data types")
        column_types = dataset.get("column_types", {})
        semantic = dataset.get("semantic_feature_types", {})
        st.dataframe(
            [
                {
                    "Column": column,
                    "Actual data type": dtype,
                    "Inferred semantic type": semantic.get(column, {}).get(
                        "semantic_type", "unknown"
                    ),
                    "Inference confidence": semantic.get(column, {}).get(
                        "inference_confidence", "unknown"
                    ),
                    "Evidence": "; ".join(
                        semantic.get(column, {}).get("inference_evidence", [])
                    ),
                }
                for column, dtype in column_types.items()
            ],
            width="stretch",
            hide_index=True,
        )
    with right:
        st.subheader("Unique values")
        unique_counts = dataset.get("unique_value_counts", {})
        st.dataframe(
            [{"Column": column, "Unique values": count} for column, count in unique_counts.items()],
            width="stretch",
            hide_index=True,
        )

    st.subheader("Numerical descriptive statistics")
    descriptive = dataset.get("descriptive_statistics", {})
    if descriptive:
        st.dataframe(descriptive, width="stretch")
    else:
        _empty_state("No numerical columns are available for descriptive statistics.")

    distributions = dataset.get("numerical_distributions", {})
    available_distributions = [
        column
        for column, histogram in distributions.items()
        if histogram.get("counts") and histogram.get("bin_edges")
    ]
    st.subheader("Numerical feature distribution")
    if available_distributions:
        selected = st.selectbox(
            "Choose a numerical feature",
            available_distributions,
            key="overview_distribution_column",
        )
        figure = visualization.numerical_distribution_chart(
            distributions, selected
        )
        if figure is not None:
            st.plotly_chart(figure, width="stretch")
    else:
        _empty_state("No finite numerical values are available to chart.")


def render_data_quality(analysis: dict[str, Any]) -> None:
    quality = analysis["quality"]
    dataset = analysis["dataset"]
    missing = quality.get("missing_values", {})
    missing_count = sum(int(item.get("count", 0)) for item in missing.values())

    metrics = st.columns(4)
    metrics[0].metric("Missing values", f"{missing_count:,}")
    metrics[1].metric(
        "Missing cells",
        f"{quality.get('overall_missing_cell_percentage', 0):.2f}%",
    )
    metrics[2].metric("Duplicate rows", f"{quality.get('duplicate_rows', 0):,}")
    metrics[3].metric(
        "Duplicate rate", f"{quality.get('duplicate_percentage', 0):.2f}%"
    )

    left, right = st.columns(2)
    with left:
        figure = visualization.missing_values_chart(quality)
        if figure is not None:
            st.plotly_chart(figure, width="stretch")
        else:
            _empty_state("No missing values were detected.")
    with right:
        st.subheader("Potential outlier counts")
        outliers = quality.get("potential_outliers_iqr", {})
        outlier_rows = [
            {
                "Column": column,
                "Potential outliers": (
                    str(values["count"])
                    if values.get("count") is not None
                    else "Not computed"
                ),
                "Percentage": (
                    f"{values['percentage']:.2f}%"
                    if values.get("percentage") is not None
                    else "Not computed"
                ),
                "Interpretation": values.get("reason", ""),
            }
            for column, values in outliers.items()
        ]
        if outlier_rows:
            st.dataframe(outlier_rows, width="stretch", hide_index=True)
        else:
            _empty_state("No numerical outlier statistics are available.")

    boxplots = dataset.get("numerical_boxplot_statistics", {})
    chart_columns = [
        column
        for column, values in boxplots.items()
        if values.get("q1") is not None
        and values.get("outlier_analysis_applicable", True)
    ]
    st.subheader("Numerical box plots")
    if chart_columns:
        selected = st.selectbox(
            "Choose a numerical column",
            chart_columns,
            key="quality_boxplot_column",
        )
        figure = visualization.numerical_boxplot_chart(boxplots, [selected])
        if figure is not None:
            st.plotly_chart(figure, width="stretch")
    else:
        _empty_state("Box plots are unavailable because no finite numerical data was found.")

    left, right = st.columns(2)
    with left:
        st.subheader("Constant and entirely missing columns")
        constants = quality.get("constant_columns", [])
        empty_columns = quality.get("entirely_missing_columns", [])
        if constants:
            st.write("Constant:", ", ".join(constants))
        if empty_columns:
            st.write("Entirely missing:", ", ".join(empty_columns))
        if not constants and not empty_columns:
            st.success("No constant or entirely missing columns were detected.")
        near_constants = quality.get("near_constant_columns", [])
        if near_constants:
            st.warning(
                "Near-constant columns have at least 95% of observed values in one "
                "category. They may still be useful; review their meaning."
            )
            st.dataframe(near_constants, width="stretch", hide_index=True)
    with right:
        st.subheader("High-cardinality features")
        high_cardinality = quality.get("high_cardinality_categorical_columns", [])
        if high_cardinality:
            st.dataframe(high_cardinality, width="stretch", hide_index=True)
        else:
            st.write("No high-cardinality categorical features were detected.")

    identifiers = quality.get("identifier_columns", [])
    infinite = quality.get("infinite_values", {})
    st.subheader("Identifiers and infinite values")
    if identifiers:
        st.warning(
            "Identifier-like columns may encode row identity and often need exclusion "
            "or a domain-specific justification."
        )
        st.dataframe(identifiers, width="stretch", hide_index=True)
    else:
        st.write("No identifier-like columns were detected.")
    if infinite:
        st.warning("Infinite numeric values are excluded from finite-value statistics.")
        st.dataframe(
            [{"Column": column, "Infinite values": count} for column, count in infinite.items()],
            width="stretch",
            hide_index=True,
        )
    else:
        st.write("No infinite numerical values were detected.")
    conflicting = quality.get("conflicting_duplicate_records", [])
    st.subheader("Conflicting records sharing identifiers")
    if conflicting:
        st.warning(
            "Rows with the same identifier have different values in other columns. "
            "This heuristic does not determine which record is correct."
        )
        st.dataframe(conflicting, width="stretch", hide_index=True)
    else:
        st.write("No conflicting duplicate identifier groups were detected.")

    st.subheader("Column-level quality details")
    type_map = dataset.get("column_types", {})
    semantic_map = dataset.get("semantic_feature_types", {})
    unique_counts = dataset.get("unique_value_counts", {})
    high_names = {
        item["column"] for item in quality.get("high_cardinality_categorical_columns", [])
    }
    identifier_names = {item["column"] for item in identifiers}
    outlier_map = quality.get("potential_outliers_iqr", {})
    constant_names = set(quality.get("constant_columns", []))
    empty_names = set(quality.get("entirely_missing_columns", []))
    detailed_rows = []
    for column in dataset.get("columns", []):
        missing_stats = missing.get(column, {})
        outlier_stats = outlier_map.get(column, {})
        detailed_rows.append(
            {
                "Column": column,
                "Data type": type_map.get(column, "unknown"),
                "Semantic type": semantic_map.get(column, {}).get(
                    "semantic_type", "unknown"
                ),
                "Missing": missing_stats.get("count", 0),
                "Missing %": missing_stats.get("percentage", 0),
                "Unique": unique_counts.get(column, 0),
                "Constant": column in constant_names,
                "Entirely missing": column in empty_names,
                "High cardinality": column in high_names,
                "Identifier-like": column in identifier_names,
                "Infinite": infinite.get(column, 0),
                "IQR outliers": (
                    str(outlier_stats["count"])
                    if outlier_stats.get("count") is not None
                    else "Not computed"
                    if column in outlier_map
                    else "Not applicable"
                ),
                "Outlier %": (
                    f"{outlier_stats['percentage']:.2f}%"
                    if outlier_stats.get("percentage") is not None
                    else "Not computed"
                    if column in outlier_map
                    else "Not applicable"
                ),
            }
        )
    st.dataframe(detailed_rows, width="stretch", hide_index=True)


def render_suitability(
    analysis: dict[str, Any], problem_type: str, target_column: str
) -> None:
    target = analysis["target_analysis"]
    features = analysis["feature_analysis"]
    quality = analysis["quality"]
    dataset = analysis["dataset"]

    st.caption(f"Problem type: **{problem_type.title()}** · Target: **{target_column}**")
    if problem_type == "classification":
        chart = visualization.classification_chart(target)
        left, right = st.columns([2, 1])
        with left:
            if chart is not None:
                st.plotly_chart(chart, width="stretch")
                if len(target.get("class_counts", [])) > visualization.MAX_CLASS_DISPLAY:
                    st.caption(
                        f"Showing the {visualization.MAX_CLASS_DISPLAY} most common "
                        "classes individually; remaining classes are combined as Other."
                    )
            else:
                _empty_state("Class counts are unavailable.")
        with right:
            ratio = target.get("imbalance_ratio")
            st.metric("Imbalance ratio", f"{ratio:.2f}:1" if ratio is not None else "N/A")
            st.caption("A larger ratio means the majority class is more common.")
            if target.get("warnings"):
                for warning in target["warnings"]:
                    st.warning(warning)
    else:
        distribution = visualization.numerical_distribution_chart(
            dataset.get("numerical_distributions", {}),
            target_column,
            "Regression target distribution (backend histogram)",
        )
        if distribution is not None:
            st.plotly_chart(distribution, width="stretch")
        else:
            _empty_state("The target histogram is unavailable for this dataset.")
        stats = target.get("distribution", {})
        if stats:
            metrics = st.columns(4)
            metrics[0].metric("Target mean", _format_number(stats.get("mean")))
            metrics[1].metric("Target median", _format_number(stats.get("median")))
            metrics[2].metric("Target skewness", _format_number(stats.get("skewness")))
            metrics[3].metric(
                "Potential target outliers",
                str((target.get("potential_outliers_iqr") or {}).get("count", 0)),
            )

    st.subheader("Feature relationships")
    left, right = st.columns(2)
    with left:
        heatmap = visualization.correlation_heatmap(
            features.get("numerical_correlation_matrix", {})
        )
        if heatmap is not None:
            st.plotly_chart(heatmap, width="stretch")
            columns = features.get("numerical_correlation_matrix", {})
            if len(columns) > visualization.MAX_CORRELATION_DISPLAY:
                st.caption(
                    f"Showing the first {visualization.MAX_CORRELATION_DISPLAY} "
                    "eligible numeric features; the full matrix is available in the JSON report."
                )
        else:
            _empty_state("A correlation heatmap is unavailable for these features.")
    with right:
        relevance = visualization.feature_relevance_chart(features)
        if relevance is not None:
            st.plotly_chart(relevance, width="stretch")
            st.caption(
                features.get(
                    "mutual_information_note",
                    "Association is not proof of predictive value.",
                )
            )
        else:
            _empty_state(
                features.get("mutual_information_skipped_reason")
                or "Feature relevance scores are unavailable."
            )

    pairs = features.get("highly_correlated_feature_pairs", [])
    st.subheader("Highly correlated feature pairs")
    if pairs:
        st.dataframe(pairs, width="stretch", hide_index=True)
        st.caption("Correlation can indicate redundancy; it does not establish causation.")
    else:
        st.write("No feature pairs exceeded the backend's high-correlation threshold.")

    leakage = analysis.get("potential_leakage", [])
    st.subheader("Potential leakage warnings")
    if leakage:
        st.warning(
            "These are heuristic warnings, not confirmed leakage. Verify each feature's "
            "meaning and availability at prediction time."
        )
        st.dataframe(leakage, width="stretch", hide_index=True)
        for item in leakage:
            with st.expander(
                f"{item.get('feature', 'Feature')}: "
                f"{item.get('finding_type', 'heuristic finding')} "
                f"({item.get('risk_level', 'unknown')} risk)"
            ):
                st.write(item.get("reason", ""))
                _render_string_list("Supporting evidence", item.get("evidence", []))
                if item.get("uncertainty"):
                    st.caption(item["uncertainty"])
                _render_string_list(
                    "Verification steps", item.get("verification_steps", [])
                )
    else:
        st.success("No potential leakage warnings were raised by the heuristic checks.")

    identifiers = quality.get("identifier_columns", [])
    st.subheader("Identifier-like features")
    if identifiers:
        st.warning(
            "Review these columns carefully. Identifier-like features may not generalize "
            "to new records."
        )
        st.dataframe(identifiers, width="stretch", hide_index=True)
    else:
        st.write("No identifier-like features were detected.")


def _format_number(value: Any) -> str:
    return "N/A" if value is None else f"{value:,.3f}"


def render_recommendations(response: dict[str, Any]) -> None:
    readiness = response.get("readiness", {})
    availability = response.get("ai_availability", {})
    report = response.get("recommendations")

    st.subheader("Deterministic readiness score")
    st.caption(
        "Calculated from statistical analysis by the backend. This is a custom heuristic, "
        "not a scientifically validated measure of model suitability or expected accuracy."
    )
    left, right = st.columns([1, 1.5])
    with left:
        st.plotly_chart(visualization.readiness_gauge(readiness), width="stretch")
    with right:
        categories = visualization.readiness_categories_chart(readiness)
        if categories is not None:
            st.plotly_chart(categories, width="stretch")
    st.write("Readiness status:", readiness.get("status", "Unavailable").replace("_", " ").title())
    if readiness.get("critical_override_applied"):
        st.error("Critical validation failures override the readiness status.")
        for failure in readiness.get("critical_validation_failures", []):
            st.write(f"- {failure}")

    with st.expander("Scoring method and deduction details"):
        st.write(readiness.get("methodology", "Scoring methodology is unavailable."))
        for category, details in readiness.get("category_scores", {}).items():
            st.markdown(
                f"**{category.replace('_', ' ').title()} — "
                f"{details.get('score', 0):.1f}/100 "
                f"(weight {details.get('weight', 0) * 100:.0f}%)**"
            )
            deductions = details.get("deductions", [])
            if deductions:
                for deduction in deductions:
                    st.write(f"- {deduction}")
            else:
                st.write("- No deductions.")

    st.divider()
    st.subheader("AI-generated recommendations")
    status = availability.get("status", "unavailable")
    if status not in {"available", "partial"} or report is None:
        message = availability.get("message", "Recommendations are not available.")
        if status == "missing_api_key":
            st.info(f"{message} Statistical results and readiness scoring remain available.")
        else:
            st.warning(message)
        _render_recommendation_diagnostics(availability.get("diagnostics", []))
        return
    if status == "partial":
        sections = response.get("unavailable_sections", [])
        st.warning(
            "Some recommendation sections were omitted because they did not pass "
            "validation after correction attempts."
        )
        if sections:
            st.write("Unavailable sections:", ", ".join(sections))
    _render_recommendation_diagnostics(availability.get("diagnostics", []))

    assessment = report.get("dataset_assessment", {})
    st.markdown("#### Dataset assessment")
    st.write(assessment.get("overall_quality", "No assessment provided."))
    _render_string_list("Major strengths", assessment.get("major_strengths", []))
    _render_string_list("Major limitations", assessment.get("major_limitations", []))
    _render_string_list("Critical issues", assessment.get("critical_issues", []))
    if assessment.get("uncertainty"):
        st.caption(f"Uncertainty: {assessment['uncertainty']}")

    st.markdown("#### Preprocessing recommendations")
    for item in report.get("preprocessing_recommendations", []):
        st.markdown(f"**{item.get('area', 'Preparation')}**")
        st.write(item.get("recommendation", ""))
        st.caption(item.get("rationale", ""))

    st.markdown("#### Feature engineering")
    for item in report.get("feature_recommendations", []):
        heading = item.get("feature") or "General"
        st.markdown(f"**{heading}**")
        st.write(item.get("recommendation", ""))
        st.caption(item.get("rationale", ""))

    st.markdown("#### Leakage assessment")
    leakage = report.get("leakage_assessment", [])
    if leakage:
        for item in leakage:
            st.warning(
                f"{item.get('feature', 'Feature')} ({item.get('risk_level', 'unknown')} risk): "
                f"{item.get('interpretation', '')}"
            )
            _render_string_list("Suggested verification steps", item.get("verification_steps", []))
    else:
        st.write("No supplied heuristic leakage warnings were available to interpret.")

    st.markdown("#### Candidate algorithms")
    models = report.get("model_recommendations", [])
    for start in range(0, len(models), 3):
        columns = st.columns(min(3, len(models) - start))
        for column, model in zip(columns, models[start : start + 3], strict=True):
            with column:
                st.markdown(f"**{model.get('algorithm_name', 'Candidate')}**")
                st.write(model.get("reason", ""))
                _render_string_list("Advantages", model.get("advantages", []))
                _render_string_list("Limitations", model.get("limitations", []))
                _render_string_list(
                    "Required preprocessing", model.get("required_preprocessing", [])
                )
    st.caption("Candidate algorithms are recommendations, not experimentally verified winners.")

    evaluation = report.get("evaluation_strategy", {})
    st.markdown("#### Evaluation strategy")
    _render_string_list("Suggested metrics", evaluation.get("metrics", []))
    st.write("Data split:", evaluation.get("data_split", "Not specified."))
    st.write(
        "Validation:", evaluation.get("validation_strategy", "Not specified.")
    )
    _render_string_list("Considerations", evaluation.get("considerations", []))

    st.markdown("#### Prioritized preparation plan")
    action_plan = sorted(report.get("action_plan", []), key=lambda item: item.get("priority", 0))
    for item in action_plan:
        st.markdown(f"**{item.get('priority', '?')}. {item.get('action', '')}**")
        st.caption(item.get("rationale", ""))


def _render_string_list(title: str, items: list[str]) -> None:
    if items:
        st.markdown(f"**{title}**")
        for item in items:
            st.write(f"- {item}")


def _render_recommendation_diagnostics(
    diagnostics: list[dict[str, Any]],
) -> None:
    if not diagnostics:
        return
    with st.expander("AI validation diagnostics"):
        for item in diagnostics:
            st.markdown(
                f"**{item.get('field', 'recommendation')}** "
                f"(`{item.get('rule', 'validation')}`)"
            )
            st.write(item.get("reason", "A validation rule was not satisfied."))


def build_recommendation_markdown(
    response: dict[str, Any],
    dataset_name: str,
    problem_type: str,
    target_column: str,
) -> str:
    readiness = response.get("readiness", {})
    availability = response.get("ai_availability", {})
    lines = [
        "# DataLens AI Recommendation Report",
        "",
        f"- Dataset: {dataset_name}",
        f"- Problem type: {problem_type}",
        f"- Target: {target_column}",
        f"- Readiness score: {readiness.get('score', 'N/A')}/100",
        f"- Readiness status: {readiness.get('status', 'unavailable')}",
        "",
        "> The readiness score is a custom heuristic. Candidate algorithms have not "
        "been experimentally evaluated.",
        "",
        "## Category scores",
    ]
    for category, details in readiness.get("category_scores", {}).items():
        lines.append(
            f"- **{category.replace('_', ' ').title()}**: "
            f"{details.get('score', 0):.1f}/100 "
            f"(weight {details.get('weight', 0) * 100:.0f}%)"
        )
        lines.extend(f"  - {deduction}" for deduction in details.get("deductions", []))
    report = response.get("recommendations")
    if not report:
        lines.extend(
            [
                "",
                "## AI recommendation status",
                f"{availability.get('status', 'unavailable')}: "
                f"{availability.get('message', 'No AI recommendation report was returned.')}",
            ]
        )
        diagnostics = availability.get("diagnostics", [])
        if diagnostics:
            lines.extend(["", "## Validation diagnostics"])
            lines.extend(
                f"- **{item.get('field', 'recommendation')} "
                f"({item.get('rule', 'validation')})**: "
                f"{item.get('reason', '')}"
                for item in diagnostics
            )
        return "\n".join(lines)

    unavailable_sections = response.get("unavailable_sections", [])
    if unavailable_sections:
        lines.extend(
            [
                "",
                "## Unavailable recommendation sections",
                *[f"- {section}" for section in unavailable_sections],
            ]
        )
    diagnostics = availability.get("diagnostics", [])
    if diagnostics:
        lines.extend(["", "## Validation diagnostics"])
        lines.extend(
            f"- **{item.get('field', 'recommendation')} "
            f"({item.get('rule', 'validation')})**: "
            f"{item.get('reason', '')}"
            for item in diagnostics
        )

    assessment = report.get("dataset_assessment", {})
    lines.extend(["", "## Dataset assessment", assessment.get("overall_quality", "")])
    for title, key in (
        ("Strengths", "major_strengths"),
        ("Limitations", "major_limitations"),
        ("Critical issues", "critical_issues"),
    ):
        lines.extend(["", f"### {title}"])
        lines.extend(f"- {item}" for item in assessment.get(key, []))
    if assessment.get("uncertainty"):
        lines.extend(["", f"Uncertainty: {assessment['uncertainty']}"])

    lines.extend(["", "## Preprocessing"])
    for item in report.get("preprocessing_recommendations", []):
        lines.extend(
            [
                f"### {item.get('area', 'Preparation')}",
                item.get("recommendation", ""),
                f"Rationale: {item.get('rationale', '')}",
            ]
        )
    lines.extend(["", "## Feature engineering"])
    for item in report.get("feature_recommendations", []):
        lines.extend(
            [
                f"- **{item.get('feature') or 'General'}**: "
                f"{item.get('recommendation', '')} "
                f"({item.get('rationale', '')})"
            ]
        )
    lines.extend(["", "## Potential leakage"])
    for item in report.get("leakage_assessment", []):
        lines.append(
            f"- **{item.get('feature', 'Feature')} ({item.get('risk_level', 'unknown')})**: "
            f"{item.get('interpretation', '')}"
        )
        lines.extend(f"  - Verify: {step}" for step in item.get("verification_steps", []))
    lines.extend(["", "## Candidate algorithms"])
    for model in report.get("model_recommendations", []):
        lines.extend(
            [
                f"### {model.get('algorithm_name', 'Candidate')}",
                model.get("reason", ""),
                f"- Advantages: {'; '.join(model.get('advantages', []))}",
                f"- Limitations: {'; '.join(model.get('limitations', []))}",
                "- Required preprocessing: "
                + "; ".join(model.get("required_preprocessing", [])),
            ]
        )
    evaluation = report.get("evaluation_strategy", {})
    lines.extend(
        [
            "",
            "## Evaluation strategy",
            f"- Metrics: {', '.join(evaluation.get('metrics', []))}",
            f"- Data split: {evaluation.get('data_split', '')}",
            f"- Validation: {evaluation.get('validation_strategy', '')}",
        ]
    )
    lines.extend(
        f"- Consideration: {item}"
        for item in evaluation.get("considerations", [])
    )
    lines.extend(["", "## Prioritized preparation plan"])
    for item in sorted(
        report.get("action_plan", []), key=lambda action: action.get("priority", 0)
    ):
        lines.append(
            f"{item.get('priority', '?')}. {item.get('action', '')} "
            f"- {item.get('rationale', '')}"
        )
    return "\n".join(lines)
