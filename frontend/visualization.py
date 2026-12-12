from typing import Any

import plotly.graph_objects as go

_BLUE = "#2563eb"
_TEAL = "#0f766e"
MAX_CLASS_DISPLAY = 20
MAX_CORRELATION_DISPLAY = 30


def _style(figure: go.Figure, title: str | None = None) -> go.Figure:
    figure.update_layout(
        title=title,
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": "#334155", "size": 12},
        margin={"l": 24, "r": 24, "t": 48 if title else 20, "b": 24},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
    )
    return figure


def missing_values_chart(quality: dict[str, Any]) -> go.Figure | None:
    missing = quality.get("missing_values", {})
    items = [
        (column, int(values.get("count", 0)))
        for column, values in missing.items()
        if int(values.get("count", 0)) > 0
    ]
    if not items:
        return None
    items.sort(key=lambda item: item[1], reverse=True)
    figure = go.Figure(
        go.Bar(
            x=[item[1] for item in items],
            y=[item[0] for item in items],
            orientation="h",
            marker_color=_BLUE,
            hovertemplate="%{y}: %{x} missing values<extra></extra>",
        )
    )
    figure.update_layout(yaxis={"autorange": "reversed"}, xaxis_title="Missing values")
    return _style(figure, "Missing values by column")


def classification_chart(target_analysis: dict[str, Any]) -> go.Figure | None:
    classes = target_analysis.get("class_counts", [])
    if not classes:
        return None
    displayed = classes[:MAX_CLASS_DISPLAY]
    if len(classes) > MAX_CLASS_DISPLAY:
        displayed = [
            *displayed,
            {
                "class": "Other classes",
                "count": sum(int(item.get("count", 0)) for item in classes[MAX_CLASS_DISPLAY:]),
                "percentage": sum(
                    float(item.get("percentage", 0))
                    for item in classes[MAX_CLASS_DISPLAY:]
                ),
            },
        ]
    figure = go.Figure(
        go.Bar(
            x=[str(item.get("class")) for item in displayed],
            y=[int(item.get("count", 0)) for item in displayed],
            text=[f"{item.get('percentage', 0):.1f}%" for item in displayed],
            textposition="outside",
            marker_color=_TEAL,
            hovertemplate="%{x}: %{y} rows<extra></extra>",
        )
    )
    figure.update_layout(xaxis_title="Class", yaxis_title="Rows")
    return _style(figure, "Target class distribution")


def numerical_distribution_chart(
    distributions: dict[str, Any],
    column: str,
    title: str = "Numerical feature distribution",
) -> go.Figure | None:
    distribution = distributions.get(column, {})
    counts = distribution.get("counts", [])
    edges = distribution.get("bin_edges", [])
    if not counts or len(edges) != len(counts) + 1:
        return None
    labels = [
        f"{left:.3g} - {right:.3g}"
        for left, right in zip(edges[:-1], edges[1:], strict=True)
    ]
    figure = go.Figure(
        go.Bar(
            x=labels,
            y=counts,
            marker_color=_TEAL,
            hovertemplate="Range %{x}<br>%{y} rows<extra></extra>",
        )
    )
    figure.update_layout(xaxis_title="Target value range", yaxis_title="Rows")
    return _style(figure, title)


def correlation_heatmap(
    correlation_matrix: dict[str, dict[str, float | None]],
) -> go.Figure | None:
    columns = list(correlation_matrix)[:MAX_CORRELATION_DISPLAY]
    if not columns:
        return None
    values = [
        [correlation_matrix[row].get(column) for column in columns]
        for row in columns
    ]
    if not any(value is not None for row in values for value in row):
        return None
    figure = go.Figure(
        go.Heatmap(
            z=values,
            x=columns,
            y=columns,
            zmin=-1,
            zmax=1,
            zmid=0,
            colorscale="RdBu",
            reversescale=True,
            colorbar={"title": "Correlation"},
            hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>",
        )
    )
    figure.update_layout(xaxis={"tickangle": -35}, yaxis={"autorange": "reversed"})
    return _style(figure, "Numerical feature correlation")


def numerical_boxplot_chart(
    boxplot_statistics: dict[str, dict[str, Any]],
    columns: list[str] | None = None,
) -> go.Figure | None:
    selected = columns or list(boxplot_statistics)
    available = [
        (column, boxplot_statistics[column])
        for column in selected
        if column in boxplot_statistics
        and boxplot_statistics[column].get("q1") is not None
    ]
    if not available:
        return None

    figure = go.Figure()
    for column, stats in available:
        q1 = stats["q1"]
        q3 = stats["q3"]
        figure.add_trace(
            go.Box(
                name=column,
                q1=[q1],
                median=[stats["median"]],
                q3=[q3],
                lowerfence=[
                    stats["lower_whisker"]
                    if stats.get("lower_whisker") is not None
                    else q1
                ],
                upperfence=[
                    stats["upper_whisker"]
                    if stats.get("upper_whisker") is not None
                    else q3
                ],
                boxpoints=False,
                orientation="h",
                marker_color=_BLUE,
                customdata=[[stats.get("outlier_count", 0), stats.get("count", 0)]],
                hovertemplate=(
                    "%{y}<br>Q1=%{q1}<br>Median=%{median}<br>Q3=%{q3}"
                    "<br>Potential outliers=%{customdata[0]}"
                    "<br>Finite values=%{customdata[1]}<extra></extra>"
                ),
            )
        )
    figure.update_layout(xaxis_title="Value", showlegend=False)
    return _style(figure, "Numerical feature box plots (summary statistics)")


def feature_relevance_chart(feature_analysis: dict[str, Any]) -> go.Figure | None:
    relevance = feature_analysis.get("mutual_information", [])
    if not relevance:
        return None
    top_items = sorted(
        relevance, key=lambda item: float(item.get("score", 0)), reverse=True
    )[:20]
    figure = go.Figure(
        go.Bar(
            x=[float(item.get("score", 0)) for item in top_items],
            y=[item.get("feature", "") for item in top_items],
            orientation="h",
            marker_color=_TEAL,
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        )
    )
    figure.update_layout(yaxis={"autorange": "reversed"}, xaxis_title="Mutual information")
    return _style(figure, "Feature-target statistical association")


def readiness_gauge(readiness: dict[str, Any]) -> go.Figure:
    score = float(readiness.get("score", 0))
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 30}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": _BLUE},
                "bgcolor": "#f1f5f9",
                "steps": [
                    {"range": [0, 60], "color": "#fee2e2"},
                    {"range": [60, 85], "color": "#fef3c7"},
                    {"range": [85, 100], "color": "#ccfbf1"},
                ],
            },
        )
    )
    return _style(figure, "Custom dataset readiness heuristic")


def readiness_categories_chart(readiness: dict[str, Any]) -> go.Figure | None:
    category_scores = readiness.get("category_scores", {})
    if not category_scores:
        return None
    figure = go.Figure(
        go.Bar(
            x=[item.get("score", 0) for item in category_scores.values()],
            y=[name.replace("_", " ").title() for name in category_scores],
            orientation="h",
            marker_color=_BLUE,
            text=[f"{item.get('score', 0):.1f}" for item in category_scores.values()],
            textposition="outside",
            customdata=[
                [item.get("weight", 0) * 100] for item in category_scores.values()
            ],
            hovertemplate="%{y}: %{x:.1f} (weight %{customdata[0]:.0f}%)<extra></extra>",
        )
    )
    figure.update_layout(
        xaxis={"range": [0, 110], "title": "Category score"},
        yaxis={"autorange": "reversed"},
    )
    return _style(figure, "Readiness category breakdown")
