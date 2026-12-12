from frontend import visualization


def test_missing_value_chart_reflects_backend_counts() -> None:
    figure = visualization.missing_values_chart(
        {
            "missing_values": {
                "age": {"count": 2, "percentage": 20},
                "region": {"count": 0, "percentage": 0},
            }
        }
    )

    assert figure is not None
    assert list(figure.data[0].x) == [2]
    assert list(figure.data[0].y) == ["age"]


def test_classification_chart_uses_backend_class_counts() -> None:
    figure = visualization.classification_chart(
        {
            "class_counts": [
                {"class": "no", "count": 8, "percentage": 80},
                {"class": "yes", "count": 2, "percentage": 20},
            ]
        }
    )

    assert figure is not None
    assert list(figure.data[0].x) == ["no", "yes"]
    assert list(figure.data[0].y) == [8, 2]


def test_classification_chart_combines_rare_tail_without_losing_counts() -> None:
    classes = [
        {"class": f"class_{index}", "count": index + 1, "percentage": index + 1}
        for index in range(25)
    ]
    figure = visualization.classification_chart({"class_counts": classes})

    assert figure is not None
    assert len(figure.data[0].x) == visualization.MAX_CLASS_DISPLAY + 1
    assert figure.data[0].x[-1] == "Other classes"
    assert figure.data[0].y[-1] == sum(item["count"] for item in classes[20:])


def test_histogram_uses_backend_bins_and_empty_data_is_handled() -> None:
    figure = visualization.numerical_distribution_chart(
        {"target": {"counts": [2, 3], "bin_edges": [0, 5, 10]}}, "target"
    )
    assert figure is not None
    assert list(figure.data[0].y) == [2, 3]
    assert (
        visualization.numerical_distribution_chart(
            {"target": {"counts": [], "bin_edges": []}}, "target"
        )
        is None
    )


def test_box_plot_handles_zero_whisker_and_constant_values() -> None:
    figure = visualization.numerical_boxplot_chart(
        {
            "constant": {
                "q1": 0,
                "median": 0,
                "q3": 0,
                "lower_whisker": 0,
                "upper_whisker": 0,
                "outlier_count": 0,
                "count": 4,
            }
        }
    )

    assert figure is not None
    assert list(figure.data[0].lowerfence) == [0]
    assert list(figure.data[0].upperfence) == [0]


def test_empty_correlation_and_readiness_categories_are_handled() -> None:
    assert visualization.correlation_heatmap({}) is None
    assert visualization.readiness_categories_chart({}) is None
    gauge = visualization.readiness_gauge({"score": 72})
    assert gauge.data[0].value == 72


def test_correlation_chart_limits_rendered_axes_for_wide_summaries() -> None:
    columns = [f"feature_{index}" for index in range(40)]
    matrix = {
        column: {row: 1.0 if column == row else 0.1 for row in columns}
        for column in columns
    }

    figure = visualization.correlation_heatmap(matrix)

    assert figure is not None
    assert len(figure.data[0].x) == visualization.MAX_CORRELATION_DISPLAY
    assert len(figure.data[0].y) == visualization.MAX_CORRELATION_DISPLAY
