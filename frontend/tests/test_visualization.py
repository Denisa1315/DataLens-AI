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
