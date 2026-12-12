import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from backend.config import PREVIEW_ROWS
from backend.services.feature_typing import infer_feature_types
from backend.utils.helpers import make_json_safe, scaled_mean_std, scaled_quantiles


def _finite_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    ).dropna()


def _finite_float(value: float | np.floating) -> float | None:
    numeric = float(value)
    return numeric if np.isfinite(numeric) else None


def analyze_dataset(
    dataframe: pd.DataFrame,
    include_preview: bool,
    feature_types: dict[str, dict] | None = None,
) -> dict:
    feature_types = feature_types or infer_feature_types(dataframe)
    numeric_columns = [
        str(column)
        for column in dataframe.columns
        if is_numeric_dtype(dataframe[column]) and not is_bool_dtype(dataframe[column])
    ]
    statistical_numeric_columns = list(
        dict.fromkeys(
            numeric_columns
            + [
                str(column)
                for column in dataframe.columns
                if feature_types[str(column)]["is_quantitative"]
            ]
        )
    )
    categorical_columns = [
        str(column) for column in dataframe.columns if str(column) not in numeric_columns
    ]

    descriptive_statistics: dict[str, dict] = {}
    statistics_warnings: dict[str, list[str]] = {}
    distributions: dict[str, dict] = {}
    box_plot_statistics: dict[str, dict] = {}
    for column in statistical_numeric_columns:
        values = _finite_numeric(dataframe[column])
        semantic_type = feature_types[str(column)]["semantic_type"]
        if values.empty:
            descriptive_statistics[column] = {
                name: None for name in ("count", "mean", "median", "std", "min", "max")
            }
            distributions[column] = {"counts": [], "bin_edges": []}
            if feature_types[str(column)]["is_quantitative"]:
                box_plot_statistics[column] = {
                    "count": 0,
                    "q1": None,
                    "median": None,
                    "q3": None,
                    "lower_whisker": None,
                    "upper_whisker": None,
                    "outlier_count": None,
                }
            continue

        mean, standard_deviation = scaled_mean_std(values)
        descriptive_statistics[column] = {
            "count": int(values.count()),
            "mean": _finite_float(mean),
            "median": _finite_float(scaled_quantiles(values, [0.5])[0]),
            "std": _finite_float(standard_deviation)
            if standard_deviation is not None
            else None,
            "min": _finite_float(values.min()),
            "max": _finite_float(values.max()),
        }
        undefined = [
            name
            for name in ("mean", "median", "std", "min", "max")
            if descriptive_statistics[column][name] is None
            and not (name == "std" and values.count() <= 1)
        ]
        if undefined:
            statistics_warnings[column] = [
                f"These statistics were undefined or outside the finite numeric range: "
                f"{', '.join(undefined)}."
            ]
        if feature_types[str(column)]["is_quantitative"]:
            q1, median, q3 = (
                float(value)
                for value in scaled_quantiles(values, [0.25, 0.5, 0.75])
            )
            interquartile_range = q3 - q1
            if not np.isfinite(interquartile_range):
                lower_whisker = upper_whisker = None
                outlier_count = None
            elif interquartile_range == 0:
                lower_whisker = upper_whisker = float(median)
                outlier_count = None
            else:
                lower_fence = q1 - 1.5 * interquartile_range
                upper_fence = q3 + 1.5 * interquartile_range
                if not np.isfinite(lower_fence) or not np.isfinite(upper_fence):
                    lower_whisker = upper_whisker = None
                    outlier_count = None
                else:
                    inliers = values[
                        (values >= lower_fence) & (values <= upper_fence)
                    ]
                    lower_whisker = float(inliers.min()) if not inliers.empty else None
                    upper_whisker = float(inliers.max()) if not inliers.empty else None
                    outlier_count = int(len(values) - len(inliers))
            box_plot_statistics[column] = {
                "count": int(values.count()),
                "q1": _finite_float(q1),
                "median": _finite_float(median),
                "q3": _finite_float(q3),
                "lower_whisker": lower_whisker,
                "upper_whisker": upper_whisker,
                "outlier_count": outlier_count,
                "outlier_analysis_applicable": True,
            }
            value_range = float(values.max()) - float(values.min())
            if not np.isfinite(value_range):
                distributions[column] = {
                    "counts": [],
                    "bin_edges": [],
                    "unavailable_reason": "The finite numeric range exceeds histogram limits.",
                }
                continue
            try:
                counts, edges = np.histogram(
                    values.to_numpy(),
                    bins=min(20, max(1, values.nunique())),
                )
            except (ValueError, OverflowError, FloatingPointError):
                distributions[column] = {
                    "counts": [],
                    "bin_edges": [],
                    "unavailable_reason": "Histogram bins are not representable for these values.",
                }
            else:
                if not np.isfinite(edges).all():
                    distributions[column] = {
                        "counts": [],
                        "bin_edges": [],
                        "unavailable_reason": "Histogram edges are not finite.",
                    }
                    continue
                distributions[column] = {
                    "counts": counts.tolist(),
                    "bin_edges": edges.tolist(),
                }
        elif semantic_type == "discrete":
            q1, median, q3 = (
                float(value)
                for value in scaled_quantiles(values, [0.25, 0.5, 0.75])
            )
            box_plot_statistics[column] = {
                "count": int(values.count()),
                "q1": _finite_float(q1),
                "median": _finite_float(median),
                "q3": _finite_float(q3),
                "lower_whisker": None,
                "upper_whisker": None,
                "outlier_count": None,
                "outlier_analysis_applicable": False,
                "outlier_analysis_unavailable_reason": (
                    "This low-cardinality integer feature may be an encoded category; "
                    "domain metadata is needed before interpreting numeric outliers."
                ),
            }
        elif semantic_type in {
            "binary",
            "identifier",
            "constant",
            "discrete",
            "categorical",
            "ordinal",
            "datetime",
        }:
            distributions[column] = {"counts": [], "bin_edges": []}

    result = {
        "rows": int(dataframe.shape[0]),
        "columns_count": int(dataframe.shape[1]),
        "columns": [str(column) for column in dataframe.columns],
        "column_types": {str(column): str(dtype) for column, dtype in dataframe.dtypes.items()},
        "semantic_feature_types": feature_types,
        "semantic_type_counts": {
            semantic_type: sum(
                item["semantic_type"] == semantic_type
                for item in feature_types.values()
            )
            for semantic_type in sorted(
                {item["semantic_type"] for item in feature_types.values()}
            )
        },
        "numerical_columns": numeric_columns,
        "analysis_numerical_columns": statistical_numeric_columns,
        "categorical_columns": categorical_columns,
        "unique_value_counts": {
            str(column): int(dataframe[column].nunique(dropna=False))
            for column in dataframe.columns
        },
        "descriptive_statistics": descriptive_statistics,
        "descriptive_statistics_warnings": statistics_warnings,
        "numerical_distributions": distributions,
        "numerical_boxplot_statistics": box_plot_statistics,
    }
    if include_preview:
        result["preview"] = dataframe.head(PREVIEW_ROWS).to_dict(orient="records")
    return make_json_safe(result)
