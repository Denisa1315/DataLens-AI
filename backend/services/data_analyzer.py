import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from backend.config import PREVIEW_ROWS
from backend.utils.helpers import make_json_safe


def _finite_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()


def analyze_dataset(dataframe: pd.DataFrame, include_preview: bool) -> dict:
    numeric_columns = [
        str(column)
        for column in dataframe.columns
        if is_numeric_dtype(dataframe[column]) and not is_bool_dtype(dataframe[column])
    ]
    categorical_columns = [
        str(column) for column in dataframe.columns if str(column) not in numeric_columns
    ]

    descriptive_statistics: dict[str, dict] = {}
    distributions: dict[str, dict] = {}
    box_plot_statistics: dict[str, dict] = {}
    for column in numeric_columns:
        values = _finite_numeric(dataframe[column])
        if values.empty:
            descriptive_statistics[column] = {
                name: None for name in ("count", "mean", "median", "std", "min", "max")
            }
            distributions[column] = {"counts": [], "bin_edges": []}
            box_plot_statistics[column] = {
                "count": 0,
                "q1": None,
                "median": None,
                "q3": None,
                "lower_whisker": None,
                "upper_whisker": None,
                "outlier_count": 0,
            }
            continue

        q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
        interquartile_range = q3 - q1
        lower_fence = q1 - 1.5 * interquartile_range
        upper_fence = q3 + 1.5 * interquartile_range
        inliers = values[(values >= lower_fence) & (values <= upper_fence)]
        descriptive_statistics[column] = {
            "count": int(values.count()),
            "mean": float(values.mean()),
            "median": float(median),
            "std": float(values.std()) if values.count() > 1 else None,
            "min": float(values.min()),
            "max": float(values.max()),
        }
        box_plot_statistics[column] = {
            "count": int(values.count()),
            "q1": float(q1),
            "median": float(median),
            "q3": float(q3),
            "lower_whisker": float(inliers.min()) if not inliers.empty else None,
            "upper_whisker": float(inliers.max()) if not inliers.empty else None,
            "outlier_count": int(len(values) - len(inliers)),
        }
        counts, edges = np.histogram(values.to_numpy(), bins=min(20, max(1, values.nunique())))
        distributions[column] = {
            "counts": counts.tolist(),
            "bin_edges": edges.tolist(),
        }

    result = {
        "rows": int(dataframe.shape[0]),
        "columns_count": int(dataframe.shape[1]),
        "columns": [str(column) for column in dataframe.columns],
        "column_types": {str(column): str(dtype) for column, dtype in dataframe.dtypes.items()},
        "numerical_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "unique_value_counts": {
            str(column): int(dataframe[column].nunique(dropna=False))
            for column in dataframe.columns
        },
        "descriptive_statistics": descriptive_statistics,
        "numerical_distributions": distributions,
        "numerical_boxplot_statistics": box_plot_statistics,
    }
    if include_preview:
        result["preview"] = dataframe.head(PREVIEW_ROWS).to_dict(orient="records")
    return make_json_safe(result)
