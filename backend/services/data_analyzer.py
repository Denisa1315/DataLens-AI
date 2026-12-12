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
    for column in numeric_columns:
        values = _finite_numeric(dataframe[column])
        if values.empty:
            descriptive_statistics[column] = {
                name: None for name in ("count", "mean", "median", "std", "min", "max")
            }
            distributions[column] = {"counts": [], "bin_edges": []}
            continue

        descriptive_statistics[column] = {
            "count": int(values.count()),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "std": float(values.std()) if values.count() > 1 else None,
            "min": float(values.min()),
            "max": float(values.max()),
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
    }
    if include_preview:
        result["preview"] = dataframe.head(PREVIEW_ROWS).to_dict(orient="records")
    return make_json_safe(result)
