import re

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

_IDENTIFIER_NAME = re.compile(r"(^id$|(?:^|[_\s])id(?:$|[_\s])|_id$)", re.IGNORECASE)


def analyze_quality(dataframe: pd.DataFrame) -> dict:
    rows, columns = dataframe.shape
    missing_by_column = {
        str(column): {
            "count": int(dataframe[column].isna().sum()),
            "percentage": float(dataframe[column].isna().mean() * 100),
        }
        for column in dataframe.columns
    }
    missing_cells = int(dataframe.isna().sum().sum())
    duplicate_rows = int(dataframe.duplicated().sum())

    entirely_missing = [
        str(column) for column in dataframe.columns if dataframe[column].isna().all()
    ]
    constant_columns = [
        str(column)
        for column in dataframe.columns
        if column not in entirely_missing and dataframe[column].nunique(dropna=True) <= 1
    ]

    categorical_columns = [
        column
        for column in dataframe.columns
        if not is_numeric_dtype(dataframe[column]) or is_bool_dtype(dataframe[column])
    ]
    high_cardinality = []
    for column in categorical_columns:
        unique_count = int(dataframe[column].nunique(dropna=True))
        non_missing = int(dataframe[column].notna().sum())
        if unique_count > 50 or (unique_count > 20 and unique_count / max(non_missing, 1) > 0.5):
            high_cardinality.append(
                {
                    "column": str(column),
                    "unique_count": unique_count,
                    "unique_percentage": float(unique_count / max(non_missing, 1) * 100),
                }
            )

    identifier_columns = []
    for column in dataframe.columns:
        non_missing = int(dataframe[column].notna().sum())
        unique_count = int(dataframe[column].nunique(dropna=True))
        unique_ratio = unique_count / max(non_missing, 1)
        if _IDENTIFIER_NAME.search(str(column)) or (unique_count >= 10 and unique_ratio >= 0.98):
            identifier_columns.append(
                {
                    "column": str(column),
                    "unique_count": unique_count,
                    "unique_ratio": float(unique_ratio),
                }
            )

    infinite_values = {}
    outliers = {}
    numeric_columns = [
        column
        for column in dataframe.columns
        if is_numeric_dtype(dataframe[column]) and not is_bool_dtype(dataframe[column])
    ]
    for column in numeric_columns:
        values = pd.to_numeric(dataframe[column], errors="coerce")
        infinite_count = int(np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).sum())
        if infinite_count:
            infinite_values[str(column)] = infinite_count

        finite = values.replace([np.inf, -np.inf], np.nan).dropna()
        if finite.empty:
            outliers[str(column)] = {"count": 0, "percentage": 0.0, "lower_bound": None, "upper_bound": None}
            continue
        first_quartile, third_quartile = finite.quantile([0.25, 0.75])
        spread = third_quartile - first_quartile
        lower_bound = first_quartile - 1.5 * spread
        upper_bound = third_quartile + 1.5 * spread
        outlier_count = int(((finite < lower_bound) | (finite > upper_bound)).sum())
        outliers[str(column)] = {
            "count": outlier_count,
            "percentage": float(outlier_count / len(finite) * 100),
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound),
        }

    return {
        "missing_values": missing_by_column,
        "overall_missing_cell_percentage": float(
            missing_cells / max(rows * columns, 1) * 100
        ),
        "duplicate_rows": duplicate_rows,
        "duplicate_percentage": float(duplicate_rows / max(rows, 1) * 100),
        "constant_columns": constant_columns,
        "entirely_missing_columns": entirely_missing,
        "high_cardinality_categorical_columns": high_cardinality,
        "identifier_columns": identifier_columns,
        "infinite_values": infinite_values,
        "potential_outliers_iqr": outliers,
    }
