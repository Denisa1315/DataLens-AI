import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from backend.services.feature_typing import infer_feature_types
from backend.utils.helpers import scaled_quantiles


def analyze_quality(
    dataframe: pd.DataFrame,
    feature_types: dict[str, dict] | None = None,
) -> dict:
    feature_types = feature_types or infer_feature_types(dataframe)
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
        str(column) for column in dataframe.columns
        if feature_types[str(column)]["semantic_type"] == "constant"
    ]

    high_cardinality = []
    for column in dataframe.columns:
        if feature_types[str(column)]["semantic_type"] not in {"categorical", "ordinal"}:
            continue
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
        type_info = feature_types[str(column)]
        if type_info["semantic_type"] == "identifier":
            identifier_columns.append(
                {
                    "column": str(column),
                    "unique_count": type_info["unique_count"],
                    "unique_ratio": float(
                        type_info["unique_count"] / max(type_info["non_missing_count"], 1)
                    ),
                    "evidence": type_info["inference_evidence"],
                    "inference_confidence": type_info["inference_confidence"],
                }
            )

    near_constant_columns = []
    if rows >= 20:
        for column in dataframe.columns:
            if str(column) in constant_columns or str(column) in entirely_missing:
                continue
            counts = dataframe[column].value_counts(dropna=True)
            non_missing = int(counts.sum())
            if non_missing == 0:
                continue
            dominant_count = int(counts.iloc[0])
            dominant_percentage = dominant_count / non_missing * 100
            if dominant_percentage >= 95:
                near_constant_columns.append(
                    {
                        "column": str(column),
                        "dominant_value_count": dominant_count,
                        "non_missing_count": non_missing,
                        "dominant_percentage": float(dominant_percentage),
                    }
                )

    conflicting_duplicate_records = []
    for identifier in identifier_columns:
        column = identifier["column"]
        grouped = dataframe.groupby(column, dropna=True, sort=False, observed=True)
        conflicting_groups = 0
        affected_rows = 0
        for _, group in grouped:
            if len(group) < 2:
                continue
            remaining = group.drop(columns=[column]).drop_duplicates()
            if len(remaining) > 1:
                conflicting_groups += 1
                affected_rows += len(group)
        if conflicting_groups:
            conflicting_duplicate_records.append(
                {
                    "column": column,
                    "conflicting_groups": conflicting_groups,
                    "affected_rows": affected_rows,
                }
            )

    infinite_values = {}
    outliers = {}
    numeric_columns = [
        column
        for column in dataframe.columns
        if (
            feature_types[str(column)]["is_quantitative"]
            or (
                is_numeric_dtype(dataframe[column])
                and not is_bool_dtype(dataframe[column])
            )
        )
    ]
    for column in numeric_columns:
        values = pd.to_numeric(dataframe[column], errors="coerce")
        infinite_count = int(np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).sum())
        if infinite_count:
            infinite_values[str(column)] = infinite_count

        if not feature_types[str(column)]["is_quantitative"]:
            continue
        finite = values.replace([np.inf, -np.inf], np.nan).dropna()
        if finite.empty:
            outliers[str(column)] = {
                "count": 0,
                "percentage": 0.0,
                "lower_bound": None,
                "upper_bound": None,
                "reason": "No finite values are available.",
            }
            continue
        first_quartile, third_quartile = (
            float(value) for value in scaled_quantiles(finite, [0.25, 0.75])
        )
        spread = third_quartile - first_quartile
        if not np.isfinite(spread):
            outliers[str(column)] = {
                "count": None,
                "percentage": None,
                "lower_bound": None,
                "upper_bound": None,
                "reason": "The IQR exceeds finite numeric range; outlier bounds are unavailable.",
            }
            continue
        if spread == 0:
            outliers[str(column)] = {
                "count": None,
                "percentage": None,
                "lower_bound": None,
                "upper_bound": None,
                "reason": "IQR is zero; the usual 1.5×IQR rule is not informative.",
            }
            continue
        lower_bound = first_quartile - 1.5 * spread
        upper_bound = third_quartile + 1.5 * spread
        if not np.isfinite(lower_bound) or not np.isfinite(upper_bound):
            outliers[str(column)] = {
                "count": None,
                "percentage": None,
                "lower_bound": None,
                "upper_bound": None,
                "reason": "IQR fences exceed finite numeric range; outlier bounds are unavailable.",
            }
            continue
        outlier_count = int(((finite < lower_bound) | (finite > upper_bound)).sum())
        outliers[str(column)] = {
            "count": outlier_count,
            "percentage": float(outlier_count / len(finite) * 100),
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound),
            "reason": "Potential statistical outliers under the 1.5×IQR rule; not proof of invalid data.",
        }

    return {
        "feature_types": feature_types,
        "missing_values": missing_by_column,
        "overall_missing_cell_percentage": float(
            missing_cells / max(rows * columns, 1) * 100
        ),
        "duplicate_rows": duplicate_rows,
        "duplicate_percentage": float(duplicate_rows / max(rows, 1) * 100),
        "constant_columns": constant_columns,
        "entirely_missing_columns": entirely_missing,
        "near_constant_columns": near_constant_columns,
        "conflicting_duplicate_records": conflicting_duplicate_records,
        "high_cardinality_categorical_columns": high_cardinality,
        "identifier_columns": identifier_columns,
        "infinite_values": infinite_values,
        "potential_outliers_iqr": outliers,
    }
