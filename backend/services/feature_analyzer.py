import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from backend.services.feature_typing import infer_feature_types

MAX_CORRELATION_FEATURES = 100
MAX_MUTUAL_INFORMATION_FEATURES = 250
MAX_MUTUAL_INFORMATION_ROWS = 50_000


def _encode_features(
    dataframe: pd.DataFrame,
    target_column: str,
    feature_types: dict[str, dict],
) -> tuple[np.ndarray, list[str], list[bool]]:
    columns: list[str] = []
    discrete_features: list[bool] = []
    encoded: list[np.ndarray] = []

    candidates = [
        column
        for column in dataframe.columns
        if str(column) != target_column
        and feature_types[str(column)]["semantic_type"]
        not in {"constant", "entirely_missing", "identifier"}
    ][:MAX_MUTUAL_INFORMATION_FEATURES]

    for column in candidates:
        name = str(column)
        info = feature_types[name]
        semantic_type = info["semantic_type"]
        series = dataframe[column]
        if semantic_type == "datetime":
            values = pd.to_datetime(
                series, format="mixed", errors="coerce", utc=True
            )
            numeric_values = pd.Series(
                values.astype("int64").astype(float) / 1_000_000_000,
                index=series.index,
            ).where(values.notna())
            categorical = False
        elif info["is_quantitative"]:
            numeric_values = pd.to_numeric(series, errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            categorical = semantic_type == "discrete"
        elif semantic_type == "discrete":
            numeric_values = pd.to_numeric(series, errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            unique_ratio = info["unique_count"] / max(info["non_missing_count"], 1)
            categorical = unique_ratio < 0.8
        elif semantic_type == "binary" and (
            is_numeric_dtype(series.dtype) or is_bool_dtype(series.dtype)
        ):
            numeric_values = pd.to_numeric(series, errors="coerce")
            categorical = True
        else:
            categorical = True
            numeric_values = None

        if categorical:
            codes, uniques = pd.factorize(
                series.astype("object"), sort=False, use_na_sentinel=False
            )
            if len(uniques) <= 1:
                continue
            values = codes.astype(float)
            discrete_features.append(True)
        else:
            if numeric_values is None:
                continue
            finite_count = int(numeric_values.notna().sum())
            if finite_count == 0:
                continue
            filled = numeric_values.fillna(float(numeric_values.median()))
            values = filled.to_numpy(dtype=float)
            if np.unique(values).size <= 1:
                continue
            discrete_features.append(semantic_type == "discrete")

        encoded.append(values)
        columns.append(name)

    if not encoded:
        return np.empty((len(dataframe), 0)), [], []
    return np.column_stack(encoded), columns, discrete_features


def analyze_features(
    dataframe: pd.DataFrame,
    target_column: str,
    problem_type: str,
    feature_types: dict[str, dict] | None = None,
) -> dict:
    feature_types = feature_types or infer_feature_types(dataframe)
    numerical_candidates = [
        column
        for column in dataframe.columns
        if feature_types[str(column)]["semantic_type"]
        not in {"identifier", "constant", "entirely_missing"}
        and (
            (
                is_numeric_dtype(dataframe[column])
                and not is_bool_dtype(dataframe[column])
            )
            or feature_types[str(column)]["is_quantitative"]
        )
    ]
    numeric = numerical_candidates[:MAX_CORRELATION_FEATURES]
    numeric_values = dataframe[numeric].apply(
        pd.to_numeric, errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)
    correlation = numeric_values.corr().replace([np.inf, -np.inf], np.nan)
    correlation_matrix = {
        str(column): {
            str(row): (
                float(correlation.loc[row, column])
                if pd.notna(correlation.loc[row, column])
                else None
            )
            for row in correlation.index
        }
        for column in correlation.columns
    }
    highly_correlated_pairs = []
    for left_index, left in enumerate(correlation.columns):
        for right in correlation.columns[left_index + 1 :]:
            value = correlation.loc[left, right]
            if pd.notna(value) and abs(float(value)) >= 0.9:
                highly_correlated_pairs.append(
                    {
                        "feature_1": str(left),
                        "feature_2": str(right),
                        "correlation": float(value),
                    }
                )

    target = dataframe[target_column]
    valid_rows = target.notna()
    if is_numeric_dtype(target.dtype):
        valid_rows &= np.isfinite(
            pd.to_numeric(target, errors="coerce").to_numpy(dtype=float)
        )
    if problem_type == "regression":
        numeric_target = pd.to_numeric(target, errors="coerce")
        valid_rows &= np.isfinite(numeric_target.to_numpy(dtype=float))

    eligible_features = [
        column
        for column in dataframe.columns
        if str(column) != target_column
        and feature_types[str(column)]["semantic_type"]
        not in {"constant", "entirely_missing", "identifier"}
    ]
    selected_features = eligible_features[:MAX_MUTUAL_INFORMATION_FEATURES]
    feature_frame = dataframe.loc[valid_rows, selected_features]
    usable_target_rows = int(valid_rows.sum())
    sampled = False
    if len(feature_frame) > MAX_MUTUAL_INFORMATION_ROWS:
        rng = np.random.default_rng(42)
        selected_rows = np.sort(
            rng.choice(
                len(feature_frame), size=MAX_MUTUAL_INFORMATION_ROWS, replace=False
            )
        )
        feature_frame = feature_frame.iloc[selected_rows]
        sampled = True

    encoded_matrix, feature_names, discrete_features = _encode_features(
        feature_frame, target_column, feature_types
    )
    sampled_target = target.loc[feature_frame.index]
    if problem_type == "regression":
        sampled_target = pd.to_numeric(sampled_target, errors="coerce")
    mutual_information = []
    skipped_reason = None

    if encoded_matrix.shape[1] == 0:
        skipped_reason = "No non-constant, analyzable input features are available."
    elif len(sampled_target) < 4:
        skipped_reason = (
            "At least four usable target rows are required for mutual information."
        )
    else:
        try:
            if problem_type == "classification":
                encoded_target, _ = pd.factorize(sampled_target, sort=False)
                scores = mutual_info_classif(
                    encoded_matrix,
                    encoded_target,
                    discrete_features=np.asarray(discrete_features, dtype=bool),
                    random_state=42,
                )
            else:
                scores = mutual_info_regression(
                    encoded_matrix,
                    sampled_target.to_numpy(dtype=float),
                    discrete_features=np.asarray(discrete_features, dtype=bool),
                    random_state=42,
                )
            mutual_information = [
                {"feature": feature, "score": float(score)}
                for feature, score in zip(feature_names, scores, strict=True)
            ]
            mutual_information.sort(key=lambda item: item["score"], reverse=True)
        except (ValueError, TypeError, RuntimeError, FloatingPointError) as error:
            skipped_reason = (
                f"Mutual information could not be calculated "
                f"({type(error).__name__}): {error}"
            )

    analyzed_feature_names = set(feature_names)
    return {
        "numerical_correlation_matrix": correlation_matrix,
        "correlation_features_omitted": [
            str(column) for column in numerical_candidates[MAX_CORRELATION_FEATURES:]
        ],
        "highly_correlated_feature_pairs": highly_correlated_pairs,
        "mutual_information": mutual_information,
        "mutual_information_note": (
            "Mutual information is univariate statistical association, not proof "
            "of predictive value, causal effect, or that a feature is useful or useless."
        ),
        "mutual_information_skipped_reason": skipped_reason,
        "mutual_information_features_omitted": [
            str(column)
            for column in eligible_features[MAX_MUTUAL_INFORMATION_FEATURES:]
        ],
        "mutual_information_rows_sampled": sampled,
        "mutual_information_sampled_rows": int(len(sampled_target)),
        "usable_target_rows": usable_target_rows,
        "excluded_target_rows": int((~valid_rows).sum()),
        "constant_or_unusable_features_excluded": [
            str(column)
            for column in dataframe.columns
            if str(column) != target_column
            and feature_types[str(column)]["semantic_type"]
            in {"constant", "entirely_missing"}
        ],
        "identifier_features_excluded": [
            str(column)
            for column in dataframe.columns
            if str(column) != target_column
            and feature_types[str(column)]["semantic_type"] == "identifier"
        ],
        "features_without_mutual_information": [
            str(column)
            for column in selected_features
            if str(column) not in analyzed_feature_names
        ],
    }
