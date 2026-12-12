import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression


def _is_categorical(series: pd.Series) -> bool:
    return not is_numeric_dtype(series) or is_bool_dtype(series)


def _encoded_features(
    dataframe: pd.DataFrame, target_column: str, valid_rows: pd.Series
) -> tuple[np.ndarray, list[str], list[bool]]:
    columns: list[str] = []
    discrete_features: list[bool] = []
    encoded: list[np.ndarray] = []

    for column in dataframe.columns:
        if column == target_column:
            continue
        series = dataframe.loc[valid_rows, column]
        categorical = _is_categorical(series)
        if categorical:
            codes, uniques = pd.factorize(
                series.astype("object"), sort=False, use_na_sentinel=False
            )
            if len(uniques) <= 1:
                continue
            encoded.append(codes.astype(float))
            discrete_features.append(True)
        else:
            values = pd.to_numeric(series, errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            if values.notna().sum() == 0:
                continue
            median = float(values.median())
            filled = values.fillna(median).to_numpy(dtype=float)
            if np.unique(filled).size <= 1:
                continue
            encoded.append(filled)
            discrete_features.append(False)
        columns.append(str(column))

    if not encoded:
        return np.empty((int(valid_rows.sum()), 0)), [], []
    return np.column_stack(encoded), columns, discrete_features


def analyze_features(
    dataframe: pd.DataFrame, target_column: str, problem_type: str
) -> dict:
    numeric = [
        column
        for column in dataframe.select_dtypes(include="number").columns
        if column != target_column and not is_bool_dtype(dataframe[column])
    ]
    numeric_values = dataframe[numeric].replace([np.inf, -np.inf], np.nan)
    correlation = numeric_values.corr().replace([np.inf, -np.inf], np.nan)
    correlation_matrix = {
        str(column): {str(row): correlation.loc[row, column] for row in correlation.index}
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
    if problem_type == "regression":
        valid_rows &= np.isfinite(pd.to_numeric(target, errors="coerce").to_numpy(dtype=float))
    X, feature_names, discrete_features = _encoded_features(
        dataframe, target_column, valid_rows
    )
    y = target.loc[valid_rows]
    mutual_information = []
    mutual_information_note = (
        "Mutual information describes univariate statistical association; it is not "
        "predictive importance and does not establish causation."
    )
    skipped_reason = None

    if X.shape[1] == 0:
        skipped_reason = "No non-constant, analyzable input features are available."
    elif len(y) < 4:
        skipped_reason = "At least four usable target rows are required for mutual information."
    else:
        try:
            if problem_type == "classification":
                encoded_target, _ = pd.factorize(y, sort=True)
                scores = mutual_info_classif(
                    X,
                    encoded_target,
                    discrete_features=np.asarray(discrete_features, dtype=bool),
                    random_state=42,
                )
            else:
                scores = mutual_info_regression(
                    X,
                    y.to_numpy(dtype=float),
                    discrete_features=np.asarray(discrete_features, dtype=bool),
                    random_state=42,
                )
            mutual_information = [
                {"feature": feature, "score": float(score)}
                for feature, score in zip(feature_names, scores, strict=True)
            ]
            mutual_information.sort(key=lambda item: item["score"], reverse=True)
        except (ValueError, RuntimeError) as error:
            skipped_reason = f"Mutual information could not be calculated: {error}"

    return {
        "numerical_correlation_matrix": correlation_matrix,
        "highly_correlated_feature_pairs": highly_correlated_pairs,
        "mutual_information": mutual_information,
        "mutual_information_note": mutual_information_note,
        "mutual_information_skipped_reason": skipped_reason,
        "usable_target_rows": int(valid_rows.sum()),
        "excluded_target_rows": int((~valid_rows).sum()),
        "constant_or_unusable_features_excluded": [
            str(column)
            for column in dataframe.columns
            if column != target_column
            and (
                dataframe[column].dropna().nunique() <= 1
                or (
                    is_numeric_dtype(dataframe[column])
                    and pd.to_numeric(dataframe[column], errors="coerce")
                    .replace([np.inf, -np.inf], np.nan)
                    .dropna()
                    .empty
                )
            )
        ],
    }
