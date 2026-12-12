import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from backend.utils.helpers import scaled_mean_std, scaled_quantiles


def analyze_target(dataframe: pd.DataFrame, target_column: str, problem_type: str) -> dict:
    target = dataframe[target_column]
    missing_count = int(target.isna().sum())
    observed = target.dropna()
    warnings = []

    if missing_count:
        warnings.append(
            f"{missing_count} target value(s) are missing and excluded from target statistics."
        )

    if problem_type == "classification":
        non_finite_count = 0
        if is_numeric_dtype(target.dtype):
            finite_mask = np.isfinite(
                pd.to_numeric(observed, errors="coerce").to_numpy(dtype=float)
            )
            non_finite_count = int((~finite_mask).sum())
            observed = observed.loc[finite_mask]
            if non_finite_count:
                warnings.append(
                    f"{non_finite_count} non-finite target value(s) are excluded from classification counts."
                )
        counts = observed.value_counts(dropna=True)
        total = int(counts.sum())
        records = [
            {
                "class": label,
                "count": int(count),
                "percentage": float(count / total * 100),
            }
            for label, count in counts.items()
        ]
        if not total:
            warnings.append("No usable class labels remain after excluding missing values.")
        elif int(counts.min()) < 2:
            warnings.append("At least one class has fewer than two samples.")
        rare_classes = int((counts < 5).sum())
        if rare_classes:
            warnings.append(
                f"{rare_classes} class(es) have fewer than five samples; stratified validation may be limited."
            )
        return {
            "problem_type": problem_type,
            "target_column": target_column,
            "missing_target_values": missing_count,
            "non_finite_target_values": non_finite_count,
            "class_counts": records,
            "majority_class": counts.index[0] if total else None,
            "minority_class": counts.index[-1] if total else None,
            "imbalance_ratio": (
                float(counts.max() / counts.min()) if total else None
            ),
            "warnings": warnings,
        }

    numeric = pd.to_numeric(observed, errors="coerce")
    finite = numeric[np.isfinite(numeric.to_numpy(dtype=float))]
    non_finite_count = int(len(observed) - len(finite))
    if non_finite_count:
        warnings.append(
            f"{non_finite_count} non-finite target value(s) are excluded from regression statistics."
        )

    if finite.empty:
        warnings.append("No finite regression target values remain for summary statistics.")
        distribution = {
            "count": 0,
            "mean": None,
            "median": None,
            "standard_deviation": None,
            "skewness": None,
            "minimum": None,
            "maximum": None,
        }
        outlier_summary = {
            "count": None,
            "percentage": None,
            "lower_bound": None,
            "upper_bound": None,
            "reason": "No finite target values are available.",
        }
    else:
        first_quartile, third_quartile = (
            float(value) for value in scaled_quantiles(finite, [0.25, 0.75])
        )
        spread = third_quartile - first_quartile
        if not np.isfinite(spread):
            outlier_summary = {
                "count": None,
                "percentage": None,
                "lower_bound": None,
                "upper_bound": None,
                "reason": "The IQR exceeds finite numeric range; outlier bounds are unavailable.",
            }
        elif spread == 0:
            outlier_summary = {
                "count": None,
                "percentage": None,
                "lower_bound": None,
                "upper_bound": None,
                "reason": "IQR is zero; the usual 1.5×IQR rule is not informative.",
            }
        else:
            lower_bound = first_quartile - 1.5 * spread
            upper_bound = third_quartile + 1.5 * spread
            if not np.isfinite(lower_bound) or not np.isfinite(upper_bound):
                outlier_summary = {
                    "count": None,
                    "percentage": None,
                    "lower_bound": None,
                    "upper_bound": None,
                    "reason": "IQR fences exceed finite numeric range; outlier bounds are unavailable.",
                }
            else:
                outlier_count = int(((finite < lower_bound) | (finite > upper_bound)).sum())
                outlier_summary = {
                    "count": outlier_count,
                    "percentage": float(outlier_count / len(finite) * 100),
                    "lower_bound": float(lower_bound),
                    "upper_bound": float(upper_bound),
                    "reason": "Potential statistical outliers under the 1.5×IQR rule; not proof of invalid data.",
                }
        mean, standard_deviation = scaled_mean_std(finite)
        scale = max(float(np.max(np.abs(finite.to_numpy(dtype=float)))), 1.0)
        normalized_target = finite / scale
        skew_value = (
            float(normalized_target.skew()) if finite.nunique() > 2 else float("nan")
        )
        skewness = skew_value if np.isfinite(skew_value) else None
        distribution = {
            "count": int(finite.count()),
            "mean": mean,
            "median": float(scaled_quantiles(finite, [0.5])[0]),
            "standard_deviation": standard_deviation,
            "skewness": skewness,
            "minimum": float(finite.min()),
            "maximum": float(finite.max()),
        }
    return {
        "problem_type": problem_type,
        "target_column": target_column,
        "missing_target_values": missing_count,
        "non_finite_target_values": non_finite_count,
        "distribution": distribution,
        "potential_outliers_iqr": outlier_summary,
        "warnings": warnings,
    }
