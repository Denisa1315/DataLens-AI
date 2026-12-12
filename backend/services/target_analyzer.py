import numpy as np
import pandas as pd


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
        if int(counts.min()) < 2:
            warnings.append("At least one class has fewer than two samples.")
        return {
            "problem_type": problem_type,
            "target_column": target_column,
            "missing_target_values": missing_count,
            "class_counts": records,
            "majority_class": counts.index[0],
            "minority_class": counts.index[-1],
            "imbalance_ratio": float(counts.max() / counts.min()),
            "warnings": warnings,
        }

    numeric = pd.to_numeric(observed, errors="coerce")
    finite = numeric[np.isfinite(numeric.to_numpy(dtype=float))]
    non_finite_count = int(len(observed) - len(finite))
    if non_finite_count:
        warnings.append(
            f"{non_finite_count} non-finite target value(s) are excluded from regression statistics."
        )

    first_quartile, third_quartile = finite.quantile([0.25, 0.75])
    spread = third_quartile - first_quartile
    lower_bound = first_quartile - 1.5 * spread
    upper_bound = third_quartile + 1.5 * spread
    outlier_count = int(((finite < lower_bound) | (finite > upper_bound)).sum())
    return {
        "problem_type": problem_type,
        "target_column": target_column,
        "missing_target_values": missing_count,
        "non_finite_target_values": non_finite_count,
        "distribution": {
            "count": int(finite.count()),
            "mean": float(finite.mean()),
            "median": float(finite.median()),
            "standard_deviation": float(finite.std()) if finite.count() > 1 else None,
            "skewness": float(finite.skew()) if finite.nunique() > 2 else 0.0,
            "minimum": float(finite.min()),
            "maximum": float(finite.max()),
        },
        "potential_outliers_iqr": {
            "count": outlier_count,
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound),
        },
        "warnings": warnings,
    }
