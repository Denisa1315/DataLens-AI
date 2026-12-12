import re
import uuid
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_integer_dtype,
    is_numeric_dtype,
)

_IDENTIFIER_NAME = re.compile(
    r"(^id$|(?:^|[_\s])id(?:$|[_\s])|_id$|identifier|record[_\s-]?key)",
    re.IGNORECASE,
)
_DATE_SHAPE = re.compile(
    r"^\s*(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})"
    r"(?:[T\s].*)?\s*$"
)


def _looks_like_datetime(series: pd.Series) -> bool:
    if is_datetime64_any_dtype(series.dtype):
        return True
    if not (
        pd.api.types.is_object_dtype(series.dtype)
        or pd.api.types.is_string_dtype(series.dtype)
        or isinstance(series.dtype, pd.CategoricalDtype)
    ):
        return False

    sample = series.dropna().astype(str).head(500)
    if len(sample) < 2:
        return False
    shaped = sample.map(lambda value: bool(_DATE_SHAPE.match(value)))
    if shaped.mean() < 0.8:
        return False
    parsed = pd.to_datetime(sample, format="mixed", errors="coerce", utc=True)
    return bool(parsed.notna().mean() >= 0.9)


def _uuid_ratio(series: pd.Series) -> float:
    values = series.dropna().astype(str).head(500)
    if values.empty:
        return 0.0
    valid = 0
    for value in values:
        try:
            uuid.UUID(value)
        except (ValueError, AttributeError):
            continue
        valid += 1
    return valid / len(values)


def _sequential_integer_signal(values: pd.Series, unique_count: int) -> bool:
    finite = pd.to_numeric(values, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    ).dropna()
    if unique_count < 10 or finite.nunique() != unique_count:
        return False
    if not np.all(np.equal(np.mod(finite.to_numpy(dtype=float), 1), 0)):
        return False
    ordered = np.sort(finite.to_numpy(dtype=float))
    return bool(
        ordered[0] in {0.0, 1.0}
        and ordered[-1] - ordered[0] + 1 == unique_count
        and np.all(np.diff(ordered) == 1)
    )


def _identifier_evidence(
    name: str, series: pd.Series, unique_count: int, non_missing_count: int
) -> list[str]:
    if non_missing_count == 0:
        return []
    unique_ratio = unique_count / non_missing_count
    evidence: list[str] = []
    has_identifier_name = bool(_IDENTIFIER_NAME.search(name))
    if has_identifier_name and unique_count >= 2:
        evidence.append("column name resembles an identifier")
        evidence.append("multiple distinct observed values are present")
        return evidence
    if unique_ratio < 0.9:
        return []
    if _uuid_ratio(series) >= 0.8:
        evidence.append("values predominantly match UUID syntax")
    if _sequential_integer_signal(series, unique_count):
        evidence.append("values form a consecutive integer sequence")
    if unique_ratio >= 0.98:
        evidence.append("at least 98% of observed values are unique")
    return evidence if len(evidence) >= 2 else []


def infer_feature_types(dataframe: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Infer semantic roles without replacing or coercing the uploaded columns."""
    inferred: dict[str, dict[str, Any]] = {}
    for column in dataframe.columns:
        name = str(column)
        series = dataframe[column]
        observed = series.dropna()
        unique_count = int(observed.nunique(dropna=True))
        non_missing_count = int(len(observed))
        raw_numeric = is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype)

        semantic_type = "categorical"
        confidence = "medium"
        evidence: list[str] = []
        is_quantitative = False

        if non_missing_count == 0:
            semantic_type = "entirely_missing"
            confidence = "high"
            evidence.append("column contains no observed values")
        elif unique_count <= 1:
            semantic_type = "constant"
            confidence = "high"
            evidence.append("column has at most one observed value")
        elif (
            isinstance(series.dtype, pd.CategoricalDtype)
            and series.dtype.ordered
        ):
            semantic_type = "ordinal"
            confidence = "high"
            evidence.append("pandas dtype declares an ordered category")
        elif _looks_like_datetime(series):
            semantic_type = "datetime"
            confidence = "high" if is_datetime64_any_dtype(series.dtype) else "medium"
            evidence.append(
                "datetime dtype" if is_datetime64_any_dtype(series.dtype)
                else "date-shaped strings parse consistently as datetimes"
            )
        elif is_bool_dtype(series.dtype) or (
            unique_count == 2
            and (
                not raw_numeric
                or set(observed.unique()).issubset({0, 1, -1})
            )
        ):
            semantic_type = "binary"
            confidence = "medium"
            evidence.append("column has exactly two observed values")
        else:
            numeric_values = pd.to_numeric(observed, errors="coerce")
            numeric_parse_ratio = (
                float(numeric_values.notna().mean()) if len(numeric_values) else 0.0
            )
            numeric_like = raw_numeric or numeric_parse_ratio >= 0.95
            if numeric_like:
                identifier_evidence = _identifier_evidence(
                    name, observed, unique_count, non_missing_count
                )
                if identifier_evidence:
                    semantic_type = "identifier"
                    confidence = "high" if len(identifier_evidence) >= 3 else "medium"
                    evidence.extend(identifier_evidence)
                else:
                    finite = numeric_values.replace(
                        [np.inf, -np.inf], np.nan
                    ).dropna()
                    integer_valued = bool(
                        not finite.empty
                        and np.all(
                            np.equal(
                                np.mod(finite.to_numpy(dtype=float), 1), 0
                            )
                        )
                    )
                    integer_storage = not raw_numeric or is_integer_dtype(series.dtype)
                    discrete_limit = min(
                        20, max(3, int(np.sqrt(max(non_missing_count, 1))))
                    )
                    if integer_valued and integer_storage and unique_count <= discrete_limit:
                        semantic_type = "discrete"
                        compact_category_codes = bool(
                            finite.min() >= -1 and finite.max() <= 10
                        )
                        is_quantitative = (
                            unique_count > 10 or not compact_category_codes
                        )
                        confidence = "low"
                        evidence.append("integer-valued numeric feature")
                        if compact_category_codes:
                            evidence.append(
                                "low-cardinality integers may be counts or encoded categories; "
                                "quantitative outlier analysis is skipped without domain metadata"
                            )
                    else:
                        semantic_type = "continuous"
                        evidence.append(
                            "numeric values have sufficient distinct support"
                        )
                        confidence = "medium"
                        is_quantitative = True
                    if not raw_numeric:
                        evidence.append(
                            "numeric meaning inferred from consistently parseable strings"
                        )
            else:
                identifier_evidence = _identifier_evidence(
                    name, observed, unique_count, non_missing_count
                )
                if identifier_evidence:
                    semantic_type = "identifier"
                    confidence = "high" if len(identifier_evidence) >= 3 else "medium"
                    evidence.extend(identifier_evidence)
                elif isinstance(series.dtype, pd.CategoricalDtype):
                    semantic_type = "categorical"
                    confidence = "high"
                    evidence.append("pandas categorical dtype")
                else:
                    semantic_type = "categorical"
                    confidence = "medium"
                    evidence.append(
                        "non-numeric values treated as categorical without domain metadata"
                    )

        inferred[name] = {
            "semantic_type": semantic_type,
            "inference_confidence": confidence,
            "inference_evidence": evidence,
            "is_quantitative": is_quantitative,
            "is_numeric_dtype": bool(raw_numeric),
            "unique_count": unique_count,
            "non_missing_count": non_missing_count,
        }
    return inferred
