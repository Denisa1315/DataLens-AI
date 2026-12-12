from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd


def scaled_quantiles(
    values: pd.Series | np.ndarray, quantiles: list[float]
) -> np.ndarray:
    numeric = np.asarray(values, dtype=float)
    if numeric.size == 0:
        return np.full(len(quantiles), np.nan)
    scale = float(np.max(np.abs(numeric)))
    if scale == 0:
        return np.zeros(len(quantiles))
    normalized = np.quantile(numeric / scale, quantiles)
    return np.asarray([float(value) * scale for value in normalized])


def scaled_mean_std(values: pd.Series | np.ndarray) -> tuple[float, float | None]:
    numeric = np.asarray(values, dtype=float)
    if numeric.size == 0:
        return float("nan"), None
    scale = float(np.max(np.abs(numeric)))
    if scale == 0:
        return 0.0, 0.0 if numeric.size > 1 else None
    normalized = numeric / scale
    mean = float(np.mean(normalized)) * scale
    standard_deviation = (
        float(np.std(normalized, ddof=1)) * scale if numeric.size > 1 else None
    )
    return mean, standard_deviation


def make_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): make_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if np.isfinite(numeric) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())
    if isinstance(value, pd.Series):
        return make_json_safe(value.tolist())
    return value
