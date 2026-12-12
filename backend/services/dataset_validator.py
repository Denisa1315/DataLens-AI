from io import BytesIO
from pathlib import Path
import csv
import io

import numpy as np
import pandas as pd
from fastapi import HTTPException
from pandas.errors import EmptyDataError, ParserError
from pandas.api.types import is_numeric_dtype

from backend.config import MAX_DATASET_COLUMNS
from backend.services.feature_typing import infer_feature_types


def parse_csv_upload(
    filename: str, content: bytes, max_size_bytes: int
) -> pd.DataFrame:
    if Path(filename).suffix.lower() != ".csv":
        raise HTTPException(status_code=415, detail="Only .csv files are supported.")
    if len(content) > max_size_bytes:
        raise HTTPException(status_code=413, detail="CSV file exceeds the upload size limit.")
    if not content.strip():
        raise HTTPException(status_code=400, detail="The uploaded CSV file is empty.")

    try:
        decoded = content.decode("utf-8-sig")
        header = next(csv.reader(io.StringIO(decoded, newline="")))
    except (UnicodeDecodeError, csv.Error, StopIteration) as error:
        raise HTTPException(
            status_code=400,
            detail="Could not read the CSV header. Upload a valid UTF-8 CSV file.",
        ) from error
    if not header or any(not name.strip() for name in header):
        raise HTTPException(status_code=400, detail="CSV column names cannot be empty.")
    if len(set(header)) != len(header):
        raise HTTPException(
            status_code=400,
            detail="CSV column names must be unique; duplicate headers are unsupported.",
        )
    if len(header) > MAX_DATASET_COLUMNS:
        raise HTTPException(
            status_code=413,
            detail=f"CSV files may contain at most {MAX_DATASET_COLUMNS} columns.",
        )

    try:
        dataframe = pd.read_csv(BytesIO(content), low_memory=False, on_bad_lines="error")
    except EmptyDataError as error:
        raise HTTPException(status_code=400, detail="The CSV file has no header or data.") from error
    except (ParserError, UnicodeDecodeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {error}") from error

    if dataframe.shape[1] == 0:
        raise HTTPException(status_code=400, detail="The CSV file has no columns.")
    if dataframe.empty:
        raise HTTPException(
            status_code=400, detail="The CSV file contains column headers but no data rows."
        )
    return dataframe


def validate_target(
    dataframe: pd.DataFrame,
    target_column: str,
    problem_type: str,
) -> None:
    if target_column not in dataframe.columns:
        raise HTTPException(
            status_code=422,
            detail=f"Target column '{target_column}' was not found in the CSV.",
        )

    target = dataframe[target_column]
    observed = target.dropna()
    if observed.empty:
        raise HTTPException(
            status_code=422,
            detail=f"Target column '{target_column}' contains no non-missing values.",
        )
    if problem_type == "regression" and not is_numeric_dtype(target):
        raise HTTPException(
            status_code=422,
            detail="Regression requires a numeric target column.",
        )

    if is_numeric_dtype(target):
        finite_mask = np.isfinite(pd.to_numeric(observed, errors="coerce").to_numpy(dtype=float))
        observed = observed.loc[finite_mask]
        if observed.empty:
            raise HTTPException(
                status_code=422,
                detail=f"Target column '{target_column}' has no finite usable values.",
            )

    if problem_type == "regression":
        finite = pd.to_numeric(observed, errors="coerce")
        if finite.empty:
            raise HTTPException(
                status_code=422,
                detail="Regression target has no finite numeric values.",
            )
        observed = finite

    if observed.nunique(dropna=True) < 2:
        raise HTTPException(
            status_code=422,
            detail=f"Target column '{target_column}' is constant.",
        )
    if problem_type == "classification":
        target_type = infer_feature_types(dataframe)[target_column]["semantic_type"]
        class_count = int(observed.nunique(dropna=True))
        if target_type in {"continuous", "datetime"} and class_count > 20:
            raise HTTPException(
                status_code=422,
                detail=(
                    "The selected target appears continuous or datetime-like with many "
                    "distinct values. Confirm the problem type or choose a categorical target."
                ),
            )
