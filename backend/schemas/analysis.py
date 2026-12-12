from typing import Any

from pydantic import BaseModel


class InspectResponse(BaseModel):
    rows: int
    columns_count: int
    columns: list[str]
    column_types: dict[str, str]
    numerical_columns: list[str]
    categorical_columns: list[str]
    unique_value_counts: dict[str, int]
    descriptive_statistics: dict[str, Any]
    numerical_distributions: dict[str, Any]
    numerical_boxplot_statistics: dict[str, Any]
    preview: list[dict[str, Any]]


class AnalysisResponse(BaseModel):
    dataset: dict[str, Any]
    quality: dict[str, Any]
    target_analysis: dict[str, Any]
    feature_analysis: dict[str, Any]
    potential_leakage: list[dict[str, Any]]
