from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ProblemType = Literal["classification", "regression"]
RiskLevel = Literal["low", "medium", "high"]
ReadinessStatus = Literal[
    "generally_ready_for_further_modelling",
    "needs_preprocessing",
    "significant_issues_detected",
]


class _SummaryModel(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)


class DatasetSummary(_SummaryModel):
    rows: int = Field(ge=1)
    columns_count: int = Field(ge=1)
    columns: list[str] = Field(max_length=500)
    column_types: dict[str, str] = Field(max_length=500)
    numerical_columns: list[str] = Field(default_factory=list, max_length=500)
    categorical_columns: list[str] = Field(default_factory=list, max_length=500)
    unique_value_counts: dict[str, int] = Field(default_factory=dict, max_length=500)
    semantic_feature_types: dict[str, dict[str, Any]] = Field(
        default_factory=dict, max_length=500
    )
    semantic_type_counts: dict[str, int] = Field(default_factory=dict, max_length=20)


class MissingValueSummary(_SummaryModel):
    count: int = Field(ge=0)
    percentage: float = Field(ge=0, le=100)


class OutlierSummary(_SummaryModel):
    count: int | None = Field(default=None, ge=0)
    percentage: float | None = Field(default=None, ge=0, le=100)
    lower_bound: float | None = None
    upper_bound: float | None = None
    reason: str | None = None


class NamedFeatureSummary(_SummaryModel):
    column: str
    unique_count: int | None = Field(default=None, ge=0)
    unique_percentage: float | None = Field(default=None, ge=0, le=100)
    unique_ratio: float | None = Field(default=None, ge=0, le=1)
    dominant_value_count: int | None = Field(default=None, ge=0)
    non_missing_count: int | None = Field(default=None, ge=0)
    dominant_percentage: float | None = Field(default=None, ge=0, le=100)
    evidence: list[str] = Field(default_factory=list, max_length=20)
    inference_confidence: Literal["low", "medium", "high"] | None = None


class QualitySummary(_SummaryModel):
    missing_values: dict[str, MissingValueSummary] = Field(max_length=500)
    overall_missing_cell_percentage: float = Field(ge=0, le=100)
    duplicate_rows: int = Field(ge=0)
    duplicate_percentage: float = Field(ge=0, le=100)
    constant_columns: list[str] = Field(default_factory=list, max_length=500)
    entirely_missing_columns: list[str] = Field(default_factory=list, max_length=500)
    near_constant_columns: list[NamedFeatureSummary] = Field(
        default_factory=list, max_length=500
    )
    conflicting_duplicate_records: list[dict[str, Any]] = Field(
        default_factory=list, max_length=500
    )
    high_cardinality_categorical_columns: list[NamedFeatureSummary] = Field(
        default_factory=list, max_length=500
    )
    identifier_columns: list[NamedFeatureSummary] = Field(
        default_factory=list, max_length=500
    )
    infinite_values: dict[str, int] = Field(default_factory=dict, max_length=500)
    potential_outliers_iqr: dict[str, OutlierSummary] = Field(
        default_factory=dict, max_length=500
    )


class ClassCountSummary(_SummaryModel):
    class_label: Any = Field(alias="class")
    count: int = Field(ge=0)
    percentage: float = Field(ge=0, le=100)


class TargetSummary(_SummaryModel):
    problem_type: ProblemType | None = None
    target_column: str | None = None
    missing_target_values: int = Field(default=0, ge=0)
    non_finite_target_values: int = Field(default=0, ge=0)
    class_counts: list[ClassCountSummary] = Field(default_factory=list, max_length=500)
    majority_class: Any = None
    minority_class: Any = None
    imbalance_ratio: float | None = Field(default=None, ge=1)
    distribution: dict[str, Any] | None = None
    potential_outliers_iqr: OutlierSummary | dict[str, Any] | None = None
    warnings: list[str] = Field(default_factory=list, max_length=100)


class MutualInformationSummary(_SummaryModel):
    feature: str
    score: float


class CorrelatedFeaturePair(_SummaryModel):
    feature_1: str
    feature_2: str
    correlation: float = Field(ge=-1, le=1)


class FeatureSummary(_SummaryModel):
    mutual_information: list[MutualInformationSummary] = Field(
        default_factory=list, max_length=500
    )
    highly_correlated_feature_pairs: list[CorrelatedFeaturePair] = Field(
        default_factory=list, max_length=500
    )
    usable_target_rows: int = Field(default=0, ge=0)
    excluded_target_rows: int = Field(default=0, ge=0)
    constant_or_unusable_features_excluded: list[str] = Field(
        default_factory=list, max_length=500
    )
    identifier_features_excluded: list[str] = Field(default_factory=list, max_length=500)
    correlation_features_omitted: list[str] = Field(default_factory=list, max_length=500)
    mutual_information_features_omitted: list[str] = Field(default_factory=list, max_length=500)
    mutual_information_rows_sampled: bool = False
    mutual_information_sampled_rows: int = Field(default=0, ge=0)
    features_without_mutual_information: list[str] = Field(
        default_factory=list, max_length=500
    )


class PotentialLeakageSummary(_SummaryModel):
    feature: str
    reason: str = Field(max_length=2000)
    risk_level: RiskLevel
    finding_type: str = "unspecified"
    evidence: list[str] = Field(default_factory=list, max_length=50)
    uncertainty: str = Field(default="", max_length=2000)
    verification_steps: list[str] = Field(default_factory=list, max_length=50)
    is_confirmed_leakage: bool = False


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    problem_type: ProblemType
    target_column: str = Field(min_length=1, max_length=500)
    dataset: DatasetSummary
    quality: QualitySummary
    target_analysis: TargetSummary
    feature_analysis: FeatureSummary
    potential_leakage: list[PotentialLeakageSummary] = Field(max_length=500)
    critical_validation_failures: list[str] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def validate_target_context(self) -> "RecommendationRequest":
        if len(self.dataset.columns) != self.dataset.columns_count:
            raise ValueError("dataset.columns must match dataset.columns_count.")
        if len(set(self.dataset.columns)) != len(self.dataset.columns):
            raise ValueError("dataset.columns must contain unique names.")
        if self.target_column not in self.dataset.columns:
            raise ValueError("target_column must be present in dataset.columns.")
        if set(self.quality.missing_values) != set(self.dataset.columns):
            raise ValueError(
                "quality.missing_values must include one entry for every dataset column."
            )
        column_names = set(self.dataset.columns)
        if not column_names.issubset(self.dataset.column_types):
            raise ValueError("dataset.column_types must include every dataset column.")
        if not column_names.issubset(self.dataset.unique_value_counts):
            raise ValueError(
                "dataset.unique_value_counts must include every dataset column."
            )
        referenced_columns = (
            set(self.dataset.numerical_columns)
            | set(self.dataset.categorical_columns)
            | set(self.dataset.semantic_feature_types)
            | set(self.quality.constant_columns)
            | set(self.quality.entirely_missing_columns)
            | set(self.quality.potential_outliers_iqr)
            | set(self.quality.infinite_values)
            | {item.column for item in self.quality.high_cardinality_categorical_columns}
            | {item.column for item in self.quality.identifier_columns}
            | {item.column for item in self.quality.near_constant_columns}
            | {
                str(item.get("column", ""))
                for item in self.quality.conflicting_duplicate_records
            }
            | {item.feature for item in self.feature_analysis.mutual_information}
            | set(self.feature_analysis.constant_or_unusable_features_excluded)
            | set(self.feature_analysis.identifier_features_excluded)
            | set(self.feature_analysis.correlation_features_omitted)
            | set(self.feature_analysis.mutual_information_features_omitted)
            | set(self.feature_analysis.features_without_mutual_information)
            | {item.feature for item in self.potential_leakage}
        )
        referenced_columns.update(
            name
            for item in self.feature_analysis.highly_correlated_feature_pairs
            for name in (item.feature_1, item.feature_2)
        )
        if not referenced_columns.issubset(column_names):
            raise ValueError(
                "Analysis summary references columns not present in dataset.columns."
            )
        if (
            self.target_analysis.target_column is not None
            and self.target_analysis.target_column != self.target_column
        ):
            raise ValueError("target_column must match target_analysis.target_column.")
        if (
            self.target_analysis.problem_type is not None
            and self.target_analysis.problem_type != self.problem_type
        ):
            raise ValueError("problem_type must match target_analysis.problem_type.")
        missing_total = sum(
            item.count for item in self.quality.missing_values.values()
        )
        expected_missing_percentage = (
            100 * missing_total / (self.dataset.rows * self.dataset.columns_count)
        )
        if abs(
            expected_missing_percentage
            - self.quality.overall_missing_cell_percentage
        ) > 0.02:
            raise ValueError(
                "overall_missing_cell_percentage does not match column missing counts."
            )
        for item in self.quality.missing_values.values():
            if item.count > self.dataset.rows:
                raise ValueError("A column missing count cannot exceed dataset.rows.")
            expected_percentage = 100 * item.count / self.dataset.rows
            if abs(expected_percentage - item.percentage) > 0.02:
                raise ValueError(
                    "A column missing percentage does not match its missing count."
                )
        if (
            self.quality.missing_values[self.target_column].count
            != self.target_analysis.missing_target_values
        ):
            raise ValueError(
                "Target missing count does not match quality.missing_values."
            )
        expected_duplicate_percentage = (
            100 * self.quality.duplicate_rows / self.dataset.rows
        )
        if (
            self.quality.duplicate_rows > self.dataset.rows
            or abs(
                expected_duplicate_percentage - self.quality.duplicate_percentage
            )
            > 0.02
        ):
            raise ValueError(
                "Duplicate percentage does not match duplicate_rows and dataset.rows."
            )
        if (
            self.feature_analysis.usable_target_rows
            + self.feature_analysis.excluded_target_rows
            != self.dataset.rows
        ):
            raise ValueError(
                "Feature target row counts must sum to dataset.rows."
            )
        if self.problem_type == "classification":
            class_rows = sum(item.count for item in self.target_analysis.class_counts)
            if (
                class_rows
                + self.target_analysis.missing_target_values
                + self.target_analysis.non_finite_target_values
                != self.dataset.rows
            ):
                raise ValueError(
                    "Classification target counts do not account for all rows."
                )
            if self.target_analysis.class_counts:
                expected_ratio = (
                    max(item.count for item in self.target_analysis.class_counts)
                    / min(item.count for item in self.target_analysis.class_counts)
                )
                if (
                    self.target_analysis.imbalance_ratio is None
                    or abs(expected_ratio - self.target_analysis.imbalance_ratio) > 0.02
                ):
                    raise ValueError(
                        "Classification imbalance ratio does not match class counts."
                    )
        elif self.target_analysis.distribution is not None:
            count = int(self.target_analysis.distribution.get("count", 0))
            if (
                count
                + self.target_analysis.missing_target_values
                + self.target_analysis.non_finite_target_values
                != self.dataset.rows
            ):
                raise ValueError(
                    "Regression target counts do not account for all rows."
                )
        return self


class DatasetAssessment(BaseModel):
    overall_quality: str = Field(description="Qualitative assessment, without an invented numeric rating.")
    major_strengths: list[str]
    major_limitations: list[str]
    critical_issues: list[str]
    uncertainty: str


RecommendationAction = Literal[
    "missing_value_imputation",
    "duplicate_handling",
    "categorical_encoding",
    "scaling",
    "outlier_treatment",
    "class_rebalancing",
    "feature_investigation",
    "feature_removal",
    "feature_transformation",
    "clipping",
    "winsorization",
    "other",
]
RecommendationStatus = Literal["required", "optional", "conditional"]


class PreprocessingRecommendation(BaseModel):
    area: str
    action: RecommendationAction
    status: RecommendationStatus
    affected_features: list[str] = Field(default_factory=list)
    condition: str | None = None
    recommendation: str
    rationale: str


class FeatureRecommendation(BaseModel):
    feature: str | None = None
    action: RecommendationAction
    status: RecommendationStatus
    condition: str | None = None
    recommendation: str
    rationale: str


class LeakageWarning(BaseModel):
    feature: str
    risk_level: RiskLevel
    finding_type: str
    evidence: list[str]
    uncertainty: str
    interpretation: str
    verification_steps: list[str]


class ModelRecommendation(BaseModel):
    algorithm_name: str
    reason: str
    advantages: list[str]
    limitations: list[str]
    required_preprocessing: list[str]
    required_preprocessing_actions: list[RecommendationAction]


class EvaluationStrategy(BaseModel):
    metrics: list[str]
    data_split: str
    validation_strategy: str
    considerations: list[str]


class ActionPlanStep(BaseModel):
    priority: int = Field(ge=1)
    action: str
    rationale: str


class DatasetRecommendationReport(BaseModel):
    dataset_assessment: DatasetAssessment
    preprocessing_recommendations: list[PreprocessingRecommendation]
    feature_recommendations: list[FeatureRecommendation]
    leakage_assessment: list[LeakageWarning]
    model_recommendations: list[ModelRecommendation] = Field(max_length=3)
    evaluation_strategy: EvaluationStrategy
    action_plan: list[ActionPlanStep]


class ReadinessCategoryScore(BaseModel):
    score: float = Field(ge=0, le=100)
    weight: float = Field(ge=0, le=1)
    deductions: list[str]


class DatasetReadinessScore(BaseModel):
    score: float = Field(ge=0, le=100)
    status: ReadinessStatus
    category_scores: dict[str, ReadinessCategoryScore]
    critical_validation_failures: list[str]
    critical_override_applied: bool
    methodology: str


class RecommendationDiagnostic(BaseModel):
    rule: str
    field: str
    reason: str
    attempt: int | None = Field(default=None, ge=1)


class AIAvailability(BaseModel):
    status: Literal[
        "available",
        "partial",
        "missing_api_key",
        "connection_error",
        "rate_limited",
        "timeout",
        "invalid_structured_output",
        "statistical_consistency_violation",
        "correction_failed",
        "failed",
    ]
    message: str
    diagnostics: list[RecommendationDiagnostic] = Field(default_factory=list)


class RecommendationResponse(BaseModel):
    readiness: DatasetReadinessScore
    ai_availability: AIAvailability
    recommendations: DatasetRecommendationReport | None
    unavailable_sections: list[str] = Field(default_factory=list)
