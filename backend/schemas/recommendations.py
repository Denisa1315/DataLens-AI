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


class MissingValueSummary(_SummaryModel):
    count: int = Field(ge=0)
    percentage: float = Field(ge=0, le=100)


class OutlierSummary(_SummaryModel):
    count: int = Field(ge=0)
    percentage: float | None = Field(default=None, ge=0, le=100)
    lower_bound: float | None = None
    upper_bound: float | None = None


class NamedFeatureSummary(_SummaryModel):
    column: str
    unique_count: int | None = Field(default=None, ge=0)
    unique_percentage: float | None = Field(default=None, ge=0, le=100)
    unique_ratio: float | None = Field(default=None, ge=0, le=1)


class QualitySummary(_SummaryModel):
    missing_values: dict[str, MissingValueSummary] = Field(max_length=500)
    overall_missing_cell_percentage: float = Field(ge=0, le=100)
    duplicate_rows: int = Field(ge=0)
    duplicate_percentage: float = Field(ge=0, le=100)
    constant_columns: list[str] = Field(default_factory=list, max_length=500)
    entirely_missing_columns: list[str] = Field(default_factory=list, max_length=500)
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


class PotentialLeakageSummary(_SummaryModel):
    feature: str
    reason: str = Field(max_length=2000)
    risk_level: RiskLevel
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
        if (
            len(self.dataset.columns) == self.dataset.columns_count
            and self.target_column not in self.dataset.columns
        ):
            raise ValueError("target_column must be present in dataset.columns.")
        return self


class DatasetAssessment(BaseModel):
    overall_quality: str = Field(description="Qualitative assessment, without an invented numeric rating.")
    major_strengths: list[str]
    major_limitations: list[str]
    critical_issues: list[str]
    uncertainty: str


class PreprocessingRecommendation(BaseModel):
    area: str
    recommendation: str
    rationale: str


class FeatureRecommendation(BaseModel):
    feature: str | None = None
    recommendation: str
    rationale: str


class LeakageWarning(BaseModel):
    feature: str
    risk_level: RiskLevel
    interpretation: str
    verification_steps: list[str]


class ModelRecommendation(BaseModel):
    algorithm_name: str
    reason: str
    advantages: list[str]
    limitations: list[str]
    required_preprocessing: list[str]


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
    model_recommendations: list[ModelRecommendation] = Field(min_length=3, max_length=3)
    evaluation_strategy: EvaluationStrategy
    action_plan: list[ActionPlanStep] = Field(min_length=1)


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


class AIAvailability(BaseModel):
    status: Literal["available", "missing_api_key", "failed", "invalid_response"]
    message: str


class RecommendationResponse(BaseModel):
    readiness: DatasetReadinessScore
    ai_availability: AIAvailability
    recommendations: DatasetRecommendationReport | None
