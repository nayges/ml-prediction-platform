from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field


TaskName = Literal["customer_churn", "revenue_forecast"]


class FeatureSpecOut(BaseModel):
    name: str
    label: str
    kind: str
    default: Any
    min_val: float | None = None
    max_val: float | None = None
    step: float | None = None
    categories: list[str] = Field(default_factory=list)
    unit: str = ""


class TaskSpecOut(BaseModel):
    name: str
    display_name: str
    problem_type: str
    target_name: str
    primary_metric: str
    higher_is_better: bool
    description: str
    algorithms: list[str]
    features: list[FeatureSpecOut]


class TrainRequest(BaseModel):
    task_name: TaskName
    algorithms: list[str] | None = None
    dataset_rows: int = Field(default=900, ge=200, le=5000)
    cv_folds: int = Field(default=5, ge=3, le=10)
    random_seed: int = Field(default=42, ge=1, le=99999)
    auto_promote: bool = True
    notes: str | None = None


class ModelVersionOut(BaseModel):
    id: int
    run_id: int
    task_name: str
    algorithm: str
    version_tag: str
    stage: str
    primary_metric_name: str
    primary_metric_value: float
    metrics: dict[str, Any]
    feature_importances: list[dict[str, Any]]
    diagnostics: dict[str, Any]
    created_at: datetime


class TrainResponse(BaseModel):
    run_id: int
    task_name: str
    dataset_rows: int
    cv_folds: int
    promoted_version_id: int | None
    versions: list[ModelVersionOut]


class SinglePredictRequest(BaseModel):
    task_name: TaskName
    model_version_id: int | None = None
    features: dict[str, Any]


class ExplanationItem(BaseModel):
    feature: str
    value: Any
    contribution: float
    direction: str


class PredictionOut(BaseModel):
    id: int
    model_version_id: int
    version_tag: str
    algorithm: str
    task_name: str
    input_features: dict[str, Any]
    prediction_value: float
    prediction_label: str
    probability: float | None = None
    explanations: list[ExplanationItem]
    latency_ms: float
    source: str
    created_at: datetime


class BatchPredictRequest(BaseModel):
    task_name: TaskName
    model_version_id: int | None = None
    records: list[dict[str, Any]] = Field(min_length=1, max_length=500)


class BatchPredictResponse(BaseModel):
    task_name: str
    model_version_id: int
    version_tag: str
    count: int
    mean_prediction: float
    predictions: list[PredictionOut]


class DriftCheckRequest(BaseModel):
    task_name: TaskName
    model_version_id: int | None = None
    source: Literal["records", "recent_predictions", "mild_shift", "severe_shift"] = "mild_shift"
    records: list[dict[str, Any]] | None = None
    sample_size: int = Field(default=180, ge=30, le=1000)


class FeatureDriftOut(BaseModel):
    feature: str
    kind: str
    psi: float
    ks_stat: float
    p_value: float | None = None
    ref_mean: float | None = None
    cur_mean: float | None = None
    status: str


class DriftReportOut(BaseModel):
    id: int
    model_version_id: int
    version_tag: str
    task_name: str
    sample_size: int
    overall_status: str
    max_psi: float
    feature_drifts: list[FeatureDriftOut]
    created_at: datetime


class OverviewResponse(BaseModel):
    total_models: int
    production_models: list[ModelVersionOut]
    total_predictions: int
    total_drift_reports: int
    latest_drift_by_task: dict[str, DriftReportOut | None]
