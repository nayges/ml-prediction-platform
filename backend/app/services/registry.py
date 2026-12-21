import csv
import io
import time
from datetime import datetime, timezone
from typing import Any
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.config import settings
from app.ml.engine import compute_drift, load_artifact, predict_with_explanation, train_and_evaluate
from app.ml.tasks import TASK_SPECS, generate_dataset, get_task_spec
from app.models.registry import DriftReport, ModelRun, ModelVersion, PredictionLog
from app.schemas.registry import (
    BatchPredictResponse,
    DriftCheckRequest,
    DriftReportOut,
    FeatureDriftOut,
    FeatureSpecOut,
    ModelVersionOut,
    OverviewResponse,
    PredictionOut,
    TaskSpecOut,
    TrainRequest,
    TrainResponse,
)


def _to_model_version_out(mv: ModelVersion) -> ModelVersionOut:
    return ModelVersionOut(
        id=mv.id,
        run_id=mv.run_id,
        task_name=mv.task_name,
        algorithm=mv.algorithm,
        version_tag=mv.version_tag,
        stage=mv.stage,
        primary_metric_name=mv.primary_metric_name,
        primary_metric_value=mv.primary_metric_value,
        metrics=mv.metrics_json,
        feature_importances=mv.feature_importances_json,
        diagnostics=mv.diagnostics_json,
        created_at=mv.created_at,
    )


def _to_prediction_out(pl: PredictionLog, mv: ModelVersion) -> PredictionOut:
    return PredictionOut(
        id=pl.id,
        model_version_id=pl.model_version_id,
        version_tag=mv.version_tag,
        algorithm=mv.algorithm,
        task_name=pl.task_name,
        input_features=pl.input_features_json,
        prediction_value=pl.prediction_value,
        prediction_label=pl.prediction_label,
        probability=pl.probability,
        explanations=pl.explanations_json,
        latency_ms=pl.latency_ms,
        source=pl.source,
        created_at=pl.created_at,
    )


def _to_drift_out(dr: DriftReport, mv: ModelVersion) -> DriftReportOut:
    return DriftReportOut(
        id=dr.id,
        model_version_id=dr.model_version_id,
        version_tag=mv.version_tag,
        task_name=dr.task_name,
        sample_size=dr.sample_size,
        overall_status=dr.overall_status,
        max_psi=dr.max_psi,
        feature_drifts=[FeatureDriftOut(**item) for item in dr.feature_drifts_json],
        created_at=dr.created_at,
    )


def list_tasks() -> list[TaskSpecOut]:
    out = []
    for spec in TASK_SPECS.values():
        out.append(
            TaskSpecOut(
                name=spec.name,
                display_name=spec.display_name,
                problem_type=spec.problem_type,
                target_name=spec.target_name,
                primary_metric=spec.primary_metric,
                higher_is_better=spec.higher_is_better,
                description=spec.description,
                algorithms=list(spec.algorithms),
                features=[
                    FeatureSpecOut(
                        name=f.name,
                        label=f.label,
                        kind=f.kind,
                        default=f.default,
                        min_val=f.min_val,
                        max_val=f.max_val,
                        step=f.step,
                        categories=list(f.categories),
                        unit=f.unit,
                    )
                    for f in spec.features
                ],
            )
        )
    return out


def resolve_model_version(db: Session, task_name: str, model_version_id: int | None = None) -> ModelVersion:
    if model_version_id is not None:
        mv = db.get(ModelVersion, model_version_id)
        if mv is None:
            raise LookupError(f"Model version {model_version_id} not found")
        if mv.task_name != task_name:
            raise ValueError(f"Model version {model_version_id} belongs to '{mv.task_name}', not '{task_name}'")
        return mv

    mv = db.scalar(
        select(ModelVersion)
        .where(ModelVersion.task_name == task_name, ModelVersion.stage == "production")
        .order_by(desc(ModelVersion.created_at))
        .limit(1)
    )
    if mv is None:
        mv = db.scalar(
            select(ModelVersion)
            .where(ModelVersion.task_name == task_name)
            .order_by(desc(ModelVersion.primary_metric_value))
            .limit(1)
        )
    if mv is None:
        raise LookupError(f"No trained model versions found for task '{task_name}'")
    return mv


def train_models_service(db: Session, req: TrainRequest, artifacts_dir: str | None = None) -> TrainResponse:
    get_task_spec(req.task_name)
    run = ModelRun(
        task_name=req.task_name,
        status="running",
        dataset_rows=req.dataset_rows,
        cv_folds=req.cv_folds,
        random_seed=req.random_seed,
        notes=req.notes,
    )
    db.add(run)
    db.flush()

    prefix = f"{req.task_name}_r{run.id}"
    trained = train_and_evaluate(
        task_name=req.task_name,
        algorithms=req.algorithms,
        n_rows=req.dataset_rows,
        cv_folds=req.cv_folds,
        seed=req.random_seed,
        artifacts_dir=artifacts_dir or settings.artifacts_dir,
        version_prefix=prefix,
    )

    versions: list[ModelVersion] = []
    for item in trained:
        short_algo = item.algorithm.replace("_", "-")
        version_tag = f"v{run.id}-{short_algo}"
        mv = ModelVersion(
            run_id=run.id,
            task_name=req.task_name,
            algorithm=item.algorithm,
            version_tag=version_tag,
            stage="staging",
            artifact_path=item.artifact_path,
            primary_metric_name=item.primary_metric_name,
            primary_metric_value=item.primary_metric_value,
            metrics_json=item.metrics,
            feature_importances_json=item.feature_importances,
            diagnostics_json=item.diagnostics,
        )
        db.add(mv)
        versions.append(mv)

    run.status = "completed"
    run.completed_at = datetime.now(timezone.utc)
    db.flush()

    promoted_id: int | None = None
    if req.auto_promote and versions:
        best = max(versions, key=lambda v: v.primary_metric_value)
        promote_model_service(db, best.id)
        promoted_id = best.id
    else:
        db.commit()

    for mv in versions:
        db.refresh(mv)

    return TrainResponse(
        run_id=run.id,
        task_name=req.task_name,
        dataset_rows=req.dataset_rows,
        cv_folds=req.cv_folds,
        promoted_version_id=promoted_id,
        versions=[_to_model_version_out(v) for v in versions],
    )


def list_models_service(
    db: Session, task_name: str | None = None, stage: str | None = None
) -> list[ModelVersionOut]:
    stmt = select(ModelVersion).order_by(desc(ModelVersion.created_at), desc(ModelVersion.primary_metric_value))
    if task_name:
        stmt = stmt.where(ModelVersion.task_name == task_name)
    if stage:
        stmt = stmt.where(ModelVersion.stage == stage)
    rows = db.scalars(stmt).all()
    return [_to_model_version_out(mv) for mv in rows]


def get_model_service(db: Session, version_id: int) -> ModelVersionOut:
    mv = db.get(ModelVersion, version_id)
    if mv is None:
        raise LookupError(f"Model version {version_id} not found")
    return _to_model_version_out(mv)


def promote_model_service(db: Session, version_id: int) -> ModelVersionOut:
    mv = db.get(ModelVersion, version_id)
    if mv is None:
        raise LookupError(f"Model version {version_id} not found")

    existing_prod = db.scalars(
        select(ModelVersion).where(
            ModelVersion.task_name == mv.task_name,
            ModelVersion.stage == "production",
            ModelVersion.id != mv.id,
        )
    ).all()
    for prev in existing_prod:
        prev.stage = "archived"

    mv.stage = "production"
    db.commit()
    db.refresh(mv)
    return _to_model_version_out(mv)


def predict_single_service(
    db: Session,
    task_name: str,
    features: dict[str, Any],
    model_version_id: int | None = None,
    source: str = "single",
) -> PredictionOut:
    mv = resolve_model_version(db, task_name, model_version_id)
    artifact = load_artifact(mv.artifact_path)

    t0 = time.perf_counter()
    result = predict_with_explanation(artifact, features)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    log = PredictionLog(
        model_version_id=mv.id,
        task_name=task_name,
        input_features_json=result["cleaned_features"],
        prediction_value=result["prediction_value"],
        prediction_label=result["prediction_label"],
        probability=result["probability"],
        explanations_json=result["explanations"],
        latency_ms=latency_ms,
        source=source,
    )
    db.add(log)
    db.commit()
    db.refresh(log)
    return _to_prediction_out(log, mv)


def predict_batch_service(
    db: Session,
    task_name: str,
    records: list[dict[str, Any]],
    model_version_id: int | None = None,
) -> BatchPredictResponse:
    mv = resolve_model_version(db, task_name, model_version_id)
    artifact = load_artifact(mv.artifact_path)

    outputs: list[PredictionOut] = []
    for rec in records:
        t0 = time.perf_counter()
        result = predict_with_explanation(artifact, rec)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        log = PredictionLog(
            model_version_id=mv.id,
            task_name=task_name,
            input_features_json=result["cleaned_features"],
            prediction_value=result["prediction_value"],
            prediction_label=result["prediction_label"],
            probability=result["probability"],
            explanations_json=result["explanations"],
            latency_ms=latency_ms,
            source="batch",
        )
        db.add(log)
        db.flush()
        outputs.append(_to_prediction_out(log, mv))

    db.commit()
    mean_pred = round(sum(p.prediction_value for p in outputs) / max(len(outputs), 1), 4)
    return BatchPredictResponse(
        task_name=task_name,
        model_version_id=mv.id,
        version_tag=mv.version_tag,
        count=len(outputs),
        mean_prediction=mean_pred,
        predictions=outputs,
    )


def list_predictions_service(
    db: Session, task_name: str | None = None, limit: int = 50
) -> list[PredictionOut]:
    stmt = (
        select(PredictionLog, ModelVersion)
        .join(ModelVersion, PredictionLog.model_version_id == ModelVersion.id)
        .order_by(desc(PredictionLog.created_at), desc(PredictionLog.id))
        .limit(limit)
    )
    if task_name:
        stmt = stmt.where(PredictionLog.task_name == task_name)
    rows = db.execute(stmt).all()
    return [_to_prediction_out(pl, mv) for pl, mv in rows]


def export_predictions_csv(db: Session, task_name: str | None = None) -> str:
    preds = list_predictions_service(db, task_name=task_name, limit=500)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "id",
            "created_at",
            "task_name",
            "version_tag",
            "algorithm",
            "source",
            "prediction_value",
            "prediction_label",
            "probability",
            "latency_ms",
            "top_feature",
            "top_contribution",
        ]
    )
    for p in preds:
        top = p.explanations[0] if p.explanations else None
        writer.writerow(
            [
                p.id,
                p.created_at.isoformat(),
                p.task_name,
                p.version_tag,
                p.algorithm,
                p.source,
                p.prediction_value,
                p.prediction_label,
                "" if p.probability is None else p.probability,
                p.latency_ms,
                top.feature if top else "",
                top.contribution if top else "",
            ]
        )
    return buf.getvalue()


def run_drift_check_service(db: Session, req: DriftCheckRequest) -> DriftReportOut:
    mv = resolve_model_version(db, req.task_name, req.model_version_id)
    artifact = load_artifact(mv.artifact_path)

    if req.source == "records":
        if not req.records:
            raise ValueError("records must be provided when source='records'")
        sample_records = req.records
    elif req.source == "recent_predictions":
        recent = db.scalars(
            select(PredictionLog)
            .where(PredictionLog.task_name == req.task_name)
            .order_by(desc(PredictionLog.created_at))
            .limit(req.sample_size)
        ).all()
        if len(recent) < 5:
            raise ValueError("At least 5 logged predictions are needed for recent_predictions drift check")
        sample_records = [r.input_features_json for r in recent]
    else:
        df_shift = generate_dataset(req.task_name, n_rows=req.sample_size, seed=108, shift=req.source)
        spec = get_task_spec(req.task_name)
        sample_records = df_shift[spec.feature_names].to_dict(orient="records")

    drift = compute_drift(artifact, sample_records)
    report = DriftReport(
        model_version_id=mv.id,
        task_name=req.task_name,
        sample_size=drift["sample_size"],
        overall_status=drift["overall_status"],
        max_psi=drift["max_psi"],
        feature_drifts_json=drift["feature_drifts"],
    )
    db.add(report)
    db.commit()
    db.refresh(report)
    return _to_drift_out(report, mv)


def list_drift_reports_service(
    db: Session, task_name: str | None = None, limit: int = 20
) -> list[DriftReportOut]:
    stmt = (
        select(DriftReport, ModelVersion)
        .join(ModelVersion, DriftReport.model_version_id == ModelVersion.id)
        .order_by(desc(DriftReport.created_at), desc(DriftReport.id))
        .limit(limit)
    )
    if task_name:
        stmt = stmt.where(DriftReport.task_name == task_name)
    rows = db.execute(stmt).all()
    return [_to_drift_out(dr, mv) for dr, mv in rows]


def get_overview_service(db: Session) -> OverviewResponse:
    total_models = int(db.scalar(select(func.count()).select_from(ModelVersion)) or 0)
    total_predictions = int(db.scalar(select(func.count()).select_from(PredictionLog)) or 0)
    total_drift = int(db.scalar(select(func.count()).select_from(DriftReport)) or 0)

    prod_models = db.scalars(
        select(ModelVersion).where(ModelVersion.stage == "production").order_by(ModelVersion.task_name)
    ).all()

    latest_drift: dict[str, DriftReportOut | None] = {}
    for tname in TASK_SPECS:
        row = db.execute(
            select(DriftReport, ModelVersion)
            .join(ModelVersion, DriftReport.model_version_id == ModelVersion.id)
            .where(DriftReport.task_name == tname)
            .order_by(desc(DriftReport.created_at), desc(DriftReport.id))
            .limit(1)
        ).first()
        latest_drift[tname] = _to_drift_out(row[0], row[1]) if row else None

    return OverviewResponse(
        total_models=total_models,
        production_models=[_to_model_version_out(m) for m in prod_models],
        total_predictions=total_predictions,
        total_drift_reports=total_drift,
        latest_drift_by_task=latest_drift,
    )
