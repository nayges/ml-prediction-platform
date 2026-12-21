import csv
import io
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.registry import (
    BatchPredictRequest,
    BatchPredictResponse,
    DriftCheckRequest,
    DriftReportOut,
    ModelVersionOut,
    OverviewResponse,
    PredictionOut,
    SinglePredictRequest,
    TaskName,
    TaskSpecOut,
    TrainRequest,
    TrainResponse,
)
from app.services.registry import (
    export_predictions_csv,
    get_model_service,
    get_overview_service,
    list_drift_reports_service,
    list_models_service,
    list_predictions_service,
    list_tasks,
    predict_batch_service,
    predict_single_service,
    promote_model_service,
    run_drift_check_service,
    train_models_service,
)

router = APIRouter(prefix="/api/v1")


@router.get("/health")
def health(db: Session = Depends(get_db)) -> dict[str, str]:
    db.execute(text("SELECT 1"))
    return {"status": "ok"}


@router.get("/tasks", response_model=list[TaskSpecOut])
def get_tasks() -> list[TaskSpecOut]:
    return list_tasks()


@router.get("/overview", response_model=OverviewResponse)
def get_overview(db: Session = Depends(get_db)) -> OverviewResponse:
    return get_overview_service(db)


@router.post("/models/train", response_model=TrainResponse)
def train_models(req: TrainRequest, db: Session = Depends(get_db)) -> TrainResponse:
    try:
        return train_models_service(db, req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/models", response_model=list[ModelVersionOut])
def list_models(
    task_name: TaskName | None = None,
    stage: str | None = None,
    db: Session = Depends(get_db),
) -> list[ModelVersionOut]:
    return list_models_service(db, task_name=task_name, stage=stage)


@router.get("/models/{version_id}", response_model=ModelVersionOut)
def get_model(version_id: int, db: Session = Depends(get_db)) -> ModelVersionOut:
    try:
        return get_model_service(db, version_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/models/{version_id}/promote", response_model=ModelVersionOut)
def promote_model(version_id: int, db: Session = Depends(get_db)) -> ModelVersionOut:
    try:
        return promote_model_service(db, version_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/predictions/single", response_model=PredictionOut)
def predict_single(req: SinglePredictRequest, db: Session = Depends(get_db)) -> PredictionOut:
    try:
        return predict_single_service(
            db, task_name=req.task_name, features=req.features, model_version_id=req.model_version_id
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/predictions/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest, db: Session = Depends(get_db)) -> BatchPredictResponse:
    try:
        return predict_batch_service(
            db, task_name=req.task_name, records=req.records, model_version_id=req.model_version_id
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/predictions/batch-csv", response_model=BatchPredictResponse)
async def predict_batch_csv(
    task_name: TaskName = Form(...),
    model_version_id: int | None = Form(default=None),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> BatchPredictResponse:
    raw_bytes = await file.read()
    try:
        text_data = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="CSV file must be UTF-8 encoded") from exc

    reader = csv.DictReader(io.StringIO(text_data))
    records = [dict(row) for row in reader if any(v and v.strip() for v in row.values())]
    if not records:
        raise HTTPException(status_code=400, detail="CSV file contains no data rows")
    if len(records) > 500:
        raise HTTPException(status_code=400, detail="CSV batch limit is 500 rows")

    try:
        return predict_batch_service(db, task_name=task_name, records=records, model_version_id=model_version_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/predictions", response_model=list[PredictionOut])
def list_predictions(
    task_name: TaskName | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[PredictionOut]:
    return list_predictions_service(db, task_name=task_name, limit=limit)


@router.get("/predictions/export.csv")
def download_predictions_csv(
    task_name: TaskName | None = None,
    db: Session = Depends(get_db),
) -> Response:
    csv_body = export_predictions_csv(db, task_name=task_name)
    return Response(
        content=csv_body,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=predictions_export.csv"},
    )


@router.post("/drift/check", response_model=DriftReportOut)
def check_drift(req: DriftCheckRequest, db: Session = Depends(get_db)) -> DriftReportOut:
    try:
        return run_drift_check_service(db, req)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/drift/reports", response_model=list[DriftReportOut])
def list_drift_reports(
    task_name: TaskName | None = None,
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> list[DriftReportOut]:
    return list_drift_reports_service(db, task_name=task_name, limit=limit)
