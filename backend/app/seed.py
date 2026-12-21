"""Idempotent seed script: trains baseline models for both tasks, logs sample predictions & drift reports."""
from sqlalchemy import func, select

from app.database import Base, SessionLocal, engine
from app.ml.tasks import generate_dataset, get_task_spec
from app.models.registry import ModelVersion
from app.schemas.registry import DriftCheckRequest, TrainRequest
from app.services.registry import (
    predict_batch_service,
    run_drift_check_service,
    train_models_service,
)


def seed_database() -> None:
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        existing = int(db.scalar(select(func.count()).select_from(ModelVersion)) or 0)
        if existing > 0:
            print(f"Database already seeded ({existing} model versions). Skipping.")
            return

        for task_name in ("customer_churn", "revenue_forecast"):
            res = train_models_service(
                db,
                TrainRequest(
                    task_name=task_name,
                    dataset_rows=1000,
                    cv_folds=5,
                    random_seed=42,
                    auto_promote=True,
                    notes="Initial benchmark training run",
                ),
            )
            print(
                f"Trained {len(res.versions)} models for {task_name}; "
                f"promoted version_id={res.promoted_version_id}"
            )
            spec = get_task_spec(task_name)
            sample_df = generate_dataset(task_name, n_rows=12, seed=77, shift="none")
            predict_batch_service(db, task_name, sample_df[spec.feature_names].to_dict(orient="records"))
            run_drift_check_service(
                db,
                DriftCheckRequest(
                    task_name=task_name,
                    source="mild_shift" if task_name == "customer_churn" else "severe_shift",
                    sample_size=180,
                ),
            )
        print("Seed completed successfully.")
    finally:
        db.close()


if __name__ == "__main__":
    seed_database()
