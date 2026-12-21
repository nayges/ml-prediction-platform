import io
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.ml.tasks import generate_dataset, get_task_spec
from app.schemas.registry import DriftCheckRequest, TrainRequest
from app.services.registry import run_drift_check_service, train_models_service


def test_predict_with_explicit_model_version_and_task_mismatch(client: TestClient):
    tr_churn = client.post(
        "/api/v1/models/train",
        json={"task_name": "customer_churn", "algorithms": ["logistic_regression"], "dataset_rows": 300, "cv_folds": 3},
    ).json()
    tr_rev = client.post(
        "/api/v1/models/train",
        json={"task_name": "revenue_forecast", "algorithms": ["ridge"], "dataset_rows": 300, "cv_folds": 3},
    ).json()
    churn_id = tr_churn["versions"][0]["id"]
    rev_id = tr_rev["versions"][0]["id"]

    # Explicit valid model_version_id
    ok = client.post(
        "/api/v1/predictions/single",
        json={"task_name": "customer_churn", "model_version_id": churn_id, "features": {"tenure_months": 12}},
    )
    assert ok.status_code == 200
    assert ok.json()["model_version_id"] == churn_id

    # Mismatched task_name vs model_version_id -> 400
    mismatch = client.post(
        "/api/v1/predictions/single",
        json={"task_name": "customer_churn", "model_version_id": rev_id, "features": {}},
    )
    assert mismatch.status_code == 400

    # Nonexistent model_version_id -> 404
    missing = client.post(
        "/api/v1/predictions/single",
        json={"task_name": "customer_churn", "model_version_id": 99999, "features": {}},
    )
    assert missing.status_code == 404


def test_batch_and_csv_error_paths(client: TestClient):
    # No models yet -> 404
    assert (
        client.post(
            "/api/v1/predictions/batch",
            json={"task_name": "customer_churn", "records": [{"tenure_months": 5}]},
        ).status_code
        == 404
    )

    client.post(
        "/api/v1/models/train",
        json={"task_name": "customer_churn", "algorithms": ["logistic_regression"], "dataset_rows": 300, "cv_folds": 3},
    )

    # Invalid category in batch JSON -> 400
    assert (
        client.post(
            "/api/v1/predictions/batch",
            json={"task_name": "customer_churn", "records": [{"contract_type": "bogus"}]},
        ).status_code
        == 400
    )

    # Invalid UTF-8 in batch CSV -> 400
    bad_utf8 = client.post(
        "/api/v1/predictions/batch-csv",
        data={"task_name": "customer_churn"},
        files={"file": ("bad.csv", io.BytesIO(b"\xff\xfe\x00"), "text/csv")},
    )
    assert bad_utf8.status_code == 400

    # Invalid category in batch CSV -> 400
    bad_cat_csv = "tenure_months,contract_type\n10,unknown_contract\n"
    bad_cat = client.post(
        "/api/v1/predictions/batch-csv",
        data={"task_name": "customer_churn"},
        files={"file": ("bad_cat.csv", io.BytesIO(bad_cat_csv.encode("utf-8")), "text/csv")},
    )
    assert bad_cat.status_code == 400


def test_drift_custom_records_and_recent_too_few(client: TestClient):
    # No model -> 404
    assert (
        client.post("/api/v1/drift/check", json={"task_name": "customer_churn", "source": "mild_shift"}).status_code
        == 404
    )

    client.post(
        "/api/v1/models/train",
        json={"task_name": "customer_churn", "algorithms": ["logistic_regression"], "dataset_rows": 300, "cv_folds": 3},
    )

    # Recent predictions with < 5 logged -> 400
    assert (
        client.post(
            "/api/v1/drift/check", json={"task_name": "customer_churn", "source": "recent_predictions"}
        ).status_code
        == 400
    )

    # Custom records drift check
    spec = get_task_spec("customer_churn")
    recs = generate_dataset("customer_churn", n_rows=40, seed=55)[spec.feature_names].to_dict(orient="records")
    res = client.post(
        "/api/v1/drift/check",
        json={"task_name": "customer_churn", "source": "records", "records": recs},
    )
    assert res.status_code == 200
    assert res.json()["sample_size"] == 40


def test_train_without_auto_promote_uses_best_fallback(db_session: Session):
    res = train_models_service(
        db_session,
        TrainRequest(
            task_name="customer_churn",
            algorithms=["logistic_regression", "random_forest"],
            dataset_rows=300,
            cv_folds=3,
            auto_promote=False,
        ),
    )
    assert res.promoted_version_id is None
    assert all(v.stage == "staging" for v in res.versions)

    # Drift check falls back to best staging model when no production model exists
    drift = run_drift_check_service(
        db_session,
        DriftCheckRequest(task_name="customer_churn", source="mild_shift", sample_size=60),
    )
    assert drift.sample_size == 60


def test_seed_database_idempotent(db_session: Session, monkeypatch):
    import app.seed as seed_mod

    monkeypatch.setattr(seed_mod, "engine", db_session.get_bind())
    monkeypatch.setattr(seed_mod, "SessionLocal", lambda: db_session)
    # Prevent seed_database from closing our fixture session
    monkeypatch.setattr(db_session, "close", lambda: None)

    seed_mod.seed_database()
    # Second call should skip cleanly
    seed_mod.seed_database()
