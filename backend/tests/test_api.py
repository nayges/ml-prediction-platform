import io
from fastapi.testclient import TestClient


def test_health_and_tasks(client: TestClient):
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}

    tasks_res = client.get("/api/v1/tasks")
    assert tasks_res.status_code == 200
    tasks = tasks_res.json()
    assert len(tasks) == 2
    assert {t["name"] for t in tasks} == {"customer_churn", "revenue_forecast"}


def test_train_compare_promote_predict_and_drift_flow(client: TestClient):
    # Train customer_churn models
    tr = client.post(
        "/api/v1/models/train",
        json={
            "task_name": "customer_churn",
            "dataset_rows": 400,
            "cv_folds": 3,
            "random_seed": 42,
            "auto_promote": True,
            "notes": "pytest churn run",
        },
    )
    assert tr.status_code == 200
    data = tr.json()
    assert len(data["versions"]) == 3
    assert data["promoted_version_id"] is not None

    # List & filter models
    all_models = client.get("/api/v1/models", params={"task_name": "customer_churn"}).json()
    assert len(all_models) == 3
    prod_models = client.get("/api/v1/models", params={"task_name": "customer_churn", "stage": "production"}).json()
    assert len(prod_models) == 1
    first_prod_id = prod_models[0]["id"]

    # Promote a staging version
    staging_id = next(m["id"] for m in all_models if m["stage"] == "staging")
    promo = client.post(f"/api/v1/models/{staging_id}/promote")
    assert promo.status_code == 200
    assert promo.json()["stage"] == "production"

    old_prod = client.get(f"/api/v1/models/{first_prod_id}")
    assert old_prod.status_code == 200
    assert old_prod.json()["stage"] == "archived"

    # 404 checks
    assert client.get("/api/v1/models/999999").status_code == 404
    assert client.post("/api/v1/models/999999/promote").status_code == 404

    # Single prediction
    pred_res = client.post(
        "/api/v1/predictions/single",
        json={
            "task_name": "customer_churn",
            "features": {
                "tenure_months": 4,
                "monthly_charges": 140,
                "support_tickets_90d": 6,
                "usage_score": 25,
                "payment_delays_12m": 3,
                "seats_count": 4,
                "contract_type": "month-to-month",
                "plan_tier": "starter",
            },
        },
    )
    assert pred_res.status_code == 200
    p_data = pred_res.json()
    assert 0.0 <= p_data["probability"] <= 1.0
    assert len(p_data["explanations"]) == 8

    # Invalid feature value
    bad_pred = client.post(
        "/api/v1/predictions/single",
        json={"task_name": "customer_churn", "features": {"contract_type": "invalid"}},
    )
    assert bad_pred.status_code == 400

    # Batch JSON prediction
    batch_res = client.post(
        "/api/v1/predictions/batch",
        json={
            "task_name": "customer_churn",
            "records": [
                {"tenure_months": 48, "monthly_charges": 60, "usage_score": 90, "contract_type": "two-year"},
                {"tenure_months": 3, "monthly_charges": 150, "usage_score": 20, "contract_type": "month-to-month"},
                {"tenure_months": 12, "monthly_charges": 90, "usage_score": 55, "contract_type": "one-year"},
                {"tenure_months": 24, "monthly_charges": 75, "usage_score": 70, "contract_type": "one-year"},
                {"tenure_months": 6, "monthly_charges": 120, "usage_score": 35, "contract_type": "month-to-month"},
            ],
        },
    )
    assert batch_res.status_code == 200
    assert batch_res.json()["count"] == 5

    # Batch CSV upload
    csv_text = (
        "tenure_months,monthly_charges,support_tickets_90d,usage_score,payment_delays_12m,seats_count,contract_type,plan_tier\n"
        "5,130,5,30,2,5,month-to-month,starter\n"
        "40,70,1,85,0,20,two-year,enterprise\n"
    )
    csv_res = client.post(
        "/api/v1/predictions/batch-csv",
        data={"task_name": "customer_churn"},
        files={"file": ("batch.csv", io.BytesIO(csv_text.encode("utf-8")), "text/csv")},
    )
    assert csv_res.status_code == 200
    assert csv_res.json()["count"] == 2

    # Empty CSV returns 400
    empty_csv = client.post(
        "/api/v1/predictions/batch-csv",
        data={"task_name": "customer_churn"},
        files={"file": ("empty.csv", io.BytesIO(b"tenure_months,monthly_charges\n"), "text/csv")},
    )
    assert empty_csv.status_code == 400

    # Predictions list & CSV export
    preds_list = client.get("/api/v1/predictions", params={"task_name": "customer_churn"}).json()
    assert len(preds_list) == 8

    csv_dl = client.get("/api/v1/predictions/export.csv", params={"task_name": "customer_churn"})
    assert csv_dl.status_code == 200
    assert "text/csv" in csv_dl.headers["content-type"]
    assert "prediction_label" in csv_dl.text

    # Drift checks: mild_shift, recent_predictions, custom records
    d_mild = client.post(
        "/api/v1/drift/check",
        json={"task_name": "customer_churn", "source": "mild_shift", "sample_size": 120},
    )
    assert d_mild.status_code == 200
    assert len(d_mild.json()["feature_drifts"]) == 8

    d_recent = client.post(
        "/api/v1/drift/check",
        json={"task_name": "customer_churn", "source": "recent_predictions", "sample_size": 50},
    )
    assert d_recent.status_code == 200
    assert d_recent.json()["sample_size"] == 8

    d_bad = client.post(
        "/api/v1/drift/check",
        json={"task_name": "customer_churn", "source": "records"},
    )
    assert d_bad.status_code == 400

    reports = client.get("/api/v1/drift/reports", params={"task_name": "customer_churn"}).json()
    assert len(reports) == 2

    # Overview check
    ov = client.get("/api/v1/overview").json()
    assert ov["total_models"] == 3
    assert ov["total_predictions"] == 8
    assert ov["total_drift_reports"] == 2


def test_regression_task_and_error_paths(client: TestClient):
    # No models yet -> 404
    assert (
        client.post("/api/v1/predictions/single", json={"task_name": "revenue_forecast", "features": {}}).status_code
        == 404
    )

    # Invalid algorithm -> 400
    bad_train = client.post(
        "/api/v1/models/train",
        json={"task_name": "revenue_forecast", "algorithms": ["logistic_regression"], "dataset_rows": 300},
    )
    assert bad_train.status_code == 400

    # Valid regression training
    tr = client.post(
        "/api/v1/models/train",
        json={"task_name": "revenue_forecast", "dataset_rows": 400, "cv_folds": 3, "auto_promote": True},
    )
    assert tr.status_code == 200
    assert len(tr.json()["versions"]) == 3

    pred = client.post(
        "/api/v1/predictions/single",
        json={
            "task_name": "revenue_forecast",
            "features": {
                "active_users": 220,
                "avg_session_minutes": 40,
                "marketing_spend": 10000,
                "historical_mrr": 18000,
                "expansion_signals": 6,
                "seasonality_index": 1.1,
                "industry": "saas",
                "region": "north_america",
            },
        },
    )
    assert pred.status_code == 200
    assert pred.json()["probability"] is None
    assert pred.json()["prediction_value"] > 10000

    # Severe drift check
    drift = client.post(
        "/api/v1/drift/check",
        json={"task_name": "revenue_forecast", "source": "severe_shift", "sample_size": 120},
    )
    assert drift.status_code == 200
    assert drift.json()["overall_status"] == "critical"
