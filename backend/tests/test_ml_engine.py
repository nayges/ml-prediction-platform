from pathlib import Path
import pytest

from app.ml.engine import compute_drift, load_artifact, predict_with_explanation, train_and_evaluate
from app.ml.tasks import coerce_feature_record, generate_dataset, get_task_spec


def test_task_spec_and_validation():
    churn = get_task_spec("customer_churn")
    assert churn.problem_type == "classification"
    assert len(churn.features) == 8

    rev = get_task_spec("revenue_forecast")
    assert rev.problem_type == "regression"
    assert len(rev.features) == 8

    with pytest.raises(ValueError, match="Unknown task"):
        get_task_spec("unknown_task")


def test_generate_dataset_deterministic_and_shifts():
    df1 = generate_dataset("customer_churn", n_rows=200, seed=42)
    df2 = generate_dataset("customer_churn", n_rows=200, seed=42)
    assert df1.equals(df2)
    assert set(df1["churned"].unique()) == {0, 1}

    df_severe = generate_dataset("customer_churn", n_rows=200, seed=42, shift="severe_shift")
    assert df_severe["usage_score"].mean() < df1["usage_score"].mean()

    df_rev = generate_dataset("revenue_forecast", n_rows=200, seed=42)
    df_rev_mild = generate_dataset("revenue_forecast", n_rows=200, seed=42, shift="mild_shift")
    df_rev_sev = generate_dataset("revenue_forecast", n_rows=200, seed=42, shift="severe_shift")
    assert df_rev_mild["historical_mrr"].mean() > df_rev["historical_mrr"].mean()
    assert df_rev_sev["historical_mrr"].mean() < df_rev["historical_mrr"].mean()

    with pytest.raises(ValueError, match="Unsupported task"):
        generate_dataset("bad_task", n_rows=50)


def test_coerce_feature_record_defaults_and_errors():
    rec = coerce_feature_record("customer_churn", {"tenure_months": "24", "contract_type": "one-year"})
    assert rec["tenure_months"] == 24.0
    assert rec["contract_type"] == "one-year"
    assert rec["plan_tier"] == "growth"

    with pytest.raises(ValueError, match="Invalid value"):
        coerce_feature_record("customer_churn", {"contract_type": "lifetime"})


def test_train_predict_explain_and_drift_classification(tmp_path: Path):
    results = train_and_evaluate(
        task_name="customer_churn",
        algorithms=["logistic_regression", "gradient_boosting"],
        n_rows=350,
        cv_folds=3,
        seed=42,
        artifacts_dir=tmp_path,
        version_prefix="churn_t1",
    )
    assert len(results) == 2
    for res in results:
        assert 0.5 <= res.metrics["roc_auc"] <= 1.0
        assert 0.0 <= res.metrics["brier_score"] <= 0.5
        assert len(res.diagnostics["roc_curve"]) >= 3
        assert len(res.diagnostics["calibration_curve"]) >= 2
        assert len(res.feature_importances) == 8

    art = load_artifact(results[0].artifact_path)
    pred = predict_with_explanation(
        art,
        {
            "tenure_months": 2,
            "monthly_charges": 160,
            "support_tickets_90d": 8,
            "usage_score": 15,
            "payment_delays_12m": 4,
            "seats_count": 3,
            "contract_type": "month-to-month",
            "plan_tier": "starter",
        },
    )
    assert 0.0 <= pred["probability"] <= 1.0
    assert len(pred["explanations"]) == 8

    spec = get_task_spec("customer_churn")
    no_shift_rows = generate_dataset("customer_churn", n_rows=150, seed=99, shift="none")[spec.feature_names].to_dict(
        orient="records"
    )
    sev_rows = generate_dataset("customer_churn", n_rows=150, seed=99, shift="severe_shift")[
        spec.feature_names
    ].to_dict(orient="records")

    drift_ok = compute_drift(art, no_shift_rows)
    drift_sev = compute_drift(art, sev_rows)
    assert drift_sev["max_psi"] > drift_ok["max_psi"]
    assert drift_sev["overall_status"] == "critical"

    with pytest.raises(ValueError, match="At least one record"):
        compute_drift(art, [])

    with pytest.raises(FileNotFoundError):
        load_artifact(str(tmp_path / "does_not_exist.joblib"))


def test_train_predict_explain_regression(tmp_path: Path):
    results = train_and_evaluate(
        task_name="revenue_forecast",
        algorithms=["ridge", "random_forest"],
        n_rows=350,
        cv_folds=3,
        seed=42,
        artifacts_dir=tmp_path,
        version_prefix="rev_t1",
    )
    assert len(results) == 2
    for res in results:
        assert res.metrics["r2"] > 0.7
        assert res.metrics["rmse"] > 0
        assert len(res.diagnostics["predicted_vs_actual"]) > 10

    art = load_artifact(results[0].artifact_path)
    pred = predict_with_explanation(
        art,
        {
            "active_users": 300,
            "avg_session_minutes": 45,
            "marketing_spend": 15000,
            "historical_mrr": 30000,
            "expansion_signals": 8,
            "seasonality_index": 1.2,
            "industry": "fintech",
            "region": "north_america",
        },
    )
    assert pred["probability"] is None
    assert pred["prediction_value"] > 20000
    assert len(pred["explanations"]) == 8

    with pytest.raises(ValueError, match="not valid for task"):
        train_and_evaluate("revenue_forecast", ["logistic_regression"], 250, 3, 42, tmp_path, "bad")
