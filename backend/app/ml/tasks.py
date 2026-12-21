from dataclasses import dataclass
from typing import Any
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    label: str
    kind: str  # "numeric" | "categorical"
    default: Any
    min_val: float | None = None
    max_val: float | None = None
    step: float | None = None
    categories: tuple[str, ...] = ()
    unit: str = ""


@dataclass(frozen=True)
class TaskSpec:
    name: str
    display_name: str
    problem_type: str  # "classification" | "regression"
    target_name: str
    primary_metric: str
    higher_is_better: bool
    description: str
    algorithms: tuple[str, ...]
    features: tuple[FeatureSpec, ...]

    @property
    def numeric_features(self) -> list[str]:
        return [f.name for f in self.features if f.kind == "numeric"]

    @property
    def categorical_features(self) -> list[str]:
        return [f.name for f in self.features if f.kind == "categorical"]

    @property
    def feature_names(self) -> list[str]:
        return [f.name for f in self.features]


TASK_SPECS: dict[str, TaskSpec] = {
    "customer_churn": TaskSpec(
        name="customer_churn",
        display_name="Customer Churn Prediction",
        problem_type="classification",
        target_name="churned",
        primary_metric="roc_auc",
        higher_is_better=True,
        description=(
            "Predicts 90-day SaaS account churn probability from subscription, "
            "engagement, billing, and support signals."
        ),
        algorithms=("logistic_regression", "random_forest", "gradient_boosting"),
        features=(
            FeatureSpec("tenure_months", "Tenure (Months)", "numeric", 18, 1, 72, 1, unit="mo"),
            FeatureSpec("monthly_charges", "Monthly Charges", "numeric", 85.0, 20.0, 180.0, 5.0, unit="$"),
            FeatureSpec("support_tickets_90d", "Support Tickets (90d)", "numeric", 2, 0, 12, 1),
            FeatureSpec("usage_score", "Product Usage Score", "numeric", 64.0, 0.0, 100.0, 1.0, unit="pts"),
            FeatureSpec("payment_delays_12m", "Payment Delays (12m)", "numeric", 1, 0, 6, 1),
            FeatureSpec("seats_count", "Active Seats", "numeric", 12, 1, 50, 1),
            FeatureSpec(
                "contract_type",
                "Contract Type",
                "categorical",
                "month-to-month",
                categories=("month-to-month", "one-year", "two-year"),
            ),
            FeatureSpec(
                "plan_tier",
                "Plan Tier",
                "categorical",
                "growth",
                categories=("starter", "growth", "enterprise"),
            ),
        ),
    ),
    "revenue_forecast": TaskSpec(
        name="revenue_forecast",
        display_name="Quarterly Revenue Forecasting",
        problem_type="regression",
        target_name="next_quarter_revenue",
        primary_metric="r2",
        higher_is_better=True,
        description=(
            "Forecasts next-quarter account revenue (USD) using historical MRR, "
            "product engagement, expansion intent, marketing spend, and seasonality."
        ),
        algorithms=("ridge", "random_forest", "gradient_boosting"),
        features=(
            FeatureSpec("active_users", "Active Users", "numeric", 140, 5, 500, 5),
            FeatureSpec("avg_session_minutes", "Avg Session (Min)", "numeric", 28.0, 2.0, 90.0, 1.0, unit="min"),
            FeatureSpec("marketing_spend", "Quarterly Marketing Spend", "numeric", 6500.0, 0.0, 25000.0, 250.0, unit="$"),
            FeatureSpec("historical_mrr", "Historical MRR", "numeric", 12000.0, 500.0, 45000.0, 500.0, unit="$"),
            FeatureSpec("expansion_signals", "Expansion Signals", "numeric", 4, 0, 10, 1),
            FeatureSpec("seasonality_index", "Seasonality Index", "numeric", 1.05, 0.7, 1.4, 0.05),
            FeatureSpec(
                "industry",
                "Industry",
                "categorical",
                "saas",
                categories=("saas", "fintech", "ecommerce", "healthcare"),
            ),
            FeatureSpec(
                "region",
                "Region",
                "categorical",
                "north_america",
                categories=("north_america", "europe", "apac"),
            ),
        ),
    ),
}


def get_task_spec(task_name: str) -> TaskSpec:
    if task_name not in TASK_SPECS:
        raise ValueError(f"Unknown task '{task_name}'. Supported: {sorted(TASK_SPECS)}")
    return TASK_SPECS[task_name]


def generate_dataset(task_name: str, n_rows: int = 900, seed: int = 42, shift: str = "none") -> pd.DataFrame:
    """Deterministic synthetic tabular dataset generator with optional covariate shift."""
    rng = np.random.default_rng(seed)

    if task_name == "customer_churn":
        tenure = rng.integers(1, 73, size=n_rows).astype(float)
        monthly = rng.uniform(20.0, 180.0, size=n_rows)
        tickets = rng.poisson(lam=2.2, size=n_rows).clip(0, 12).astype(float)
        usage = rng.normal(loc=62.0, scale=20.0, size=n_rows).clip(0.0, 100.0)
        delays = rng.poisson(lam=0.9, size=n_rows).clip(0, 6).astype(float)
        seats = rng.integers(1, 51, size=n_rows).astype(float)
        contract = rng.choice(["month-to-month", "one-year", "two-year"], size=n_rows, p=[0.5, 0.3, 0.2])
        plan = rng.choice(["starter", "growth", "enterprise"], size=n_rows, p=[0.4, 0.4, 0.2])

        if shift == "mild_shift":
            usage = (usage - 8.0).clip(0.0, 100.0)
            tickets = (tickets + rng.binomial(2, 0.4, size=n_rows)).clip(0, 12)
            monthly = (monthly * 1.08).clip(20.0, 180.0)
        elif shift == "severe_shift":
            usage = (usage - 24.0).clip(0.0, 100.0)
            tickets = (tickets + rng.integers(2, 5, size=n_rows)).clip(0, 12)
            monthly = (monthly * 1.25).clip(20.0, 180.0)
            contract = rng.choice(["month-to-month", "one-year", "two-year"], size=n_rows, p=[0.82, 0.13, 0.05])

        contract_effect = np.where(contract == "month-to-month", 1.15, np.where(contract == "one-year", -0.25, -1.1))
        plan_effect = np.where(plan == "starter", 0.35, np.where(plan == "growth", 0.0, -0.45))

        logits = (
            -0.35
            - 0.045 * tenure
            + 0.014 * monthly
            + 0.38 * tickets
            - 0.042 * usage
            + 0.46 * delays
            - 0.025 * seats
            + contract_effect
            + plan_effect
            + 0.00025 * (monthly * tickets)
            + rng.normal(0, 0.55, size=n_rows)
        )
        probs = 1.0 / (1.0 + np.exp(-logits))
        target = (rng.uniform(0, 1, size=n_rows) < probs).astype(int)

        return pd.DataFrame(
            {
                "tenure_months": np.round(tenure, 1),
                "monthly_charges": np.round(monthly, 2),
                "support_tickets_90d": np.round(tickets, 1),
                "usage_score": np.round(usage, 1),
                "payment_delays_12m": np.round(delays, 1),
                "seats_count": np.round(seats, 1),
                "contract_type": contract,
                "plan_tier": plan,
                "churned": target,
            }
        )

    if task_name == "revenue_forecast":
        users = rng.integers(5, 501, size=n_rows).astype(float)
        session = rng.normal(loc=32.0, scale=14.0, size=n_rows).clip(2.0, 90.0)
        marketing = rng.uniform(0.0, 25000.0, size=n_rows)
        mrr = rng.uniform(500.0, 45000.0, size=n_rows)
        expansion = rng.integers(0, 11, size=n_rows).astype(float)
        seasonality = rng.uniform(0.7, 1.4, size=n_rows)
        industry = rng.choice(["saas", "fintech", "ecommerce", "healthcare"], size=n_rows, p=[0.35, 0.25, 0.22, 0.18])
        region = rng.choice(["north_america", "europe", "apac"], size=n_rows, p=[0.5, 0.3, 0.2])

        if shift == "mild_shift":
            mrr = (mrr * 1.12).clip(500.0, 45000.0)
            seasonality = (seasonality + 0.08).clip(0.7, 1.4)
        elif shift == "severe_shift":
            mrr = (mrr * 0.68).clip(500.0, 45000.0)
            users = (users * 0.65).clip(5.0, 500.0)
            seasonality = (seasonality - 0.22).clip(0.7, 1.4)
            region = rng.choice(["north_america", "europe", "apac"], size=n_rows, p=[0.2, 0.3, 0.5])

        ind_mult = np.where(
            industry == "fintech", 1.14, np.where(industry == "saas", 1.08, np.where(industry == "healthcare", 1.02, 0.94))
        )
        reg_mult = np.where(region == "north_america", 1.08, np.where(region == "europe", 1.0, 0.93))

        base_rev = (
            2.85 * mrr
            + 36.0 * users
            + 120.0 * session
            + 0.62 * marketing
            + 1450.0 * expansion
            + 18.0 * np.sqrt(users * marketing + 1.0)
        )
        revenue = (base_rev * seasonality * ind_mult * reg_mult + rng.normal(0, 3200.0, size=n_rows)).clip(1500.0, None)

        return pd.DataFrame(
            {
                "active_users": np.round(users, 1),
                "avg_session_minutes": np.round(session, 1),
                "marketing_spend": np.round(marketing, 2),
                "historical_mrr": np.round(mrr, 2),
                "expansion_signals": np.round(expansion, 1),
                "seasonality_index": np.round(seasonality, 3),
                "industry": industry,
                "region": region,
                "next_quarter_revenue": np.round(revenue, 2),
            }
        )

    raise ValueError(f"Unsupported task: {task_name}")


def coerce_feature_record(task_name: str, raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and coerce incoming feature dict using task defaults for missing fields."""
    spec = get_task_spec(task_name)
    cleaned: dict[str, Any] = {}
    for f in spec.features:
        val = raw.get(f.name, f.default)
        if val is None or val == "":
            val = f.default
        if f.kind == "numeric":
            cleaned[f.name] = float(val)
        else:
            sval = str(val)
            if f.categories and sval not in f.categories:
                raise ValueError(f"Invalid value '{sval}' for '{f.name}'. Expected one of {f.categories}")
            cleaned[f.name] = sval
    return cleaned
