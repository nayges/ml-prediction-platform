from dataclasses import dataclass
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.ml.tasks import TaskSpec, coerce_feature_record, generate_dataset, get_task_spec


@dataclass
class TrainedArtifactResult:
    algorithm: str
    primary_metric_name: str
    primary_metric_value: float
    metrics: dict[str, float]
    feature_importances: list[dict[str, Any]]
    diagnostics: dict[str, Any]
    artifact_path: str


def _build_preprocessor(spec: TaskSpec) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), spec.numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), spec.categorical_features),
        ]
    )


def _build_estimator(task_name: str, algorithm: str, seed: int) -> Any:
    if task_name == "customer_churn":
        if algorithm == "logistic_regression":
            return LogisticRegression(max_iter=1000, random_state=seed)
        if algorithm == "random_forest":
            return RandomForestClassifier(
                n_estimators=120, max_depth=8, min_samples_leaf=4, random_state=seed, n_jobs=1
            )
        if algorithm == "gradient_boosting":
            return GradientBoostingClassifier(
                n_estimators=100, learning_rate=0.08, max_depth=3, random_state=seed
            )
    elif task_name == "revenue_forecast":
        if algorithm == "ridge":
            return Ridge(alpha=1.0, random_state=seed)
        if algorithm == "random_forest":
            return RandomForestRegressor(
                n_estimators=120, max_depth=10, min_samples_leaf=3, random_state=seed, n_jobs=1
            )
        if algorithm == "gradient_boosting":
            return GradientBoostingRegressor(
                n_estimators=110, learning_rate=0.08, max_depth=3, random_state=seed
            )
    raise ValueError(f"Unsupported algorithm '{algorithm}' for task '{task_name}'")


def _compute_reference_stats(spec: TaskSpec, df_x: pd.DataFrame) -> dict[str, Any]:
    """Store quantile bin edges, category distributions, and reference samples for PSI/KS drift."""
    baseline: dict[str, Any] = {}
    numeric_ref: dict[str, Any] = {}
    categorical_ref: dict[str, Any] = {}

    for f in spec.features:
        col = df_x[f.name]
        if f.kind == "numeric":
            arr = col.to_numpy(dtype=float)
            baseline[f.name] = float(np.median(arr))
            quantiles = np.unique(np.quantile(arr, np.linspace(0.0, 1.0, 11)))
            if len(quantiles) < 3:
                quantiles = np.linspace(float(arr.min()), float(arr.max()) + 1e-6, 6)
            edges = quantiles.tolist()
            edges[0] = -np.inf
            edges[-1] = np.inf
            counts, _ = np.histogram(arr, bins=edges)
            props = (counts / max(len(arr), 1)).tolist()
            numeric_ref[f.name] = {
                "edges": [None if not np.isfinite(e) else float(e) for e in edges],
                "proportions": props,
                "sample": arr[:300].tolist(),
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
            }
        else:
            vc = col.astype(str).value_counts(normalize=True)
            baseline[f.name] = str(vc.index[0])
            categorical_ref[f.name] = {str(k): float(v) for k, v in vc.items()}

    return {
        "baseline_record": baseline,
        "numeric": numeric_ref,
        "categorical": categorical_ref,
    }


def train_and_evaluate(
    task_name: str,
    algorithms: list[str] | None,
    n_rows: int,
    cv_folds: int,
    seed: int,
    artifacts_dir: str | Path,
    version_prefix: str,
) -> list[TrainedArtifactResult]:
    spec = get_task_spec(task_name)
    algos = algorithms or list(spec.algorithms)
    for algo in algos:
        if algo not in spec.algorithms:
            raise ValueError(f"Algorithm '{algo}' is not valid for task '{task_name}'")

    df = generate_dataset(task_name, n_rows=n_rows, seed=seed, shift="none")
    X = df[spec.feature_names]
    y = df[spec.target_name]

    stratify = y if spec.problem_type == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=stratify
    )
    ref_stats = _compute_reference_stats(spec, X_train)

    art_root = Path(artifacts_dir)
    art_root.mkdir(parents=True, exist_ok=True)
    results: list[TrainedArtifactResult] = []

    for algo in algos:
        pipeline = Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor(spec)),
                ("model", _build_estimator(task_name, algo, seed)),
            ]
        )

        if spec.problem_type == "classification":
            cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
            cv_scores = cross_validate(
                pipeline, X_train, y_train, cv=cv, scoring={"roc_auc": "roc_auc", "f1": "f1"}
            )
            pipeline.fit(X_train, y_train)
            proba = pipeline.predict_proba(X_test)[:, 1]
            preds = (proba >= 0.5).astype(int)

            roc_auc = float(roc_auc_score(y_test, proba))
            pr_auc = float(average_precision_score(y_test, proba))
            f1 = float(f1_score(y_test, preds))
            precision = float(precision_score(y_test, preds, zero_division=0))
            recall = float(recall_score(y_test, preds, zero_division=0))
            brier = float(brier_score_loss(y_test, proba))
            acc = float(accuracy_score(y_test, preds))

            metrics = {
                "roc_auc": round(roc_auc, 4),
                "pr_auc": round(pr_auc, 4),
                "f1": round(f1, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "brier_score": round(brier, 4),
                "accuracy": round(acc, 4),
                "cv_roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
                "cv_roc_auc_std": round(float(np.std(cv_scores["test_roc_auc"])), 4),
                "cv_f1_mean": round(float(np.mean(cv_scores["test_f1"])), 4),
            }

            fpr, tpr, _ = roc_curve(y_test, proba)
            step = max(1, len(fpr) // 25)
            roc_pts = [
                {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)}
                for i in range(0, len(fpr), step)
            ]
            if roc_pts[-1]["fpr"] != 1.0:
                roc_pts.append({"fpr": 1.0, "tpr": 1.0})

            frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=8, strategy="quantile")
            cal_pts = [
                {"mean_predicted": round(float(mp), 4), "fraction_positives": round(float(fp), 4)}
                for mp, fp in zip(mean_pred, frac_pos)
            ]
            diagnostics = {
                "roc_curve": roc_pts,
                "calibration_curve": cal_pts,
                "positive_rate": round(float(np.mean(y_test)), 4),
            }
            perm_scoring = "roc_auc"
            primary_val = metrics["roc_auc"]
        else:
            cv = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
            cv_scores = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring={"r2": "r2", "neg_rmse": "neg_root_mean_squared_error"},
            )
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_test)

            r2 = float(r2_score(y_test, preds))
            rmse = float(root_mean_squared_error(y_test, preds))
            mae = float(mean_absolute_error(y_test, preds))
            mape = float(mean_absolute_percentage_error(y_test, preds))

            metrics = {
                "r2": round(r2, 4),
                "rmse": round(rmse, 2),
                "mae": round(mae, 2),
                "mape": round(mape, 4),
                "cv_r2_mean": round(float(np.mean(cv_scores["test_r2"])), 4),
                "cv_r2_std": round(float(np.std(cv_scores["test_r2"])), 4),
                "cv_rmse_mean": round(float(-np.mean(cv_scores["test_neg_rmse"])), 2),
            }

            sample_idx = np.linspace(0, len(y_test) - 1, min(40, len(y_test)), dtype=int)
            y_arr = y_test.to_numpy(dtype=float)
            p_arr = np.asarray(preds, dtype=float)
            pva = [
                {"actual": round(float(y_arr[i]), 2), "predicted": round(float(p_arr[i]), 2)}
                for i in sample_idx
            ]
            residuals = y_arr - p_arr
            diagnostics = {
                "predicted_vs_actual": pva,
                "residual_mean": round(float(np.mean(residuals)), 2),
                "residual_std": round(float(np.std(residuals)), 2),
            }
            perm_scoring = "r2"
            primary_val = metrics["r2"]

        perm = permutation_importance(
            pipeline, X_test, y_test, n_repeats=5, random_state=seed, scoring=perm_scoring
        )
        importances = sorted(
            [
                {
                    "feature": name,
                    "importance": round(float(max(0.0, imp)), 4),
                    "std": round(float(std), 4),
                }
                for name, imp, std in zip(spec.feature_names, perm.importances_mean, perm.importances_std)
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )

        artifact_file = art_root / f"{version_prefix}_{algo}.joblib"
        joblib.dump(
            {
                "task_name": task_name,
                "algorithm": algo,
                "pipeline": pipeline,
                "reference_stats": ref_stats,
            },
            artifact_file,
        )

        results.append(
            TrainedArtifactResult(
                algorithm=algo,
                primary_metric_name=spec.primary_metric,
                primary_metric_value=primary_val,
                metrics=metrics,
                feature_importances=importances,
                diagnostics=diagnostics,
                artifact_path=str(artifact_file),
            )
        )

    return results


def load_artifact(artifact_path: str) -> dict[str, Any]:
    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at {artifact_path}")
    return joblib.load(path)


def _raw_predict(pipeline: Pipeline, problem_type: str, df: pd.DataFrame) -> np.ndarray:
    if problem_type == "classification":
        return pipeline.predict_proba(df)[:, 1]
    return pipeline.predict(df)


def predict_with_explanation(
    artifact: dict[str, Any], raw_features: dict[str, Any]
) -> dict[str, Any]:
    task_name = artifact["task_name"]
    spec = get_task_spec(task_name)
    pipeline: Pipeline = artifact["pipeline"]
    baseline: dict[str, Any] = artifact["reference_stats"]["baseline_record"]

    cleaned = coerce_feature_record(task_name, raw_features)
    df_row = pd.DataFrame([cleaned], columns=spec.feature_names)
    pred_val = float(_raw_predict(pipeline, spec.problem_type, df_row)[0])

    # Build perturbed batch (one row per feature replaced by training baseline) in one vectorized pass
    perturbed_rows = []
    for fname in spec.feature_names:
        row_copy = dict(cleaned)
        row_copy[fname] = baseline[fname]
        perturbed_rows.append(row_copy)
    df_pert = pd.DataFrame(perturbed_rows, columns=spec.feature_names)
    pert_preds = _raw_predict(pipeline, spec.problem_type, df_pert)

    explanations = []
    for fname, p_val in zip(spec.feature_names, pert_preds):
        delta = float(pred_val - float(p_val))
        explanations.append(
            {
                "feature": fname,
                "value": cleaned[fname],
                "contribution": round(delta, 4 if spec.problem_type == "classification" else 2),
                "direction": "increases" if delta >= 0 else "decreases",
            }
        )
    explanations.sort(key=lambda x: abs(x["contribution"]), reverse=True)

    if spec.problem_type == "classification":
        prob = round(pred_val, 4)
        if prob >= 0.65:
            label = "High Churn Risk"
        elif prob >= 0.35:
            label = "Moderate Churn Risk"
        else:
            label = "Low Churn Risk"
        return {
            "cleaned_features": cleaned,
            "prediction_value": prob,
            "prediction_label": label,
            "probability": prob,
            "explanations": explanations,
        }

    forecast = round(pred_val, 2)
    return {
        "cleaned_features": cleaned,
        "prediction_value": forecast,
        "prediction_label": f"${forecast:,.2f} est. quarterly revenue",
        "probability": None,
        "explanations": explanations,
    }


def compute_drift(artifact: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("At least one record is required to compute drift")

    task_name = artifact["task_name"]
    spec = get_task_spec(task_name)
    ref_stats = artifact["reference_stats"]
    cleaned_rows = [coerce_feature_record(task_name, r) for r in records]
    df_cur = pd.DataFrame(cleaned_rows, columns=spec.feature_names)

    eps = 1e-4
    feature_drifts: list[dict[str, Any]] = []
    max_psi = 0.0

    for f in spec.features:
        if f.kind == "numeric":
            ref = ref_stats["numeric"][f.name]
            edges = [
                (-np.inf if i == 0 else (np.inf if i == len(ref["edges"]) - 1 else float(e)))
                for i, e in enumerate(ref["edges"])
            ]
            arr_cur = df_cur[f.name].to_numpy(dtype=float)
            counts, _ = np.histogram(arr_cur, bins=edges)
            cur_props = counts / max(len(arr_cur), 1)
            ref_props = np.asarray(ref["proportions"], dtype=float)

            p = np.clip(ref_props, eps, 1.0)
            q = np.clip(cur_props, eps, 1.0)
            psi = float(np.sum((q - p) * np.log(q / p)))

            ks_stat, ks_pval = ks_2samp(np.asarray(ref["sample"], dtype=float), arr_cur)
            status = "critical" if psi >= 0.25 else ("warning" if psi >= 0.10 else "ok")
            max_psi = max(max_psi, psi)
            feature_drifts.append(
                {
                    "feature": f.name,
                    "kind": "numeric",
                    "psi": round(psi, 4),
                    "ks_stat": round(float(ks_stat), 4),
                    "p_value": round(float(ks_pval), 4),
                    "ref_mean": round(float(ref["mean"]), 3),
                    "cur_mean": round(float(np.mean(arr_cur)), 3),
                    "status": status,
                }
            )
        else:
            ref_dist: dict[str, float] = ref_stats["categorical"][f.name]
            cur_vc = df_cur[f.name].astype(str).value_counts(normalize=True).to_dict()
            cats = sorted(set(ref_dist.keys()) | set(cur_vc.keys()))
            psi = 0.0
            tvd = 0.0
            for c in cats:
                p_val = max(ref_dist.get(c, 0.0), eps)
                q_val = max(float(cur_vc.get(c, 0.0)), eps)
                psi += (q_val - p_val) * float(np.log(q_val / p_val))
                tvd += 0.5 * abs(ref_dist.get(c, 0.0) - float(cur_vc.get(c, 0.0)))
            status = "critical" if psi >= 0.25 else ("warning" if psi >= 0.10 else "ok")
            max_psi = max(max_psi, psi)
            feature_drifts.append(
                {
                    "feature": f.name,
                    "kind": "categorical",
                    "psi": round(psi, 4),
                    "ks_stat": round(tvd, 4),
                    "p_value": None,
                    "ref_mean": None,
                    "cur_mean": None,
                    "status": status,
                }
            )

    feature_drifts.sort(key=lambda x: x["psi"], reverse=True)
    overall = "critical" if max_psi >= 0.25 else ("warning" if max_psi >= 0.10 else "ok")
    return {
        "sample_size": len(cleaned_rows),
        "overall_status": overall,
        "max_psi": round(max_psi, 4),
        "feature_drifts": feature_drifts,
    }
