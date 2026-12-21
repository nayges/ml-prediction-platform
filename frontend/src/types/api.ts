export type TaskName = "customer_churn" | "revenue_forecast";

export interface FeatureSpec {
  name: string;
  label: string;
  kind: "numeric" | "categorical";
  default: number | string;
  min_val: number | null;
  max_val: number | null;
  step: number | null;
  categories: string[];
  unit: string;
}

export interface TaskSpec {
  name: TaskName;
  display_name: string;
  problem_type: "classification" | "regression";
  target_name: string;
  primary_metric: string;
  higher_is_better: boolean;
  description: string;
  algorithms: string[];
  features: FeatureSpec[];
}

export interface FeatureImportance {
  feature: string;
  importance: number;
  std: number;
}

export interface ModelVersion {
  id: number;
  run_id: number;
  task_name: TaskName;
  algorithm: string;
  version_tag: string;
  stage: "staging" | "production" | "archived";
  primary_metric_name: string;
  primary_metric_value: number;
  metrics: Record<string, number>;
  feature_importances: FeatureImportance[];
  diagnostics: {
    roc_curve?: { fpr: number; tpr: number }[];
    calibration_curve?: { mean_predicted: number; fraction_positives: number }[];
    predicted_vs_actual?: { actual: number; predicted: number }[];
    positive_rate?: number;
    residual_mean?: number;
    residual_std?: number;
  };
  created_at: string;
}

export interface ExplanationItem {
  feature: string;
  value: number | string;
  contribution: number;
  direction: "increases" | "decreases";
}

export interface Prediction {
  id: number;
  model_version_id: number;
  version_tag: string;
  algorithm: string;
  task_name: TaskName;
  input_features: Record<string, number | string>;
  prediction_value: number;
  prediction_label: string;
  probability: number | null;
  explanations: ExplanationItem[];
  latency_ms: number;
  source: string;
  created_at: string;
}

export interface BatchPredictResponse {
  task_name: TaskName;
  model_version_id: number;
  version_tag: string;
  count: number;
  mean_prediction: number;
  predictions: Prediction[];
}

export interface FeatureDrift {
  feature: string;
  kind: "numeric" | "categorical";
  psi: number;
  ks_stat: number;
  p_value: number | null;
  ref_mean: number | null;
  cur_mean: number | null;
  status: "ok" | "warning" | "critical";
}

export interface DriftReport {
  id: number;
  model_version_id: number;
  version_tag: string;
  task_name: TaskName;
  sample_size: number;
  overall_status: "ok" | "warning" | "critical";
  max_psi: number;
  feature_drifts: FeatureDrift[];
  created_at: string;
}

export interface OverviewResponse {
  total_models: number;
  production_models: ModelVersion[];
  total_predictions: number;
  total_drift_reports: number;
  latest_drift_by_task: Record<string, DriftReport | null>;
}
