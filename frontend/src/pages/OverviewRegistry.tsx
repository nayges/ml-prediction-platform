import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Activity, Award, CheckCircle2, Layers, Play, RefreshCw, ShieldAlert } from "lucide-react";
import type { ModelVersion, OverviewResponse, TaskSpec } from "../types/api";

interface Props {
  task: TaskSpec;
  overview: OverviewResponse | null;
  models: ModelVersion[];
  onPromote: (id: number) => Promise<void>;
  onTrain: () => Promise<void>;
  training: boolean;
}

const STAGE_STYLES: Record<string, string> = {
  production: "bg-emerald-100 text-emerald-800 border-emerald-200",
  staging: "bg-indigo-100 text-indigo-800 border-indigo-200",
  archived: "bg-slate-100 text-slate-600 border-slate-200",
};

export function OverviewRegistry({ task, overview, models, onPromote, onTrain, training }: Props) {
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [promotingId, setPromotingId] = useState<number | null>(null);

  const prodModel = models.find((m) => m.stage === "production") ?? models[0] ?? null;
  const activeModel = models.find((m) => m.id === selectedId) ?? prodModel;
  const latestDrift = overview?.latest_drift_by_task?.[task.name] ?? null;

  const handlePromote = async (id: number) => {
    setPromotingId(id);
    try {
      await onPromote(id);
    } finally {
      setPromotingId(null);
    }
  };

  return (
    <div className="space-y-6">
      {/* KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-slate-500">
            <span>Production Model</span>
            <Award className="h-4 w-4 text-emerald-600" />
          </div>
          <div className="mt-2 text-lg font-semibold text-slate-900" data-testid="kpi-prod-model">
            {prodModel ? prodModel.algorithm.replace(/_/g, " ") : "None"}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            {prodModel ? `${prodModel.version_tag} • ${prodModel.primary_metric_name.toUpperCase()}: ${prodModel.primary_metric_value}` : "Train a run to populate"}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-slate-500">
            <span>Registered Versions</span>
            <Layers className="h-4 w-4 text-indigo-600" />
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-900" data-testid="kpi-total-models">
            {overview?.total_models ?? models.length}
          </div>
          <div className="mt-1 text-xs text-slate-500">{models.length} versions for {task.display_name}</div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-slate-500">
            <span>Predictions Logged</span>
            <Activity className="h-4 w-4 text-sky-600" />
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-900" data-testid="kpi-total-predictions">
            {overview?.total_predictions ?? 0}
          </div>
          <div className="mt-1 text-xs text-slate-500">Single & batch inference audit trail</div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wider text-slate-500">
            <span>Latest Drift Status</span>
            <ShieldAlert className="h-4 w-4 text-amber-600" />
          </div>
          <div className="mt-2 flex items-center gap-2">
            <span
              className={`inline-flex rounded-full px-2.5 py-0.5 text-xs font-semibold uppercase ${
                latestDrift?.overall_status === "critical"
                  ? "bg-rose-100 text-rose-800"
                  : latestDrift?.overall_status === "warning"
                  ? "bg-amber-100 text-amber-800"
                  : "bg-emerald-100 text-emerald-800"
              }`}
            >
              {latestDrift?.overall_status ?? "No Report"}
            </span>
            {latestDrift && <span className="text-sm font-medium text-slate-700">Max PSI {latestDrift.max_psi}</span>}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            {overview?.total_drift_reports ?? 0} total drift checks stored
          </div>
        </div>
      </div>

      {/* Model Registry Table */}
      <div className="rounded-xl border border-slate-200 bg-white shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Model Registry & Cross-Validation Comparison</h2>
            <p className="text-xs text-slate-500">{task.description}</p>
          </div>
          <button
            type="button"
            onClick={onTrain}
            disabled={training}
            data-testid="btn-train-models"
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white shadow-xs hover:bg-indigo-700 disabled:opacity-60"
          >
            {training ? <RefreshCw className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
            {training ? "Training Pipeline..." : "Train New Run"}
          </button>
        </div>

        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
            <thead className="bg-slate-50 text-xs font-semibold uppercase tracking-wider text-slate-500">
              <tr>
                <th className="px-4 py-3">Version</th>
                <th className="px-4 py-3">Algorithm</th>
                <th className="px-4 py-3">Stage</th>
                {task.problem_type === "classification" ? (
                  <>
                    <th className="px-4 py-3">ROC-AUC</th>
                    <th className="px-4 py-3">CV ROC-AUC</th>
                    <th className="px-4 py-3">PR-AUC</th>
                    <th className="px-4 py-3">F1</th>
                    <th className="px-4 py-3">Brier</th>
                  </>
                ) : (
                  <>
                    <th className="px-4 py-3">R²</th>
                    <th className="px-4 py-3">CV R²</th>
                    <th className="px-4 py-3">RMSE</th>
                    <th className="px-4 py-3">MAE</th>
                    <th className="px-4 py-3">MAPE</th>
                  </>
                )}
                <th className="px-4 py-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {models.map((m) => {
                const isSelected = activeModel?.id === m.id;
                return (
                  <tr
                    key={m.id}
                    onClick={() => setSelectedId(m.id)}
                    className={`cursor-pointer transition-colors hover:bg-slate-50 ${isSelected ? "bg-indigo-50/50" : ""}`}
                  >
                    <td className="px-4 py-3 font-mono text-xs font-medium text-slate-800">{m.version_tag}</td>
                    <td className="px-4 py-3 font-medium capitalize text-slate-900">
                      {m.algorithm.replace(/_/g, " ")}
                    </td>
                    <td className="px-4 py-3">
                      <span
                        className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-medium capitalize ${
                          STAGE_STYLES[m.stage] ?? STAGE_STYLES.archived
                        }`}
                      >
                        {m.stage === "production" && <CheckCircle2 className="h-3 w-3" />}
                        {m.stage}
                      </span>
                    </td>
                    {task.problem_type === "classification" ? (
                      <>
                        <td className="px-4 py-3 font-semibold text-slate-900">{m.metrics.roc_auc?.toFixed(4)}</td>
                        <td className="px-4 py-3 text-slate-600">
                          {m.metrics.cv_roc_auc_mean?.toFixed(4)} ± {m.metrics.cv_roc_auc_std?.toFixed(3)}
                        </td>
                        <td className="px-4 py-3 text-slate-700">{m.metrics.pr_auc?.toFixed(4)}</td>
                        <td className="px-4 py-3 text-slate-700">{m.metrics.f1?.toFixed(4)}</td>
                        <td className="px-4 py-3 text-slate-700">{m.metrics.brier_score?.toFixed(4)}</td>
                      </>
                    ) : (
                      <>
                        <td className="px-4 py-3 font-semibold text-slate-900">{m.metrics.r2?.toFixed(4)}</td>
                        <td className="px-4 py-3 text-slate-600">
                          {m.metrics.cv_r2_mean?.toFixed(4)} ± {m.metrics.cv_r2_std?.toFixed(3)}
                        </td>
                        <td className="px-4 py-3 text-slate-700">${m.metrics.rmse?.toLocaleString()}</td>
                        <td className="px-4 py-3 text-slate-700">${m.metrics.mae?.toLocaleString()}</td>
                        <td className="px-4 py-3 text-slate-700">{((m.metrics.mape ?? 0) * 100).toFixed(2)}%</td>
                      </>
                    )}
                    <td className="px-4 py-3 text-right" onClick={(e) => e.stopPropagation()}>
                      {m.stage !== "production" ? (
                        <button
                          type="button"
                          disabled={promotingId === m.id}
                          onClick={() => handlePromote(m.id)}
                          data-testid={`btn-promote-${m.id}`}
                          className="rounded-md border border-indigo-200 bg-indigo-50 px-2.5 py-1 text-xs font-medium text-indigo-700 hover:bg-indigo-100 disabled:opacity-50"
                        >
                          {promotingId === m.id ? "Promoting..." : "Promote"}
                        </button>
                      ) : (
                        <span className="text-xs font-medium text-emerald-700">Active</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Diagnostic & Feature Importance Charts */}
      {activeModel && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <h3 className="text-sm font-semibold text-slate-900">
              {task.problem_type === "classification"
                ? `ROC & Calibration Curve (${activeModel.version_tag})`
                : `Predicted vs. Actual Revenue (${activeModel.version_tag})`}
            </h3>
            <p className="mb-4 text-xs text-slate-500">
              {task.problem_type === "classification"
                ? "Holdout ROC curve (indigo) and probability calibration curve (emerald)"
                : "Holdout sample comparison of model forecast vs. ground truth (USD)"}
            </p>
            <div className="h-64">
              {task.problem_type === "classification" ? (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={activeModel.diagnostics.roc_curve ?? []}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="fpr" type="number" domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: "False Positive Rate", position: "insideBottom", offset: -2, fontSize: 11 }} />
                    <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: "True Positive Rate", angle: -90, position: "insideLeft", fontSize: 11 }} />
                    <Tooltip />
                    <Line isAnimationActive={false} type="monotone" dataKey="tpr" name="ROC TPR" stroke="#4f46e5" strokeWidth={2.5} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="actual" name="Actual ($)" type="number" tick={{ fontSize: 11 }} />
                    <YAxis dataKey="predicted" name="Predicted ($)" type="number" tick={{ fontSize: 11 }} />
                    <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                    <Scatter isAnimationActive={false} name="Accounts" data={activeModel.diagnostics.predicted_vs_actual ?? []} fill="#4f46e5" />
                  </ScatterChart>
                </ResponsiveContainer>
              )}
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <h3 className="text-sm font-semibold text-slate-900">
              Permutation Feature Importance ({activeModel.version_tag})
            </h3>
            <p className="mb-4 text-xs text-slate-500">
              Holdout {activeModel.primary_metric_name.toUpperCase()} drop when each feature is randomly permuted
            </p>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={activeModel.feature_importances}
                  layout="vertical"
                  margin={{ top: 4, right: 20, left: 30, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" tick={{ fontSize: 11 }} />
                  <YAxis dataKey="feature" type="category" width={125} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar isAnimationActive={false} dataKey="importance" name="Importance" fill="#0ea5e9" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
