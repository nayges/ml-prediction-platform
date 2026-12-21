import { useState } from "react";
import { Download, FileSpreadsheet, Play, Upload } from "lucide-react";
import { api } from "../api/client";
import type { BatchPredictResponse, TaskSpec } from "../types/api";

interface Props {
  task: TaskSpec;
  onScored: () => void;
}

const SAMPLE_BATCHES = {
  customer_churn: [
    { tenure_months: 3, monthly_charges: 145, support_tickets_90d: 7, usage_score: 22, payment_delays_12m: 3, seats_count: 4, contract_type: "month-to-month", plan_tier: "starter" },
    { tenure_months: 42, monthly_charges: 75, support_tickets_90d: 1, usage_score: 86, payment_delays_12m: 0, seats_count: 25, contract_type: "two-year", plan_tier: "enterprise" },
    { tenure_months: 14, monthly_charges: 95, support_tickets_90d: 3, usage_score: 58, payment_delays_12m: 1, seats_count: 10, contract_type: "one-year", plan_tier: "growth" },
  ],
  revenue_forecast: [
    { active_users: 340, avg_session_minutes: 52, marketing_spend: 16500, historical_mrr: 32000, expansion_signals: 8, seasonality_index: 1.2, industry: "fintech", region: "north_america" },
    { active_users: 95, avg_session_minutes: 24, marketing_spend: 4200, historical_mrr: 8500, expansion_signals: 3, seasonality_index: 1.0, industry: "saas", region: "europe" },
    { active_users: 45, avg_session_minutes: 15, marketing_spend: 1800, historical_mrr: 3200, expansion_signals: 1, seasonality_index: 0.9, industry: "ecommerce", region: "apac" },
  ],
};

export function BatchScoring({ task, onScored }: Props) {
  const [jsonInput, setJsonInput] = useState<string>(JSON.stringify(SAMPLE_BATCHES[task.name], null, 2));
  const [batchResult, setBatchResult] = useState<BatchPredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadSample = () => {
    setJsonInput(JSON.stringify(SAMPLE_BATCHES[task.name], null, 2));
    setError(null);
  };

  const runJsonBatch = async () => {
    setLoading(true);
    setError(null);
    try {
      const parsed = JSON.parse(jsonInput);
      if (!Array.isArray(parsed) || parsed.length === 0) {
        throw new Error("Input must be a non-empty JSON array of feature objects.");
      }
      const res = await api.predictBatch({ task_name: task.name, records: parsed });
      setBatchResult(res);
      onScored();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Batch scoring failed");
    } finally {
      setLoading(false);
    }
  };

  const handleCsvUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.predictBatchCsv(task.name, file);
      setBatchResult(res);
      onScored();
    } catch (err) {
      setError(err instanceof Error ? err.message : "CSV upload failed");
    } finally {
      setLoading(false);
      e.target.value = "";
    }
  };

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Batch Scoring & CSV Export</h2>
            <p className="text-xs text-slate-500">
              Score multiple {task.display_name} records via JSON payload or CSV file upload.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={loadSample}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <FileSpreadsheet className="h-3.5 w-3.5" />
              Load Sample Batch
            </button>
            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-medium text-indigo-700 hover:bg-indigo-100">
              <Upload className="h-3.5 w-3.5" />
              Upload CSV
              <input type="file" accept=".csv" onChange={handleCsvUpload} className="hidden" />
            </label>
            <a
              href={api.exportPredictionsUrl(task.name)}
              download
              className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-1.5 text-xs font-medium text-emerald-700 hover:bg-emerald-100"
            >
              <Download className="h-3.5 w-3.5" />
              Export History CSV
            </a>
          </div>
        </div>

        <textarea
          value={jsonInput}
          onChange={(e) => setJsonInput(e.target.value)}
          rows={8}
          className="mt-4 w-full rounded-lg border border-slate-300 bg-slate-50 p-3 font-mono text-xs text-slate-800 focus:border-indigo-500 focus:bg-white focus:outline-none"
        />

        <div className="mt-3 flex items-center justify-between">
          {error ? <p className="text-xs font-medium text-rose-600">{error}</p> : <span />}
          <button
            type="button"
            onClick={runJsonBatch}
            disabled={loading}
            data-testid="btn-run-batch"
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-60"
          >
            <Play className="h-3.5 w-3.5" />
            {loading ? "Scoring Batch..." : "Run Batch Scoring"}
          </button>
        </div>
      </div>

      {batchResult && (
        <div className="rounded-xl border border-slate-200 bg-white shadow-xs" data-testid="batch-results-table">
          <div className="flex flex-wrap items-center justify-between border-b border-slate-200 px-5 py-3.5">
            <h3 className="text-sm font-semibold text-slate-900">
              Scored {batchResult.count} Records ({batchResult.version_tag})
            </h3>
            <span className="text-xs font-medium text-slate-600">
              Mean Score:{" "}
              <strong>
                {task.problem_type === "classification"
                  ? `${(batchResult.mean_prediction * 100).toFixed(1)}%`
                  : `$${batchResult.mean_prediction.toLocaleString()}`}
              </strong>
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 font-semibold uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-2.5">Log ID</th>
                  <th className="px-4 py-2.5">Prediction</th>
                  <th className="px-4 py-2.5">Label</th>
                  <th className="px-4 py-2.5">Top Driver</th>
                  <th className="px-4 py-2.5">Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {batchResult.predictions.map((p) => {
                  const top = p.explanations[0];
                  return (
                    <tr key={p.id}>
                      <td className="px-4 py-2.5 font-mono text-slate-600">#{p.id}</td>
                      <td className="px-4 py-2.5 font-semibold text-slate-900">
                        {p.probability !== null ? `${(p.probability * 100).toFixed(1)}%` : `$${p.prediction_value.toLocaleString()}`}
                      </td>
                      <td className="px-4 py-2.5 text-slate-700">{p.prediction_label}</td>
                      <td className="px-4 py-2.5 font-mono text-slate-600">
                        {top ? `${top.feature} (${top.contribution >= 0 ? "+" : ""}${top.contribution})` : "—"}
                      </td>
                      <td className="px-4 py-2.5 text-slate-500">{p.latency_ms} ms</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
