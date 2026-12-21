import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Sliders, Sparkles } from "lucide-react";
import { api } from "../api/client";
import type { Prediction, TaskSpec } from "../types/api";

interface Props {
  task: TaskSpec;
  onPredicted: () => void;
}

export function LivePredictor({ task, onPredicted }: Props) {
  const [values, setValues] = useState<Record<string, number | string>>({});
  const [result, setResult] = useState<Prediction | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const defaults: Record<string, number | string> = {};
    for (const f of task.features) {
      defaults[f.name] = f.default;
    }
    setValues(defaults);
    setResult(null);
    setError(null);
  }, [task]);

  const runPrediction = async (overrideValues?: Record<string, number | string>) => {
    setLoading(true);
    setError(null);
    try {
      const pred = await api.predictSingle({
        task_name: task.name,
        features: overrideValues ?? values,
      });
      setResult(pred);
      onPredicted();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed");
    } finally {
      setLoading(false);
    }
  };

  const applyPreset = (preset: "high" | "low") => {
    const next = { ...values };
    if (task.name === "customer_churn") {
      if (preset === "high") {
        Object.assign(next, {
          tenure_months: 3,
          monthly_charges: 155,
          support_tickets_90d: 8,
          usage_score: 18,
          payment_delays_12m: 4,
          seats_count: 3,
          contract_type: "month-to-month",
          plan_tier: "starter",
        });
      } else {
        Object.assign(next, {
          tenure_months: 54,
          monthly_charges: 65,
          support_tickets_90d: 1,
          usage_score: 88,
          payment_delays_12m: 0,
          seats_count: 32,
          contract_type: "two-year",
          plan_tier: "enterprise",
        });
      }
    } else {
      if (preset === "high") {
        Object.assign(next, {
          active_users: 420,
          avg_session_minutes: 62,
          marketing_spend: 20000,
          historical_mrr: 38000,
          expansion_signals: 9,
          seasonality_index: 1.25,
          industry: "fintech",
          region: "north_america",
        });
      } else {
        Object.assign(next, {
          active_users: 35,
          avg_session_minutes: 12,
          marketing_spend: 1500,
          historical_mrr: 3000,
          expansion_signals: 1,
          seasonality_index: 0.85,
          industry: "ecommerce",
          region: "apac",
        });
      }
    }
    setValues(next);
    void runPrediction(next);
  };

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Feature Controls */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-5">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2">
            <Sliders className="h-4 w-4 text-indigo-600" />
            <h2 className="text-sm font-semibold text-slate-900">Feature Inputs ({task.display_name})</h2>
          </div>
          <div className="flex gap-1.5">
            <button
              type="button"
              onClick={() => applyPreset("high")}
              className="rounded-md border border-slate-200 px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              {task.name === "customer_churn" ? "High Risk" : "Enterprise"}
            </button>
            <button
              type="button"
              onClick={() => applyPreset("low")}
              className="rounded-md border border-slate-200 px-2 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              {task.name === "customer_churn" ? "Healthy" : "SMB"}
            </button>
          </div>
        </div>

        <div className="mt-4 space-y-4">
          {task.features.map((f) => (
            <div key={f.name}>
              <div className="mb-1 flex items-center justify-between text-xs">
                <label htmlFor={`feat-${f.name}`} className="font-medium text-slate-700">
                  {f.label}
                </label>
                <span className="font-mono font-semibold text-indigo-700">
                  {f.unit === "$" ? `$${values[f.name] ?? f.default}` : `${values[f.name] ?? f.default}${f.unit ? ` ${f.unit}` : ""}`}
                </span>
              </div>
              {f.kind === "numeric" ? (
                <input
                  id={`feat-${f.name}`}
                  type="range"
                  min={f.min_val ?? 0}
                  max={f.max_val ?? 100}
                  step={f.step ?? 1}
                  value={Number(values[f.name] ?? f.default)}
                  onChange={(e) => setValues({ ...values, [f.name]: Number(e.target.value) })}
                  className="h-2 w-full cursor-pointer accent-indigo-600"
                />
              ) : (
                <select
                  id={`feat-${f.name}`}
                  value={String(values[f.name] ?? f.default)}
                  onChange={(e) => setValues({ ...values, [f.name]: e.target.value })}
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-sm text-slate-800 focus:border-indigo-500 focus:outline-none"
                >
                  {f.categories.map((cat) => (
                    <option key={cat} value={cat}>
                      {cat}
                    </option>
                  ))}
                </select>
              )}
            </div>
          ))}
        </div>

        <button
          type="button"
          onClick={() => void runPrediction()}
          disabled={loading}
          data-testid="btn-run-prediction"
          className="mt-6 flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white shadow-xs hover:bg-indigo-700 disabled:opacity-60"
        >
          <Sparkles className="h-4 w-4" />
          {loading ? "Scoring..." : "Run Real-Time Prediction"}
        </button>

        {error && <p className="mt-3 rounded-lg bg-rose-50 p-2.5 text-xs text-rose-700">{error}</p>}
      </div>

      {/* Prediction & Explainability */}
      <div className="space-y-6 lg:col-span-7">
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
          <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">Live Inference Output</div>
          {result ? (
            <div className="mt-3" data-testid="prediction-result-card">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <div className="text-3xl font-bold text-slate-900">
                  {result.probability !== null
                    ? `${(result.probability * 100).toFixed(1)}%`
                    : `$${result.prediction_value.toLocaleString(undefined, { maximumFractionDigits: 2 })}`}
                </div>
                <span
                  className={`rounded-full px-3 py-1 text-xs font-semibold ${
                    result.probability !== null
                      ? result.probability >= 0.65
                        ? "bg-rose-100 text-rose-800"
                        : result.probability >= 0.35
                        ? "bg-amber-100 text-amber-800"
                        : "bg-emerald-100 text-emerald-800"
                      : "bg-indigo-100 text-indigo-800"
                  }`}
                >
                  {result.prediction_label}
                </span>
              </div>
              <div className="mt-3 flex flex-wrap gap-4 text-xs text-slate-500">
                <span>Model: <strong className="font-mono text-slate-700">{result.version_tag}</strong></span>
                <span>Algorithm: <strong className="capitalize text-slate-700">{result.algorithm.replace(/_/g, " ")}</strong></span>
                <span>Latency: <strong className="text-slate-700">{result.latency_ms} ms</strong></span>
                <span>Log ID: <strong className="font-mono text-slate-700">#{result.id}</strong></span>
              </div>
            </div>
          ) : (
            <div className="mt-4 rounded-lg border border-dashed border-slate-200 bg-slate-50 p-6 text-center text-sm text-slate-500">
              Adjust the feature sliders or pick a preset and click <strong>Run Real-Time Prediction</strong> to see the
              model score and per-feature local explanations.
            </div>
          )}
        </div>

        {result && (
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <h3 className="text-sm font-semibold text-slate-900">Local Feature Explanations</h3>
            <p className="mb-4 text-xs text-slate-500">
              Per-feature prediction contribution relative to the training dataset baseline
            </p>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={result.explanations}
                  layout="vertical"
                  margin={{ top: 4, right: 24, left: 30, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" tick={{ fontSize: 11 }} />
                  <YAxis dataKey="feature" type="category" width={130} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <ReferenceLine x={0} stroke="#64748b" />
                  <Bar isAnimationActive={false} dataKey="contribution" name="Contribution" radius={[4, 4, 4, 4]}>
                    {result.explanations.map((entry) => (
                      <Cell
                        key={entry.feature}
                        fill={entry.contribution >= 0 ? "#e11d48" : "#10b981"}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
