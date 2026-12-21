import { useState } from "react";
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
import { Activity, RefreshCw } from "lucide-react";
import { api } from "../api/client";
import type { DriftReport, TaskSpec } from "../types/api";

interface Props {
  task: TaskSpec;
  reports: DriftReport[];
  onChecked: () => Promise<void>;
}

const STATUS_BADGE: Record<string, string> = {
  ok: "bg-emerald-100 text-emerald-800",
  warning: "bg-amber-100 text-amber-800",
  critical: "bg-rose-100 text-rose-800",
};

export function DriftMonitor({ task, reports, onChecked }: Props) {
  const [source, setSource] = useState<"mild_shift" | "severe_shift" | "recent_predictions">("mild_shift");
  const [checking, setChecking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<number | null>(null);

  const activeReport = reports.find((r) => r.id === selectedId) ?? reports[0] ?? null;

  const runCheck = async () => {
    setChecking(true);
    setError(null);
    try {
      const created = await api.checkDrift({ task_name: task.name, source, sample_size: 180 });
      setSelectedId(created.id);
      await onChecked();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Drift check failed");
    } finally {
      setChecking(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div>
          <h2 className="text-base font-semibold text-slate-900">Data Drift Monitor (PSI & KS-Test)</h2>
          <p className="text-xs text-slate-500">
            Compares incoming feature distributions against the production model&apos;s training reference (Warning ≥ 0.10, Critical ≥ 0.25).
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select
            value={source}
            onChange={(e) => setSource(e.target.value as typeof source)}
            data-testid="select-drift-source"
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800"
          >
            <option value="mild_shift">Simulate Mild Shift</option>
            <option value="severe_shift">Simulate Severe Shift</option>
            <option value="recent_predictions">Recent Logged Predictions</option>
          </select>
          <button
            type="button"
            onClick={runCheck}
            disabled={checking}
            data-testid="btn-run-drift"
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-60"
          >
            {checking ? <RefreshCw className="h-3.5 w-3.5 animate-spin" /> : <Activity className="h-3.5 w-3.5" />}
            {checking ? "Computing..." : "Run Drift Check"}
          </button>
        </div>
      </div>

      {error && <div className="rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-700">{error}</div>}

      {activeReport && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-7">
            <div className="mb-4 flex items-center justify-between">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Population Stability Index by Feature (Report #{activeReport.id})
                </h3>
                <p className="text-xs text-slate-500">
                  Model {activeReport.version_tag} • Sample n={activeReport.sample_size} • Max PSI={activeReport.max_psi}
                </p>
              </div>
              <span className={`rounded-full px-2.5 py-0.5 text-xs font-semibold uppercase ${STATUS_BADGE[activeReport.overall_status]}`}>
                {activeReport.overall_status}
              </span>
            </div>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={activeReport.feature_drifts}
                  layout="vertical"
                  margin={{ top: 4, right: 24, left: 30, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" tick={{ fontSize: 11 }} />
                  <YAxis dataKey="feature" type="category" width={130} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <ReferenceLine x={0.1} stroke="#f59e0b" strokeDasharray="4 4" label={{ value: "Warn 0.10", fontSize: 10, fill: "#b45309" }} />
                  <ReferenceLine x={0.25} stroke="#e11d48" strokeDasharray="4 4" label={{ value: "Crit 0.25", fontSize: 10, fill: "#be123c" }} />
                  <Bar isAnimationActive={false} dataKey="psi" name="PSI" radius={[0, 4, 4, 0]}>
                    {activeReport.feature_drifts.map((fd) => (
                      <Cell
                        key={fd.feature}
                        fill={fd.status === "critical" ? "#e11d48" : fd.status === "warning" ? "#f59e0b" : "#10b981"}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white shadow-xs lg:col-span-5">
            <div className="border-b border-slate-200 px-4 py-3">
              <h3 className="text-sm font-semibold text-slate-900">Per-Feature Drift Diagnostics</h3>
            </div>
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                <thead className="bg-slate-50 font-semibold uppercase text-slate-500">
                  <tr>
                    <th className="px-3 py-2">Feature</th>
                    <th className="px-3 py-2">PSI</th>
                    <th className="px-3 py-2">KS / TVD</th>
                    <th className="px-3 py-2">p-val</th>
                    <th className="px-3 py-2">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {activeReport.feature_drifts.map((fd) => (
                    <tr key={fd.feature}>
                      <td className="px-3 py-2 font-mono text-slate-800">{fd.feature}</td>
                      <td className="px-3 py-2 font-semibold text-slate-900">{fd.psi.toFixed(4)}</td>
                      <td className="px-3 py-2 text-slate-600">{fd.ks_stat.toFixed(4)}</td>
                      <td className="px-3 py-2 text-slate-600">{fd.p_value !== null ? fd.p_value.toFixed(4) : "—"}</td>
                      <td className="px-3 py-2">
                        <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${STATUS_BADGE[fd.status]}`}>
                          {fd.status}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
