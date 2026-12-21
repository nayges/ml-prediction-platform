import { useCallback, useEffect, useState } from "react";
import { Activity, BarChart3, Cpu, FileSpreadsheet, Sliders } from "lucide-react";
import { api } from "./api/client";
import { BatchScoring } from "./pages/BatchScoring";
import { DriftMonitor } from "./pages/DriftMonitor";
import { LivePredictor } from "./pages/LivePredictor";
import { OverviewRegistry } from "./pages/OverviewRegistry";
import type { DriftReport, ModelVersion, OverviewResponse, TaskName, TaskSpec } from "./types/api";

type Tab = "overview" | "predictor" | "batch" | "drift";

export default function App() {
  const [tasks, setTasks] = useState<TaskSpec[]>([]);
  const [activeTaskName, setActiveTaskName] = useState<TaskName>("customer_churn");
  const [activeTab, setActiveTab] = useState<Tab>("overview");
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [models, setModels] = useState<ModelVersion[]>([]);
  const [driftReports, setDriftReports] = useState<DriftReport[]>([]);
  const [loading, setLoading] = useState(true);
  const [training, setTraining] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async (tName: TaskName) => {
    try {
      const [ov, mods, drifts] = await Promise.all([
        api.getOverview(),
        api.listModels(tName),
        api.listDriftReports(tName),
      ]);
      setOverview(ov);
      setModels(mods);
      setDriftReports(drifts);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load platform data");
    }
  }, []);

  useEffect(() => {
    (async () => {
      setLoading(true);
      try {
        const taskList = await api.getTasks();
        setTasks(taskList);
        await loadData("customer_churn");
      } catch (err) {
        setError(err instanceof Error ? err.message : "Backend unavailable");
      } finally {
        setLoading(false);
      }
    })();
  }, [loadData]);

  useEffect(() => {
    if (tasks.length > 0) {
      void loadData(activeTaskName);
    }
  }, [activeTaskName, tasks.length, loadData]);

  const activeTask = tasks.find((t) => t.name === activeTaskName) ?? tasks[0] ?? null;

  const handlePromote = async (id: number) => {
    await api.promoteModel(id);
    await loadData(activeTaskName);
  };

  const handleTrain = async () => {
    setTraining(true);
    try {
      await api.trainModels({
        task_name: activeTaskName,
        dataset_rows: 1000,
        cv_folds: 5,
        random_seed: Math.floor(Math.random() * 500) + 10,
        auto_promote: true,
      });
      await loadData(activeTaskName);
    } finally {
      setTraining(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-50">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-4 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-600 text-white shadow-xs">
              <Cpu className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-slate-900">ML Prediction Platform</h1>
              <p className="text-xs text-slate-500">Model Registry • Explainable Inference • PSI/KS Drift Monitor</p>
            </div>
          </div>

          <div className="flex items-center gap-2 rounded-lg bg-slate-100 p-1">
            {tasks.map((t) => (
              <button
                key={t.name}
                type="button"
                onClick={() => setActiveTaskName(t.name)}
                data-testid={`task-switch-${t.name}`}
                className={`rounded-md px-3 py-1.5 text-xs font-semibold transition-colors ${
                  activeTaskName === t.name
                    ? "bg-white text-indigo-700 shadow-xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {t.display_name}
              </button>
            ))}
          </div>
        </div>

        <nav className="mx-auto flex max-w-7xl gap-1 overflow-x-auto px-4 sm:px-6">
          {(
            [
              ["overview", "Overview & Registry", BarChart3],
              ["predictor", "Live Predictor", Sliders],
              ["batch", "Batch Scoring", FileSpreadsheet],
              ["drift", "Drift Monitor", Activity],
            ] as const
          ).map(([id, label, Icon]) => (
            <button
              key={id}
              type="button"
              onClick={() => setActiveTab(id)}
              data-testid={`tab-${id}`}
              className={`inline-flex items-center gap-2 border-b-2 px-4 py-3 text-xs font-semibold transition-colors ${
                activeTab === id
                  ? "border-indigo-600 text-indigo-700"
                  : "border-transparent text-slate-500 hover:border-slate-300 hover:text-slate-800"
              }`}
            >
              <Icon className="h-4 w-4" />
              {label}
            </button>
          ))}
        </nav>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {error && (
          <div className="mb-4 rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-xs font-medium text-rose-700">
            {error}
          </div>
        )}

        {loading || !activeTask ? (
          <div className="rounded-xl border border-slate-200 bg-white p-10 text-center text-sm text-slate-500">
            Loading ML Prediction Platform...
          </div>
        ) : (
          <>
            {activeTab === "overview" && (
              <OverviewRegistry
                task={activeTask}
                overview={overview}
                models={models}
                onPromote={handlePromote}
                onTrain={handleTrain}
                training={training}
              />
            )}
            {activeTab === "predictor" && (
              <LivePredictor task={activeTask} onPredicted={() => void loadData(activeTaskName)} />
            )}
            {activeTab === "batch" && (
              <BatchScoring task={activeTask} onScored={() => void loadData(activeTaskName)} />
            )}
            {activeTab === "drift" && (
              <DriftMonitor
                task={activeTask}
                reports={driftReports}
                onChecked={() => loadData(activeTaskName)}
              />
            )}
          </>
        )}
      </main>
    </div>
  );
}
