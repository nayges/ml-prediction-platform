import type {
  BatchPredictResponse,
  DriftReport,
  ModelVersion,
  OverviewResponse,
  Prediction,
  TaskName,
  TaskSpec,
} from "../types/api";

const BASE = "/api/v1";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: init?.body instanceof FormData ? undefined : { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getTasks: () => req<TaskSpec[]>("/tasks"),
  getOverview: () => req<OverviewResponse>("/overview"),
  listModels: (taskName?: TaskName) =>
    req<ModelVersion[]>(taskName ? `/models?task_name=${taskName}` : "/models"),
  promoteModel: (versionId: number) =>
    req<ModelVersion>(`/models/${versionId}/promote`, { method: "POST" }),
  trainModels: (payload: {
    task_name: TaskName;
    dataset_rows?: number;
    cv_folds?: number;
    random_seed?: number;
    auto_promote?: boolean;
  }) => req<{ run_id: number; versions: ModelVersion[] }>("/models/train", {
    method: "POST",
    body: JSON.stringify(payload),
  }),
  predictSingle: (payload: {
    task_name: TaskName;
    model_version_id?: number;
    features: Record<string, number | string>;
  }) => req<Prediction>("/predictions/single", {
    method: "POST",
    body: JSON.stringify(payload),
  }),
  predictBatch: (payload: {
    task_name: TaskName;
    records: Record<string, number | string>[];
  }) => req<BatchPredictResponse>("/predictions/batch", {
    method: "POST",
    body: JSON.stringify(payload),
  }),
  predictBatchCsv: (taskName: TaskName, file: File) => {
    const fd = new FormData();
    fd.append("task_name", taskName);
    fd.append("file", file);
    return req<BatchPredictResponse>("/predictions/batch-csv", {
      method: "POST",
      body: fd,
    });
  },
  listPredictions: (taskName?: TaskName, limit = 30) =>
    req<Prediction[]>(taskName ? `/predictions?task_name=${taskName}&limit=${limit}` : `/predictions?limit=${limit}`),
  exportPredictionsUrl: (taskName?: TaskName) =>
    taskName ? `${BASE}/predictions/export.csv?task_name=${taskName}` : `${BASE}/predictions/export.csv`,
  checkDrift: (payload: {
    task_name: TaskName;
    source: "mild_shift" | "severe_shift" | "recent_predictions";
    sample_size?: number;
  }) => req<DriftReport>("/drift/check", {
    method: "POST",
    body: JSON.stringify(payload),
  }),
  listDriftReports: (taskName?: TaskName) =>
    req<DriftReport[]>(taskName ? `/drift/reports?task_name=${taskName}` : "/drift/reports"),
};
