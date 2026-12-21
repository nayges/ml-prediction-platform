import { defineConfig } from "@playwright/test";
import path from "node:path";

const ROOT = path.resolve(import.meta.dirname, "../..");
const PYTHON = process.env.PYTHON || path.join(ROOT, ".venv/bin/python");
const DATABASE_URL =
  process.env.DATABASE_URL ||
  "postgresql+psycopg://mlpred:mlpred_local_dev@localhost:5433/mlpred_e2e";
const ARTIFACTS_DIR = process.env.ARTIFACTS_DIR || path.join(ROOT, "artifacts-e2e");

export default defineConfig({
  testDir: ".",
  timeout: 60_000,
  retries: 0,
  workers: 1,
  use: {
    baseURL: "http://127.0.0.1:5202",
    viewport: { width: 1440, height: 900 },
    screenshot: "only-on-failure",
  },
  webServer: [
    {
      command: `DATABASE_URL="${DATABASE_URL}" ARTIFACTS_DIR="${ARTIFACTS_DIR}" "${PYTHON}" -m alembic upgrade head && DATABASE_URL="${DATABASE_URL}" ARTIFACTS_DIR="${ARTIFACTS_DIR}" "${PYTHON}" -m app.seed && DATABASE_URL="${DATABASE_URL}" ARTIFACTS_DIR="${ARTIFACTS_DIR}" "${PYTHON}" -m uvicorn app.main:app --host 127.0.0.1 --port 8102`,
      cwd: path.join(ROOT, "backend"),
      url: "http://127.0.0.1:8102/api/v1/health",
      reuseExistingServer: false,
      timeout: 120_000,
    },
    {
      command: "npm run dev -- --host 127.0.0.1 --port 5202",
      cwd: path.join(ROOT, "frontend"),
      url: "http://127.0.0.1:5202",
      reuseExistingServer: false,
      timeout: 60_000,
    },
  ],
});
