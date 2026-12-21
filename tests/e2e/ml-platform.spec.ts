import { expect, test } from "@playwright/test";
import path from "node:path";

const SHOTS_DIR = path.resolve(import.meta.dirname, "../../docs/screenshots");
const CAPTURE = process.env.CAPTURE_SCREENSHOTS === "1";

test.describe("ML Prediction Platform E2E", () => {
  test("1. Overview & Model Registry renders KPIs, churn models, and charts", async ({ page }) => {
    await page.goto("/");
    await expect(page.getByRole("heading", { name: "ML Prediction Platform" })).toBeVisible();
    await expect(page.getByTestId("kpi-prod-model")).toBeVisible();
    await expect(page.getByText("Model Registry & Cross-Validation Comparison")).toBeVisible();
    await expect(page.getByText("Permutation Feature Importance")).toBeVisible();
    if (CAPTURE) {
      await page.waitForTimeout(500);
      await page.screenshot({ path: path.join(SHOTS_DIR, "01-overview-registry.png"), fullPage: true });
    }
  });

  test("2. Switching to Revenue Forecast displays regression metrics and diagnostics", async ({ page }) => {
    await page.goto("/");
    await page.getByTestId("task-switch-revenue_forecast").click();
    await expect(page.getByText("Predicted vs. Actual Revenue")).toBeVisible();
    await expect(page.getByRole("columnheader", { name: "RMSE" })).toBeVisible();
  });

  test("3. Promoting a staging model updates production stage", async ({ page }) => {
    await page.goto("/");
    const promoteBtn = page.locator('button:has-text("Promote")').first();
    await expect(promoteBtn).toBeVisible();
    await promoteBtn.click();
    await expect(page.getByTestId("kpi-prod-model")).toBeVisible();
  });

  test("4. Live Predictor scores a customer and renders local explanations", async ({ page }) => {
    await page.goto("/");
    await page.getByTestId("tab-predictor").click();
    await page.getByRole("button", { name: "High Risk" }).click();
    await expect(page.getByTestId("prediction-result-card")).toBeVisible();
    await expect(page.getByText("Local Feature Explanations")).toBeVisible();
    if (CAPTURE) {
      await page.waitForTimeout(500);
      await page.screenshot({ path: path.join(SHOTS_DIR, "02-live-predictor.png"), fullPage: true });
    }
  });

  test("5. Batch Scoring scores JSON records and renders results table", async ({ page }) => {
    await page.goto("/");
    await page.getByTestId("tab-batch").click();
    await page.getByTestId("btn-run-batch").click();
    await expect(page.getByTestId("batch-results-table")).toBeVisible();
    await expect(page.getByText("Scored 3 Records")).toBeVisible();
    if (CAPTURE) {
      await page.waitForTimeout(400);
      await page.screenshot({ path: path.join(SHOTS_DIR, "03-batch-scoring.png"), fullPage: true });
    }
  });

  test("6. Data Drift Monitor computes PSI & KS-test report", async ({ page }) => {
    await page.goto("/");
    await page.getByTestId("tab-drift").click();
    await page.getByTestId("select-drift-source").selectOption("severe_shift");
    await page.getByTestId("btn-run-drift").click();
    await expect(page.getByText("Population Stability Index by Feature")).toBeVisible();
    await expect(page.getByText("Per-Feature Drift Diagnostics")).toBeVisible();
    if (CAPTURE) {
      await page.waitForTimeout(500);
      await page.screenshot({ path: path.join(SHOTS_DIR, "04-drift-monitor.png"), fullPage: true });
    }
  });
});
