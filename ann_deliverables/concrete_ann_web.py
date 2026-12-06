#!/usr/bin/env python3
"""Browser-based popup UI for concrete ANN data entry in headless environments."""

import csv
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import train_custom_concrete_ann as workflow


INPUT_COLUMNS = {
    "Cement_pct",
    "SilicaFume_pct",
    "HealingAgent_pct",
    "TestAge_days",
    "FineAggregate_kg_m3",
    "CoarseAggregate_kg_m3",
}
TARGET_COLUMNS = workflow.DEFAULT_TARGETS
MAX_REQUEST_BYTES = 2 * 1024 * 1024

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Concrete Strength ANN</title>
  <style>
    :root { font-family: system-ui, sans-serif; color: #1a202c; background: #f7fafc; }
    body { max-width: 1280px; margin: 0 auto; padding: 20px; }
    h1 { margin-bottom: 6px; }
    .note { background: #fff8dc; border-left: 4px solid #d69e2e; padding: 12px; }
    .panel { background: white; border: 1px solid #cbd5e0; border-radius: 8px; padding: 16px; margin: 16px 0; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }
    label { display: block; font-size: .9rem; font-weight: 600; }
    input { box-sizing: border-box; width: 100%; padding: 8px; margin-top: 4px; }
    .check { display: inline-flex; gap: 8px; align-items: center; margin: 8px 18px 8px 0; }
    .check input { width: auto; margin: 0; }
    button { border: 0; border-radius: 5px; background: #2b6cb0; color: white; padding: 9px 14px; cursor: pointer; margin: 6px 6px 6px 0; }
    button.secondary { background: #4a5568; }
    button.danger { background: #c53030; }
    button:disabled { opacity: .5; cursor: wait; }
    .table-wrap { overflow: auto; max-height: 360px; }
    table { border-collapse: collapse; width: 100%; white-space: nowrap; font-size: .85rem; }
    th, td { border: 1px solid #cbd5e0; padding: 6px 8px; text-align: left; }
    th { background: #edf2f7; position: sticky; top: 0; }
    #status { white-space: pre-wrap; margin-top: 12px; }
    .error { color: #c53030; }
    .success { color: #276749; }
    dialog { border: 0; border-radius: 8px; box-shadow: 0 8px 36px #0005; width: min(900px, 94vw); max-height: 90vh; overflow: auto; }
    dialog::backdrop { background: #0007; }
    .metrics { overflow: auto; }
    .figure-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 12px; }
    .figure-grid figure { margin: 0; border: 1px solid #cbd5e0; padding: 8px; background: white; }
    .figure-grid img { max-width: 100%; height: auto; }
    .figure-grid figcaption { font-weight: 600; padding: 6px; }
    #batchTableWrap { overflow: auto; max-height: 260px; margin: 10px 0; }
    #batchPlot { max-width: 100%; height: auto; border: 1px solid #cbd5e0; margin-top: 12px; }
  </style>
</head>
<body>
  <h1>Concrete Strength ANN</h1>
  <p>Enter mix proportions and age to get predicted compressive and flexural strength.</p>
  <p class="note"><strong>Model limitation:</strong> the included reference model was trained using approximate values digitized from manuscript charts, not raw laboratory measurements. Its predictions and performance are illustrative only.</p>

  <section class="panel">
    <h2>Predict strength from mix inputs</h2>
    <p>Strengths are outputs. You do not enter compressive or flexural strength to make a prediction.</p>
    <p id="modelSource" role="status">Loading model...</p>
    <button id="predictButton" class="secondary" disabled>Enter mix inputs and predict strength</button>
    <h3>Reference model performance</h3>
    <div id="referenceMetrics" class="metrics"></div>
    <h3>Regression and training diagnostic charts</h3>
    <div id="trainingFigures" class="figure-grid"></div>
    <div id="predictionStatus" role="status"></div>
  </section>

  <details class="panel">
    <summary><strong>Optional: train/refit using your measured dataset</strong></summary>
    <p>This section requires measured compressive and flexural strengths for each training row. Those are targets, not inputs for predicting a new mix.</p>
    <section>
      <h2>Enter one measured training row</h2>
      <div class="grid">
        <label>Mix ID<input id="MixID" placeholder="e.g. Mix-01"></label>
        <label>Curing age (days)<input id="TestAge_days" type="number" step="any"></label>
        <label>Cement (%)<input id="Cement_pct" type="number" step="any"></label>
        <label>Silica fume (%)<input id="SilicaFume_pct" type="number" step="any"></label>
        <label>Healing agent (%)<input id="HealingAgent_pct" type="number" step="any"></label>
        <label>Fine aggregate (kg/m³)<input id="FineAggregate_kg_m3" type="number" step="any"></label>
        <label>Coarse aggregate (kg/m³)<input id="CoarseAggregate_kg_m3" type="number" step="any"></label>
        <label>Measured compressive strength (MPa)<input id="CompressiveStrength_MPa" type="number" step="any"></label>
        <label>Measured flexural strength (MPa)<input id="FlexuralStrength_MPa" type="number" step="any"></label>
      </div>
      <div>
        <label class="check"><input id="useHealing" type="checkbox" checked> Use healing agent as an input</label>
        <label class="check"><input id="useFine" type="checkbox"> Use fine aggregate as an input</label>
        <label class="check"><input id="useCoarse" type="checkbox"> Use coarse aggregate as an input</label>
      </div>
      <button id="addRow">Add row to dataset</button>
    </section>

    <section>
      <h2>Training dataset (<span id="rowCount">0</span> rows)</h2>
      <div class="table-wrap">
        <table>
          <thead><tr id="tableHead"></tr></thead>
          <tbody id="dataRows"></tbody>
        </table>
      </div>
      <button id="trainButton">Train ANN and create results</button>
      <div id="status" role="status"></div>
      <div id="metrics"></div>
    </section>
  </details>

  <dialog id="predictDialog">
    <div>
      <h2>Predict strengths for multiple mixes</h2>
      <p>Add one or more mix inputs below. Strengths are outputs and are not entered here.</p>
      <div class="panel">
        <label for="predictionCsv">Import multiple mixes from CSV</label>
        <input id="predictionCsv" type="file" accept=".csv,text/csv">
        <button id="importPredictionCsv" class="secondary" type="button">Import CSV rows</button>
        <a href="/prediction-template.csv" download>Download input CSV template</a>
        <p>CSV needs a header row with MixID (optional) and every input used by the active model. Do not include strength columns.</p>
      </div>
      <div id="predictionFields" class="grid"></div>
      <div id="predictionResult" role="status"></div>
      <button id="addPredictionRow" type="button">Add mix to prediction list</button>
      <button id="calculatePrediction" type="button">Predict all listed mixes</button>
      <button id="clearPredictionRows" class="danger" type="button">Clear list</button>
      <button id="closePredictionDialog" class="secondary" type="button">Close</button>
      <div id="batchTableWrap"></div>
      <a id="downloadBatch" href="/batch-mix-predictions.csv" download hidden>Download batch predictions CSV</a>
      <img id="batchPlot" alt="Predicted compressive and flexural strength charts" hidden>
    </div>
  </dialog>

<script>
const fields = [
  ["MixID", "Mix ID", "text"],
  ["TestAge_days", "Curing age (days)", "number"],
  ["Cement_pct", "Cement (%)", "number"],
  ["SilicaFume_pct", "Silica fume (%)", "number"],
  ["HealingAgent_pct", "Healing agent (%)", "number"],
  ["FineAggregate_kg_m3", "Fine aggregate (kg/m³)", "number"],
  ["CoarseAggregate_kg_m3", "Coarse aggregate (kg/m³)", "number"],
  ["CompressiveStrength_MPa", "Measured compressive strength (MPa)", "number"],
  ["FlexuralStrength_MPa", "Measured flexural strength (MPa)", "number"]
];
const labels = Object.fromEntries(fields.map(([key, label]) => [key, label]));
labels.CompressiveStrength_MPa = "Predicted compressive strength (MPa)";
labels.FlexuralStrength_MPa = "Predicted flexural strength (MPa)";
let rows = [];
let modelInputs = [];
let predictionRows = [];
const status = document.getElementById("status");
const predictionStatus = document.getElementById("predictionStatus");
const inputNames = () => {
  const names = ["Cement_pct", "SilicaFume_pct", "TestAge_days"];
  if (document.getElementById("useHealing").checked) names.push("HealingAgent_pct");
  if (document.getElementById("useFine").checked) names.push("FineAggregate_kg_m3");
  if (document.getElementById("useCoarse").checked) names.push("CoarseAggregate_kg_m3");
  return names;
};

function renderRows() {
  const body = document.getElementById("dataRows");
  const head = document.getElementById("tableHead");
  body.replaceChildren();
  head.replaceChildren();
  for (const [key, label] of fields) {
    const th = document.createElement("th");
    th.textContent = label;
    head.append(th);
  }
  const removeHeading = document.createElement("th");
  removeHeading.textContent = "Action";
  head.append(removeHeading);
  rows.forEach((row, index) => {
    const tr = document.createElement("tr");
    for (const [key] of fields) {
      const td = document.createElement("td");
      td.textContent = row[key] ?? "";
      tr.append(td);
    }
    const action = document.createElement("td");
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "danger";
    remove.textContent = "Remove";
    remove.addEventListener("click", () => { rows.splice(index, 1); renderRows(); });
    action.append(remove);
    tr.append(action);
    body.append(tr);
  });
  document.getElementById("rowCount").textContent = String(rows.length);
}

document.getElementById("addRow").addEventListener("click", () => {
  const row = {};
  for (const [key] of fields) row[key] = document.getElementById(key).value.trim();
  const required = ["MixID", "TestAge_days", "Cement_pct", "SilicaFume_pct",
    "CompressiveStrength_MPa", "FlexuralStrength_MPa"];
  if (document.getElementById("useHealing").checked) required.push("HealingAgent_pct");
  if (document.getElementById("useFine").checked) required.push("FineAggregate_kg_m3");
  if (document.getElementById("useCoarse").checked) required.push("CoarseAggregate_kg_m3");
  const missing = required.filter(key => !row[key]);
  if (missing.length) {
    status.className = "error";
    status.textContent = "Enter values for: " + missing.map(key => labels[key]).join(", ");
    return;
  }
  for (const key of required.filter(key => key !== "MixID")) {
    if (!Number.isFinite(Number(row[key]))) {
      status.className = "error";
      status.textContent = labels[key] + " must be a finite number.";
      return;
    }
    row[key] = String(Number(row[key]));
  }
  rows.push(row);
  for (const [key] of fields) document.getElementById(key).value = "";
  status.className = "";
  status.textContent = "";
  renderRows();
});

document.getElementById("trainButton").addEventListener("click", async event => {
  if (rows.length < 7 || new Set(rows.map(row => row.MixID)).size < 7) {
    status.className = "error";
    status.textContent = "Enter rows from at least seven distinct Mix IDs.";
    return;
  }
  const button = event.currentTarget;
  button.disabled = true;
  status.className = "";
  status.textContent = "Training ANN; please wait...";
  try {
    const response = await fetch("/train", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({rows, inputColumns: inputNames()})
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Training failed.");
    modelInputs = result.inputColumns;
    document.getElementById("predictButton").disabled = false;
    status.className = "success";
    status.textContent = "Training complete. Selected architecture: " + result.architecture
      + "\nResults saved in " + result.outputDir;
    document.getElementById("modelSource").textContent =
      "Using the model trained on your measured dataset. Input fields: "
      + result.inputColumns.map(column => labels[column] || column).join(", ");
    predictionStatus.textContent = "The new-mix form uses only those model inputs.";
    const table = document.createElement("table");
    const headers = ["Output", "Split", "Pearson R", "R²", "MSE (MPa²)", "RMSE (MPa)"];
    const thead = document.createElement("tr");
    headers.forEach(text => { const th = document.createElement("th"); th.textContent = text; thead.append(th); });
    table.append(thead);
    result.testMetrics.forEach(metric => {
      const tr = document.createElement("tr");
      [metric.Output, metric.Split, metric.PearsonR, metric.R2, metric.MSE_MPa2, metric.RMSE_MPa]
        .forEach(value => { const td = document.createElement("td"); td.textContent = value; tr.append(td); });
      table.append(tr);
    });
    const container = document.getElementById("metrics");
    container.replaceChildren(table);
  } catch (error) {
    status.className = "error";
    status.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

document.getElementById("predictButton").addEventListener("click", () => {
  const container = document.getElementById("predictionFields");
  container.replaceChildren();
  predictionRows = [];
  renderPredictionRows();
  document.getElementById("downloadBatch").hidden = true;
  const mixLabel = document.createElement("label");
  mixLabel.textContent = "Mix ID (optional)";
  const mixInput = document.createElement("input");
  mixInput.id = "predict_MixID";
  mixInput.type = "text";
  mixInput.placeholder = "Auto-generated if blank";
  mixLabel.append(mixInput);
  container.append(mixLabel);
  for (const column of modelInputs) {
    const label = document.createElement("label");
    label.textContent = labels[column] || column;
    const input = document.createElement("input");
    input.type = "number";
    input.step = "any";
    input.id = "predict_" + column;
    input.required = true;
    label.append(input);
    container.append(label);
  }
  document.getElementById("predictionResult").textContent = "";
  document.getElementById("batchPlot").hidden = true;
  document.getElementById("predictDialog").showModal();
});

function renderPredictionRows() {
  const container = document.getElementById("batchTableWrap");
  container.replaceChildren();
  if (!predictionRows.length) return;
  const table = document.createElement("table");
  const header = document.createElement("tr");
  ["Mix ID", ...modelInputs.map(column => labels[column] || column), "Action"].forEach(text => {
    const th = document.createElement("th");
    th.textContent = text;
    header.append(th);
  });
  table.append(header);
  predictionRows.forEach((row, index) => {
    const tr = document.createElement("tr");
    [row.MixID, ...modelInputs.map(column => row.inputs[column])].forEach(value => {
      const td = document.createElement("td");
      td.textContent = value;
      tr.append(td);
    });
    const action = document.createElement("td");
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "danger";
    remove.textContent = "Remove";
    remove.addEventListener("click", () => {
      predictionRows.splice(index, 1);
      renderPredictionRows();
    });
    action.append(remove);
    tr.append(action);
    table.append(tr);
  });
  container.append(table);
}

document.getElementById("addPredictionRow").addEventListener("click", () => {
  const inputs = {};
  for (const column of modelInputs) {
    const value = document.getElementById("predict_" + column).value;
    if (!value || !Number.isFinite(Number(value))) {
      document.getElementById("predictionResult").textContent = (labels[column] || column)
        + " must be a finite number before adding this mix.";
      return;
    }
    inputs[column] = Number(value);
  }
  const mixID = document.getElementById("predict_MixID").value.trim()
    || "Mix-" + String(predictionRows.length + 1).padStart(2, "0");
  predictionRows.push({MixID: mixID, inputs});
  for (const column of modelInputs) document.getElementById("predict_" + column).value = "";
  document.getElementById("predict_MixID").value = "";
  document.getElementById("predictionResult").textContent =
    predictionRows.length + " mix(es) queued for prediction.";
  renderPredictionRows();
});

document.getElementById("importPredictionCsv").addEventListener("click", async event => {
  const fileInput = document.getElementById("predictionCsv");
  if (!fileInput.files.length) {
    document.getElementById("predictionResult").textContent = "Choose a CSV file first.";
    return;
  }
  const button = event.currentTarget;
  button.disabled = true;
  try {
    const csvText = await fileInput.files[0].text();
    const response = await fetch("/import-csv", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({csvText})
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Could not import CSV.");
    predictionRows.push(...result.rows);
    renderPredictionRows();
    document.getElementById("predictionResult").textContent =
      "Imported " + result.rows.length + " row(s). " + predictionRows.length
      + " mix(es) are queued for prediction.";
    document.getElementById("batchPlot").hidden = true;
    document.getElementById("downloadBatch").hidden = true;
  } catch (error) {
    document.getElementById("predictionResult").textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

document.getElementById("clearPredictionRows").addEventListener("click", () => {
  predictionRows = [];
  renderPredictionRows();
  document.getElementById("predictionResult").textContent = "Prediction list cleared.";
  document.getElementById("batchPlot").hidden = true;
});

document.getElementById("closePredictionDialog").addEventListener("click", () => {
  document.getElementById("predictDialog").close();
});

document.getElementById("predictDialog").addEventListener("click", event => {
  if (event.target === event.currentTarget) event.currentTarget.close();
});

document.getElementById("calculatePrediction").addEventListener("click", async () => {
  if (!predictionRows.length) {
    document.getElementById("predictionResult").textContent =
      "Add at least one mix to the prediction list first.";
    return;
  }
  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({mixes: predictionRows})
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Prediction failed.");
    const table = document.createElement("table");
    const header = document.createElement("tr");
    ["Mix ID", "Predicted compressive strength (MPa)", "Predicted flexural strength (MPa)"]
      .forEach(text => { const th = document.createElement("th"); th.textContent = text; header.append(th); });
    table.append(header);
    for (const row of result.predictions) {
      const tr = document.createElement("tr");
      [row.MixID, row.CompressiveStrength_MPa.toFixed(3), row.FlexuralStrength_MPa.toFixed(3)]
        .forEach(value => { const td = document.createElement("td"); td.textContent = value; tr.append(td); });
      table.append(tr);
    }
    const resultPanel = document.getElementById("predictionResult");
    resultPanel.replaceChildren(table);
    const plot = document.getElementById("batchPlot");
    plot.src = result.plotUrl + "?t=" + Date.now();
    plot.hidden = false;
    document.getElementById("downloadBatch").hidden = false;
    predictionStatus.textContent = result.predictions.length
      + " mix(es) predicted. Results: " + result.outputPath
      + " | Charts: " + result.plotPath;
  } catch (error) {
    document.getElementById("predictionResult").textContent = error.message;
  }
});

async function loadModelInfo() {
  try {
    const response = await fetch("/model-info");
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "No model is available.");
    modelInputs = result.inputColumns;
    document.getElementById("predictButton").disabled = false;
    document.getElementById("modelSource").textContent =
      result.source + ". Prediction inputs: "
      + modelInputs.map(column => labels[column] || column).join(", ");
    const table = document.createElement("table");
    const header = document.createElement("tr");
    ["Output", "Split", "Pearson R", "R²", "MSE (MPa²)", "RMSE (MPa)"].forEach(text => {
      const th = document.createElement("th");
      th.textContent = text;
      header.append(th);
    });
    table.append(header);
    for (const metric of result.metrics) {
      const tr = document.createElement("tr");
      [metric.Output, metric.Split, metric.PearsonR, metric.R2, metric.MSE_MPa2, metric.RMSE_MPa]
        .forEach(value => { const td = document.createElement("td"); td.textContent = value; tr.append(td); });
      table.append(tr);
    }
    document.getElementById("referenceMetrics").replaceChildren(table);
    const figureNames = [
      ["regression", "Regression analysis (Train, Validation, Test, All)"],
      ["performance", "Training performance (MSE)"],
      ["error_histogram", "Error histogram (20 bins)"],
      ["training_state", "Training state (gradient, LM damping, validation checks)"]
    ];
    const figures = document.getElementById("trainingFigures");
    figures.replaceChildren();
    for (const [name, caption] of figureNames) {
      const figure = document.createElement("figure");
      const image = document.createElement("img");
      image.src = "/training-figures/" + name + ".png";
      image.alt = caption;
      const figcaption = document.createElement("figcaption");
      figcaption.textContent = caption;
      figure.append(image, figcaption);
      figures.append(figure);
    }
  } catch (error) {
    document.getElementById("modelSource").textContent = error.message;
    document.getElementById("predictButton").disabled = true;
  }
}
renderRows();
loadModelInfo();
</script>
</body>
</html>
"""


def create_server(output_dir, host="127.0.0.1", port=8000):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_model = Path(__file__).resolve().parent / "ann_results_chart_estimates" / "best_chart_estimate_ann.npz"
    reference_metrics = (
        Path(__file__).resolve().parent
        / "ann_results_chart_estimates"
        / "chart_estimate_selected_metrics.csv"
    )

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status_code, body, content_type):
            payload = body.encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def _send_json(self, status_code, body):
            self._send(status_code, json.dumps(body), "application/json; charset=utf-8")

        def _read_json(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_REQUEST_BYTES:
                raise ValueError("Request body is empty or too large.")
            try:
                value = json.loads(self.rfile.read(length))
            except json.JSONDecodeError as error:
                raise ValueError("Request body must be valid JSON.") from error
            if not isinstance(value, dict):
                raise ValueError("Request body must be a JSON object.")
            return value

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                self._send(200, HTML_PAGE, "text/html; charset=utf-8")
            elif path == "/model-info":
                try:
                    info = self._model_info()
                    self._send_json(200, info)
                except (OSError, ValueError) as error:
                    self._send_json(503, {"error": str(error)})
            elif path == "/prediction-template.csv":
                try:
                    model_path, _, _, _ = self._active_model()
                    model = workflow.load_model(model_path)
                    output = io.StringIO(newline="")
                    writer = csv.writer(output, lineterminator="\n")
                    writer.writerow(("MixID", *model["input_columns"]))
                    self._send(200, output.getvalue(), "text/csv; charset=utf-8")
                except (OSError, ValueError) as error:
                    self._send_json(503, {"error": str(error)})
            elif path.startswith("/training-figures/"):
                name = path.removeprefix("/training-figures/")
                figure_names = {
                    "regression.png": ("regression_r2.png", "chart_estimate_regression.png"),
                    "performance.png": (
                        "training_performance.png",
                        "chart_estimate_training_performance.png",
                    ),
                    "error_histogram.png": ("error_histogram.png", "chart_estimate_error_histogram.png"),
                    "training_state.png": ("training_state.png", "chart_estimate_training_state.png"),
                }
                if name not in figure_names:
                    self._send(404, "Not found", "text/plain; charset=utf-8")
                    return
                try:
                    _, _, _, figure_dir = self._active_model()
                    filename = (
                        figure_names[name][0]
                        if figure_dir == output_dir
                        else figure_names[name][1]
                    )
                    figure_path = figure_dir / filename
                    if not figure_path.is_file():
                        self._send(404, "Training figure not found.", "text/plain; charset=utf-8")
                        return
                    payload = figure_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(payload)
                except (OSError, ValueError) as error:
                    self._send_json(503, {"error": str(error)})
            elif path == "/batch-prediction-plot.png":
                plot_path = output_dir / "batch_strength_predictions.png"
                if not plot_path.is_file():
                    self._send(404, "Run a batch prediction first.", "text/plain; charset=utf-8")
                    return
                payload = plot_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)
            elif path == "/batch-mix-predictions.csv":
                csv_path = output_dir / "batch_mix_predictions.csv"
                if not csv_path.is_file():
                    self._send(404, "Run a batch prediction first.", "text/plain; charset=utf-8")
                    return
                payload = csv_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="batch_mix_predictions.csv"')
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)
            else:
                self._send(404, "Not found", "text/plain; charset=utf-8")

        def do_POST(self):
            try:
                request = self._read_json()
                if self.path == "/train":
                    self._train(request)
                elif self.path == "/import-csv":
                    self._import_csv(request)
                elif self.path == "/predict":
                    self._predict_batch(request)
                else:
                    self._send_json(404, {"error": "Unknown endpoint."})
            except (ValueError, KeyError, TypeError) as error:
                self._send_json(400, {"error": str(error)})
            except (OSError, np.linalg.LinAlgError, FloatingPointError) as error:
                self._send_json(500, {"error": f"Could not complete the ANN operation: {error}"})

        def _train(self, request):
            rows = request.get("rows")
            input_columns = request.get("inputColumns")
            if not isinstance(rows, list) or not isinstance(input_columns, list):
                raise ValueError("Training request must include rows and inputColumns lists.")
            if len(input_columns) != len(set(input_columns)):
                raise ValueError("Input column names must be unique.")
            if not set(workflow.DEFAULT_INPUTS[:2] + ("TestAge_days",)).issubset(input_columns):
                raise ValueError("Cement, silica fume, and curing age are required model inputs.")
            if not set(input_columns).issubset(INPUT_COLUMNS):
                raise ValueError("One or more selected input fields are not supported.")
            if len(rows) < 7:
                raise ValueError("Enter rows from at least seven distinct Mix IDs.")
            if any(not isinstance(row, dict) for row in rows):
                raise ValueError("Each training row must be an object.")
            if any(not str(row.get("MixID", "")).strip() for row in rows):
                raise ValueError("Mix ID is required for every row.")
            mix_ids = np.array([str(row["MixID"]).strip() for row in rows], dtype=str)
            if len(np.unique(mix_ids)) < 7:
                raise ValueError("Enter rows from at least seven distinct Mix IDs.")
            try:
                x = np.array(
                    [[float(row[column]) for column in input_columns] for row in rows],
                    dtype=float,
                )
                y = np.array(
                    [[float(row[target]) for target in TARGET_COLUMNS] for row in rows],
                    dtype=float,
                )
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    "All selected inputs and measured strength targets must be entered as numbers."
                ) from error
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("Inputs and measured strengths must be finite numbers.")

            result = workflow.run_training_data(
                rows,
                mix_ids,
                x,
                y,
                output_dir,
                tuple(input_columns),
                TARGET_COLUMNS,
                seed=2026,
            )
            test_metrics = [
                {
                    key: item[key]
                    for key in ("Output", "Split", "PearsonR", "R2", "MSE_MPa2", "RMSE_MPa")
                }
                for item in result["selected_metrics"]
                if item["Split"] == "Test"
            ]
            self._send_json(
                200,
                {
                    "architecture": f"{len(input_columns)}-{result['selected_hidden']}-2",
                    "inputColumns": list(input_columns),
                    "testMetrics": test_metrics,
                    "outputDir": str(output_dir),
                },
            )

        def _import_csv(self, request):
            csv_text = request.get("csvText")
            if not isinstance(csv_text, str) or not csv_text.strip():
                raise ValueError("The uploaded CSV is empty.")
            if len(csv_text.encode("utf-8")) > MAX_REQUEST_BYTES:
                raise ValueError("CSV file exceeds the 2 MB upload limit.")
            model_path, _, _, _ = self._active_model()
            model = workflow.load_model(model_path)
            input_columns = model["input_columns"]
            try:
                reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
                if not reader.fieldnames:
                    raise ValueError("CSV must include a header row.")
                headers = [header.strip() for header in reader.fieldnames]
                if len(headers) != len(set(headers)):
                    raise ValueError("CSV contains duplicate column names.")
                reader.fieldnames = headers
                missing = set(input_columns).difference(headers)
                if missing:
                    raise ValueError(
                        "CSV is missing model input column(s): " + ", ".join(sorted(missing))
                    )
                rows = []
                for source_row in reader:
                    if not source_row or all(
                        value is None or not value.strip() for value in source_row.values()
                    ):
                        continue
                    if None in source_row:
                        raise ValueError("A CSV row has more values than the header.")
                    if len(rows) >= 500:
                        raise ValueError("Import at most 500 mixes per file.")
                    parsed_inputs = {}
                    for column in input_columns:
                        value = source_row.get(column)
                        if value is None or not value.strip():
                            raise ValueError(
                                f"CSV row {reader.line_num} has a blank {column} value."
                            )
                        try:
                            number = float(value)
                        except ValueError as error:
                            raise ValueError(
                                f"CSV row {reader.line_num}: {column} must be numeric."
                            ) from error
                        if not np.isfinite(number):
                            raise ValueError(
                                f"CSV row {reader.line_num}: {column} must be finite."
                            )
                        parsed_inputs[column] = number
                    mix_id = (source_row.get("MixID") or "").strip()
                    if not mix_id:
                        mix_id = f"Mix-{len(rows) + 1:02d}"
                    rows.append({"MixID": mix_id, "inputs": parsed_inputs})
            except csv.Error as error:
                raise ValueError(f"Could not parse CSV: {error}") from error
            if not rows:
                raise ValueError("CSV contains a header but no mix rows.")
            self._send_json(200, {"rows": rows})

        def _active_model(self):
            trained_model = output_dir / "trained_concrete_ann.npz"
            if trained_model.is_file():
                return (
                    trained_model,
                    output_dir / "selected_metrics.csv",
                    "Model trained from your measured dataset",
                    output_dir,
                )
            if reference_model.is_file():
                return (
                    reference_model,
                    reference_metrics,
                    "Reference model trained on approximate chart-digitized values (illustrative only)",
                    reference_model.parent,
                )
            raise ValueError(
                "No trained model is available. Run the chart-estimate demo or train with measured data."
            )

        def _model_info(self):
            model_path, metrics_path, source, _ = self._active_model()
            model = workflow.load_model(model_path)
            metrics = []
            if metrics_path.is_file():
                with metrics_path.open(newline="", encoding="utf-8-sig") as source_file:
                    metrics = list(csv.DictReader(source_file))
            return {
                "source": source,
                "inputColumns": list(model["input_columns"]),
                "metrics": metrics,
            }

        def _predict_batch(self, request):
            model_path, _, _, _ = self._active_model()
            model = workflow.load_model(model_path)
            mixes = request.get("mixes")
            if not isinstance(mixes, list) or not mixes:
                raise ValueError("Add at least one mix before requesting predictions.")
            if len(mixes) > 500:
                raise ValueError("Predict at most 500 mixes per batch.")
            if any(not isinstance(mix, dict) for mix in mixes):
                raise ValueError("Each mix must include an inputs object.")
            mix_ids = [str(mix.get("MixID", "")).strip() for mix in mixes]
            if any(not mix_id for mix_id in mix_ids):
                raise ValueError("Every prediction row must have a Mix ID.")
            try:
                x = np.array(
                    [
                        [float(mix["inputs"][column]) for column in model["input_columns"]]
                        for mix in mixes
                    ],
                    dtype=float,
                )
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("Enter numeric values for every model input on every mix.") from error
            if not np.isfinite(x).all():
                raise ValueError("Prediction inputs must be finite numbers.")
            scaled_x = workflow.ann.normalize(x, model["x_min"], model["x_max"])
            scaled_prediction = workflow.ann.predict(
                model["parameters"], scaled_x, model["hidden"], len(model["target_columns"])
            )
            prediction = scaled_prediction * (model["y_max"] - model["y_min"]) + model["y_min"]
            result_rows = []
            response_rows = []
            for index, mix in enumerate(mixes):
                row = {"MixID": mix_ids[index]}
                row.update(
                    {
                        column: mix["inputs"][column]
                        for column in model["input_columns"]
                    }
                )
                response = {"MixID": mix_ids[index]}
                for output, target in enumerate(model["target_columns"]):
                    value = float(prediction[index, output])
                    row[f"{target}_Predicted_MPa"] = f"{value:.6f}"
                    response[target] = value
                result_rows.append(row)
                response_rows.append(response)

            prediction_path = output_dir / "batch_mix_predictions.csv"
            workflow.ann.write_csv(prediction_path, tuple(result_rows[0].keys()), result_rows)
            plot_path = output_dir / "batch_strength_predictions.png"
            self._plot_batch_predictions(mix_ids, prediction, plot_path)
            self._send_json(
                200,
                {
                    "predictions": response_rows,
                    "outputPath": str(prediction_path),
                    "downloadUrl": "/batch-mix-predictions.csv",
                    "plotPath": str(plot_path),
                    "plotUrl": "/batch-prediction-plot.png",
                },
            )

        def _plot_batch_predictions(self, mix_ids, predictions, plot_path):
            positions = np.arange(len(mix_ids))
            figure_width = min(max(9, len(mix_ids) * 0.45), 30)
            figure, axes = plt.subplots(2, 1, figsize=(figure_width, 8), sharex=True)
            for index, (axis, target, label, color) in enumerate(
                zip(
                    axes,
                    TARGET_COLUMNS,
                    ("Predicted compressive strength (MPa)", "Predicted flexural strength (MPa)"),
                    ("#2b6cb0", "#dd6b20"),
                )
            ):
                axis.plot(
                    positions,
                    predictions[:, index],
                    marker="o",
                    linewidth=1.8,
                    color=color,
                )
                axis.set_ylabel(label)
                axis.grid(alpha=0.25)
            axes[-1].set_xticks(positions)
            axes[-1].set_xticklabels(mix_ids, rotation=45, ha="right", fontsize=7)
            axes[-1].set_xlabel("Mix ID")
            figure.suptitle("ANN-predicted concrete strengths by mix")
            figure.tight_layout()
            figure.savefig(plot_path, dpi=200)
            plt.close(figure)

        def log_message(self, format_string, *args):
            print(f"[ANN GUI] {self.address_string()} - {format_string % args}")

    return ThreadingHTTPServer((host, port), Handler)


def start_web_gui(output_dir, host="0.0.0.0", port=8000):
    server = create_server(output_dir, host, port)
    print(f"ANN data-entry app is running on port {server.server_port}.")
    print("In Codespaces, open the Ports panel and open/forward that port in your browser.")
    print("Press Ctrl+C in this terminal to stop the app.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping ANN data-entry app.")
    finally:
        server.server_close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the browser-based concrete ANN data-entry app.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "ann_results_gui",
    )
    arguments = parser.parse_args()
    start_web_gui(arguments.output, arguments.host, arguments.port)
