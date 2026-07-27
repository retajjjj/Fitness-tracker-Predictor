import io
import sys
import os
import joblib
import pandas as pd
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

sys.path.append(str(Path(__file__).resolve().parent))
from pipeline import predict_exercise, count_reps, REQUIRED_INPUT_COLS

ARTIFACT_PATH = os.path.join(os.path.dirname(__file__), "model_artifact.joblib")

app = FastAPI(
    title="Barbell Exercise Recognition API",
    description="Upload accelerometer + gyroscope data (200ms/5Hz resampled) "
    "for a single set and get back the predicted exercise and rep count.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_artifact = None


def get_artifact():
    global _artifact
    if _artifact is None:
        if not os.path.exists(ARTIFACT_PATH):
            raise HTTPException(
                status_code=503,
                detail="Model artifact not found on server. Run train_deploy_model.py first.",
            )
        _artifact = joblib.load(ARTIFACT_PATH)
    return _artifact


@app.get("/health")
def health():
    ok = os.path.exists(ARTIFACT_PATH)
    return {"status": "ok" if ok else "model_missing"}


@app.get("/api/info")
def info():
    artifact = get_artifact()
    return {
        "classes": artifact.get("classes"),
        "held_out_accuracy": artifact.get("held_out_accuracy"),
        "required_columns": REQUIRED_INPUT_COLS,
        "expected_sampling": "200ms (5Hz) resampled data, one 'set' per upload",
    }


def _read_upload_to_df(raw_bytes: bytes, filename: str) -> pd.DataFrame:
    try:
        if filename.lower().endswith((".csv", ".txt")):
            df = pd.read_csv(io.BytesIO(raw_bytes))
        else:
            raise ValueError("Only .csv files are supported.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not parse file: {e}")

    missing = [c for c in REQUIRED_INPUT_COLS if c not in df.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"CSV is missing required columns: {missing}. "
            f"Expected columns: {REQUIRED_INPUT_COLS}",
        )
    return df


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    artifact = get_artifact()
    raw_bytes = await file.read()
    df = _read_upload_to_df(raw_bytes, file.filename)

    try:
        label, confidence, proba, n_rows = predict_exercise(df, artifact)
        reps = count_reps(df, label)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    return JSONResponse(
        {
            "predicted_exercise": label,
            "confidence": round(confidence, 4),
            "estimated_reps": reps,
            "rows_used": n_rows,
            "class_probabilities": {k: round(v, 4) for k, v in sorted(proba.items(), key=lambda x: -x[1])},
        }
    )


@app.get("/", response_class=HTMLResponse)
def home():
    return HTML_PAGE


HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Barbell Exercise Recognition</title>
<style>
  :root {
    --bg: #0f1115;
    --card: #171a21;
    --accent: #4f8cff;
    --accent2: #38d9a9;
    --text: #eef1f6;
    --muted: #9aa4b2;
    --border: #262b35;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at top, #1a1f2b 0%, var(--bg) 60%);
    color: var(--text);
    min-height: 100vh;
    display: flex;
    justify-content: center;
    padding: 40px 16px;
  }
  .wrap { width: 100%; max-width: 640px; }
  h1 { font-size: 1.6rem; margin-bottom: 4px; }
  p.subtitle { color: var(--muted); margin-top: 0; margin-bottom: 28px; }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 28px;
    margin-bottom: 20px;
  }
  .dropzone {
    border: 2px dashed var(--border);
    border-radius: 12px;
    padding: 36px 20px;
    text-align: center;
    cursor: pointer;
    transition: border-color .15s, background .15s;
  }
  .dropzone.drag { border-color: var(--accent); background: #1c2230; }
  .dropzone p { margin: 6px 0; color: var(--muted); }
  .dropzone strong { color: var(--text); }
  input[type=file] { display: none; }
  button {
    width: 100%;
    margin-top: 16px;
    padding: 13px;
    border: none;
    border-radius: 10px;
    background: var(--accent);
    color: white;
    font-size: 1rem;
    font-weight: 600;
    cursor: pointer;
    transition: opacity .15s;
  }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  button:hover:not(:disabled) { opacity: 0.9; }
  #filename { color: var(--accent2); font-weight: 600; }
  .result { display: none; }
  .result.show { display: block; }
  .badge {
    display: inline-block;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    color: #0f1115;
    font-weight: 700;
    font-size: 1.4rem;
    padding: 6px 18px;
    border-radius: 999px;
    text-transform: capitalize;
  }
  .metrics { display: flex; gap: 14px; margin-top: 18px; flex-wrap: wrap; }
  .metric {
    flex: 1;
    min-width: 120px;
    background: #11141a;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
    text-align: center;
  }
  .metric .value { font-size: 1.6rem; font-weight: 700; }
  .metric .label { color: var(--muted); font-size: 0.8rem; margin-top: 2px; }
  .proba-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-top: 8px;
    font-size: 0.85rem;
  }
  .proba-label { width: 70px; text-transform: capitalize; color: var(--muted); }
  .proba-bar-bg { flex: 1; background: #11141a; border-radius: 6px; overflow: hidden; height: 10px; }
  .proba-bar { height: 100%; background: var(--accent); }
  .error {
    background: #2a1518;
    border: 1px solid #5b2530;
    color: #ff9c9c;
    padding: 12px 16px;
    border-radius: 10px;
    margin-top: 16px;
    display: none;
  }
  .error.show { display: block; }
  .spinner {
    display: none;
    width: 20px; height: 20px;
    border: 3px solid rgba(255,255,255,0.25);
    border-top-color: white;
    border-radius: 50%;
    animation: spin 0.7s linear infinite;
    margin: 0 auto;
  }
  .spinner.show { display: block; }
  @keyframes spin { to { transform: rotate(360deg); } }
  code { background: #11141a; padding: 2px 6px; border-radius: 4px; }
  footer { text-align: center; color: var(--muted); font-size: 0.8rem; margin-top: 24px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Barbell Exercise Recognition</h1>
  <p class="subtitle">Upload one set of accelerometer + gyroscope data (CSV) and get the predicted exercise and rep count.</p>

  <div class="card">
    <div class="dropzone" id="dropzone">
      <p><strong>Click to choose a CSV file</strong> or drag it here</p>
      <p>Required columns: <code>acc_x, acc_y, acc_z, gyr_x, gyr_y, gyr_z</code></p>
      <p id="filename"></p>
      <input type="file" id="fileInput" accept=".csv,.txt">
    </div>
    <button id="predictBtn" disabled>Analyze set</button>
    <div class="spinner" id="spinner"></div>
    <div class="error" id="errorBox"></div>
  </div>

  <div class="card result" id="resultCard">
    <div style="text-align:center;">
      <span class="badge" id="labelBadge">-</span>
    </div>
    <div class="metrics">
      <div class="metric">
        <div class="value" id="repsValue">-</div>
        <div class="label">Estimated Reps</div>
      </div>
      <div class="metric">
        <div class="value" id="confValue">-</div>
        <div class="label">Confidence</div>
      </div>
      <div class="metric">
        <div class="value" id="rowsValue">-</div>
        <div class="label">Rows used</div>
      </div>
    </div>
    <div style="margin-top:20px;">
      <div style="color:var(--muted); font-size:0.85rem; margin-bottom:6px;">Class probabilities</div>
      <div id="probaList"></div>
    </div>
  </div>

  <footer>Model: Random Forest &middot; Trained on MetaMotion IMU data</footer>
</div>

<script>
const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const filenameEl = document.getElementById('filename');
const predictBtn = document.getElementById('predictBtn');
const spinner = document.getElementById('spinner');
const errorBox = document.getElementById('errorBox');
const resultCard = document.getElementById('resultCard');

let selectedFile = null;

dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('drag'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag'));
dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('drag');
  if (e.dataTransfer.files.length) {
    selectedFile = e.dataTransfer.files[0];
    filenameEl.textContent = selectedFile.name;
    predictBtn.disabled = false;
  }
});
fileInput.addEventListener('change', () => {
  if (fileInput.files.length) {
    selectedFile = fileInput.files[0];
    filenameEl.textContent = selectedFile.name;
    predictBtn.disabled = false;
  }
});

predictBtn.addEventListener('click', async () => {
  if (!selectedFile) return;
  errorBox.classList.remove('show');
  resultCard.classList.remove('show');
  spinner.classList.add('show');
  predictBtn.disabled = true;

  const formData = new FormData();
  formData.append('file', selectedFile);

  try {
    const resp = await fetch('/api/predict', { method: 'POST', body: formData });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || 'Prediction failed');
    }
    document.getElementById('labelBadge').textContent = data.predicted_exercise;
    document.getElementById('repsValue').textContent = data.estimated_reps;
    document.getElementById('confValue').textContent = Math.round(data.confidence * 100) + '%';
    document.getElementById('rowsValue').textContent = data.rows_used;

    const probaList = document.getElementById('probaList');
    probaList.innerHTML = '';
    for (const [label, p] of Object.entries(data.class_probabilities)) {
      const row = document.createElement('div');
      row.className = 'proba-row';
      row.innerHTML = `
        <div class="proba-label">${label}</div>
        <div class="proba-bar-bg"><div class="proba-bar" style="width:${p*100}%"></div></div>
        <div>${Math.round(p*100)}%</div>
      `;
      probaList.appendChild(row);
    }
    resultCard.classList.add('show');
  } catch (err) {
    errorBox.textContent = err.message;
    errorBox.classList.add('show');
  } finally {
    spinner.classList.remove('show');
    predictBtn.disabled = false;
  }
});
</script>
</body>
</html>
"""