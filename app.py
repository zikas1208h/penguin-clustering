"""Enhanced interactive GUI for Antarctic Penguin Morphological Clustering (Bonus B2).

Features:
- Model switcher (GMM Winner, BayesianGMM, K-Means, BisectingKMeans)
- Feature mode toggle (Pure Morphology vs. Morphology + Island & Sex)
- Sliders + numeric inputs + Island/Sex dropdowns + representative presets
- Batch CSV upload (supports clean AND raw Palmer column names), 10-row sample loader,
  live PCA overlay, predictions table, and clustered CSV download.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = BASE_DIR / "models" / "penguin_clustering_bundle.joblib"

RAW_TO_CLEAN_MAP = {
    "culmen length (mm)": "bill_length_mm",
    "bill_length_mm": "bill_length_mm",
    "culmen depth (mm)": "bill_depth_mm",
    "bill_depth_mm": "bill_depth_mm",
    "flipper length (mm)": "flipper_length_mm",
    "flipper_length_mm": "flipper_length_mm",
    "body mass (g)": "body_mass_g",
    "body_mass_g": "body_mass_g",
    "island": "island",
    "sex": "sex",
}


def load_bundle(bundle_path: Path = BUNDLE_PATH) -> dict[str, Any]:
    """Load the multi-model clustering bundle exported by penguin_clustering.ipynb."""
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Model bundle not found at {bundle_path}. Run penguin_clustering.ipynb first."
        )
    return joblib.load(bundle_path)


def _normalize_record(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize either clean or raw Palmer Penguins column names to standard keys."""
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k is None:
            continue
        lk = str(k).strip().lower()
        if lk in RAW_TO_CLEAN_MAP:
            out[RAW_TO_CLEAN_MAP[lk]] = v
    return out


def _distance_scores(distances: np.ndarray, remap: dict[int, int]) -> list[float]:
    """Convert centroid Euclidean distances to normalized similarity scores aligned to 0..2."""
    d_min = float(np.min(distances))
    weights = np.exp(-(distances - d_min))
    weights = weights / (np.sum(weights) + 1e-12)
    aligned = [0.0, 0.0, 0.0]
    for orig_idx, w in enumerate(weights):
        tgt = remap.get(int(orig_idx), None)
        if tgt is not None and 0 <= tgt < 3:
            aligned[tgt] += float(w)
    total = sum(aligned) or 1.0
    return [p / total for p in aligned]


def predict_penguin(
    bundle: dict[str, Any],
    payload: dict[str, Any],
    model_key: str = "gmm",
    feature_mode: str = "morphology",
) -> dict[str, Any]:
    """Validate incoming features, run chosen model & feature mode, and project onto 2D PCA."""
    rec = _normalize_record(payload)
    feature_names: list[str] = bundle["feature_names"]
    bounds: dict[str, dict[str, float]] = bundle["feature_bounds"]

    values: dict[str, float] = {}
    warnings: list[str] = []
    for name in feature_names:
        if name not in rec or rec[name] in (None, ""):
            raise ValueError(f"Missing required numeric field: '{name}'")
        try:
            val = float(rec[name])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Field '{name}' must be numeric") from exc
        if not np.isfinite(val) or val <= 0:
            raise ValueError(f"Field '{name}' must be a positive finite number")
        values[name] = val
        b = bounds[name]
        if val < b["min"] or val > b["max"]:
            warnings.append(f"{name}={val:.1f} outside [{b['min']:.1f}, {b['max']:.1f}]")

    island = str(rec.get("island", "Biscoe") or "Biscoe").strip()
    sex = str(rec.get("sex", "Unknown") or "Unknown").strip().upper()
    if sex not in ("MALE", "FEMALE"):
        sex = "Unknown"

    num_df = pd.DataFrame([values])[feature_names]
    X_scaled = bundle["scaler"].transform(num_df)
    pca_coords = bundle["pca"].transform(X_scaled)[0]

    if feature_mode == "morphology_cat":
        cat_pipe = bundle["cat_pipeline"]
        cat_df = num_df.copy()
        cat_df["island"] = island
        cat_df["sex"] = sex
        X_cat = cat_pipe["preprocessor"].transform(cat_df)
        est = cat_pipe["estimator"]
        remap = cat_pipe["remap"]
        orig_c = int(est.predict(X_cat)[0])
        pred_cluster = int(remap.get(orig_c, orig_c))
        dists = np.linalg.norm(est.cluster_centers_ - X_cat[0], axis=1)
        aligned_probs = _distance_scores(dists, remap)
        score_type = "Centroid Distance Score"
        used_model = "cat_kmeans"
    else:
        models_dict = bundle["models"]
        if model_key not in models_dict:
            raise ValueError(f"Unknown model '{model_key}'. Choose from {list(models_dict.keys())}")
        entry = models_dict[model_key]
        est = entry["estimator"]
        remap = entry["remap"]
        used_model = model_key

        if entry["soft_proba"]:
            raw_probs = est.predict_proba(X_scaled)[0]
            aligned_probs = [0.0, 0.0, 0.0]
            for orig_idx, p in enumerate(raw_probs):
                tgt = remap.get(int(orig_idx), None)
                if tgt is not None and 0 <= tgt < 3:
                    aligned_probs[tgt] += float(p)
            total = sum(aligned_probs) or 1.0
            aligned_probs = [p / total for p in aligned_probs]
            pred_cluster = int(np.argmax(aligned_probs))
            score_type = "Posterior Probability"
        else:
            orig_c = int(est.predict(X_scaled)[0])
            pred_cluster = int(remap.get(orig_c, orig_c))
            centers = entry.get("centers")
            if centers is None:
                centers = est.cluster_centers_
            dists = np.linalg.norm(centers - X_scaled[0], axis=1)
            aligned_probs = _distance_scores(dists, remap)
            score_type = "Centroid Distance Score"

    prof = bundle["cluster_profiles"][pred_cluster]
    return {
        "model_used": used_model,
        "feature_mode": feature_mode,
        "score_type": score_type,
        "predicted_cluster": pred_cluster,
        "persona": prof["persona"],
        "posthoc_species": prof["posthoc_species"],
        "confidence": float(aligned_probs[pred_cluster]),
        "probabilities": [float(p) for p in aligned_probs],
        "pca_coords": [round(float(pca_coords[0]), 4), round(float(pca_coords[1]), 4)],
        "island": island,
        "sex": sex,
        "warnings": warnings,
    }


def predict_batch(
    bundle: dict[str, Any],
    rows: list[dict[str, Any]] | None = None,
    csv_text: str | None = None,
    model_key: str = "gmm",
    feature_mode: str = "morphology",
) -> dict[str, Any]:
    """Run batch predictions on uploaded CSV text or structured JSON rows."""
    parsed_rows: list[dict[str, Any]] = []
    if csv_text is not None:
        reader = csv.DictReader(io.StringIO(csv_text.strip()))
        parsed_rows = list(reader)
    elif rows is not None:
        parsed_rows = list(rows)

    if not parsed_rows:
        raise ValueError("No rows found in uploaded batch CSV.")

    results: list[dict[str, Any]] = []
    skipped = 0
    counts = {"0": 0, "1": 0, "2": 0}
    for idx, row in enumerate(parsed_rows):
        try:
            pred = predict_penguin(bundle, row, model_key=model_key, feature_mode=feature_mode)
            norm = _normalize_record(row)
            counts[str(pred["predicted_cluster"])] += 1
            results.append({
                "row_index": idx + 1,
                "bill_length_mm": float(norm["bill_length_mm"]),
                "bill_depth_mm": float(norm["bill_depth_mm"]),
                "flipper_length_mm": float(norm["flipper_length_mm"]),
                "body_mass_g": float(norm["body_mass_g"]),
                "island": pred["island"],
                "sex": pred["sex"],
                "predicted_cluster": pred["predicted_cluster"],
                "persona": pred["persona"],
                "posthoc_species": pred["posthoc_species"],
                "confidence": round(pred["confidence"], 4),
                "pca_coords": pred["pca_coords"],
            })
        except ValueError:
            skipped += 1

    if not results:
        raise ValueError(
            "Could not parse any valid penguin rows. Ensure columns include bill_length_mm "
            "(or 'Culmen Length (mm)'), bill_depth_mm, flipper_length_mm, and body_mass_g."
        )

    return {
        "model_used": "cat_kmeans" if feature_mode == "morphology_cat" else model_key,
        "feature_mode": feature_mode,
        "total_rows": len(parsed_rows),
        "predicted_rows": len(results),
        "skipped_rows": skipped,
        "cluster_counts": counts,
        "predictions": results,
    }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Antarctic Penguin Clustering Explorer</title>
  <style>
    :root {
      --bg: #0b1220;
      --panel: #121c2f;
      --panel-2: #18253e;
      --border: #263656;
      --text: #e6edf8;
      --muted: #98a8c7;
      --accent: #38bdf8;
      --c0: #38bdf8;
      --c1: #f59e0b;
      --c2: #34d399;
      --warn: #fbbf24;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      background: radial-gradient(circle at top right, #162442 0%, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
    }
    header {
      padding: 18px 26px;
      border-bottom: 1px solid var(--border);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      background: rgba(11, 18, 32, 0.9);
      backdrop-filter: blur(8px);
    }
    header h1 { margin: 0; font-size: 1.32rem; }
    header p { margin: 3px 0 0; color: var(--muted); font-size: 0.88rem; }
    .badge {
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 6px 14px;
      font-size: 0.82rem;
      color: var(--accent);
      font-weight: 600;
    }
    main {
      max-width: 1280px;
      margin: 0 auto;
      padding: 20px 22px 36px;
      display: grid;
      grid-template-columns: 390px 1fr;
      gap: 20px;
    }
    @media (max-width: 980px) { main { grid-template-columns: 1fr; } }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px 20px;
      box-shadow: 0 10px 28px rgba(0,0,0,0.24);
    }
    .card h2 { margin: 0 0 12px; font-size: 1.02rem; color: #f8fafc; }
    .sub-label { font-size: 0.8rem; color: var(--muted); margin-bottom: 4px; display: block; font-weight: 600; }
    select, input[type="number"], input[type="file"] {
      width: 100%;
      background: var(--panel-2);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 8px;
      padding: 7px 10px;
      font-size: 0.88rem;
    }
    .select-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 14px; }
    .mode-box { margin-bottom: 14px; }
    .presets { display: grid; grid-template-columns: repeat(3, 1fr); gap: 7px; margin-bottom: 16px; }
    button.btn-sec {
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 8px;
      font-size: 0.78rem;
      cursor: pointer;
    }
    button.btn-sec:hover { border-color: var(--accent); }
    .field { margin-bottom: 13px; }
    .field-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; font-size: 0.88rem; }
    .field-top input[type="number"] { width: 92px; text-align: right; padding: 4px 7px; }
    input[type="range"] { width: 100%; accent-color: var(--accent); cursor: pointer; }
    .range-hint { display: flex; justify-content: space-between; color: var(--muted); font-size: 0.72rem; }
    .predict-btn {
      width: 100%;
      padding: 11px;
      border-radius: 10px;
      border: none;
      background: linear-gradient(135deg, #0ea5e9, #2563eb);
      color: white;
      font-weight: 700;
      font-size: 0.94rem;
      cursor: pointer;
      margin-top: 4px;
    }
    .predict-btn:hover { filter: brightness(1.08); }
    .right-col { display: flex; flex-direction: column; gap: 20px; }
    .result-hero {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 14px;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border);
    }
    .cluster-pill {
      display: inline-block;
      padding: 4px 12px;
      border-radius: 999px;
      font-size: 0.79rem;
      font-weight: 700;
      margin-bottom: 6px;
      color: #09111e;
    }
    .result-title { font-size: 1.32rem; font-weight: 700; margin: 0; }
    .result-desc { color: var(--muted); margin: 5px 0 0; font-size: 0.88rem; }
    .confidence-box { text-align: right; min-width: 150px; }
    .confidence-num { font-size: 1.65rem; font-weight: 800; color: var(--accent); }
    .prob-bars { margin-top: 14px; display: grid; gap: 8px; }
    .prob-row { display: grid; grid-template-columns: 185px 1fr 56px; align-items: center; gap: 10px; font-size: 0.84rem; }
    .bar-track { height: 9px; background: var(--panel-2); border-radius: 999px; overflow: hidden; }
    .bar-fill { height: 100%; border-radius: 999px; transition: width 0.25s ease; }
    .warn-box {
      margin-top: 10px;
      padding: 8px 10px;
      border-radius: 8px;
      background: rgba(251,191,36,0.12);
      border: 1px solid rgba(251,191,36,0.45);
      color: var(--warn);
      font-size: 0.8rem;
      display: none;
    }
    .grid-2 { display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 20px; }
    @media (max-width: 1120px) { .grid-2 { grid-template-columns: 1fr; } }
    canvas {
      width: 100%;
      height: 300px;
      background: #0d1628;
      border: 1px solid var(--border);
      border-radius: 10px;
      display: block;
    }
    .legend { display: flex; flex-wrap: wrap; gap: 11px; margin-top: 8px; font-size: 0.78rem; color: var(--muted); }
    .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.83rem; }
    th, td { padding: 7px 6px; border-bottom: 1px solid var(--border); text-align: left; }
    th { color: var(--muted); font-weight: 600; }
    .num { text-align: right; font-variant-numeric: tabular-nums; }
    .batch-actions { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 12px; }
    .batch-actions input[type="file"] { max-width: 320px; }
    .table-scroll { max-height: 240px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; }
    .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
    .chip { background: var(--panel-2); border: 1px solid var(--border); padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; }
    .full-span { grid-column: 1 / -1; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Antarctic Penguin Clustering Explorer</h1>
      <p>Trained on raw Palmer Station LTER data (penguins_raw.csv) with strict zero label leakage</p>
    </div>
    <div class="badge" id="modelBadge">Loading models...</div>
  </header>

  <main>
    <section class="card">
      <h2>Model &amp; Penguin Inputs</h2>

      <div class="mode-box">
        <label class="sub-label" for="modeSelect">Feature Mode</label>
        <select id="modeSelect">
          <option value="morphology">Pure Morphology (4 physical features)</option>
          <option value="morphology_cat">Morphology + Island &amp; Sex (Set B3)</option>
        </select>
      </div>

      <div class="mode-box" id="modelSelectWrap">
        <label class="sub-label" for="modelSelect">Clustering Model</label>
        <select id="modelSelect"></select>
      </div>

      <div class="select-row">
        <div>
          <label class="sub-label" for="islandSelect">Island</label>
          <select id="islandSelect"></select>
        </div>
        <div>
          <label class="sub-label" for="sexSelect">Sex</label>
          <select id="sexSelect"></select>
        </div>
      </div>

      <div class="presets" id="presetContainer"></div>
      <div id="controls"></div>
      <button class="predict-btn" id="predictBtn">Assign Cluster</button>
      <div class="warn-box" id="warnBox"></div>
    </section>

    <section class="right-col">
      <div class="card">
        <div class="result-hero">
          <div>
            <span class="cluster-pill" id="clusterPill">Cluster -</span>
            <h2 class="result-title" id="personaTitle">Waiting for input...</h2>
            <p class="result-desc" id="personaDesc"></p>
            <p class="result-desc" id="posthocNote"></p>
          </div>
          <div class="confidence-box">
            <div style="font-size:0.76rem;color:var(--muted);" id="scoreLabel">Posterior Confidence</div>
            <div class="confidence-num" id="confValue">--%</div>
          </div>
        </div>
        <div class="prob-bars" id="probBars"></div>
      </div>

      <div class="grid-2">
        <div class="card">
          <h2>2D PCA Cluster Map (Input = ★, Batch CSV = ◆)</h2>
          <canvas id="pcaCanvas" width="540" height="310"></canvas>
          <div class="legend" id="pcaLegend"></div>
        </div>

        <div class="card">
          <h2>Input vs. Assigned Cluster Profile</h2>
          <table>
            <thead>
              <tr>
                <th>Feature</th>
                <th class="num">Input</th>
                <th class="num">Cluster Mean ± SD</th>
              </tr>
            </thead>
            <tbody id="compareBody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="card full-span">
      <h2>Batch CSV Upload &amp; Download Predictions</h2>
      <p class="result-desc" style="margin-bottom:12px;">
        Upload any CSV containing either clean column names (<code>bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g</code>)
        or raw Palmer column names (<code>Culmen Length (mm), Culmen Depth (mm), Flipper Length (mm), Body Mass (g)</code>), plus optional <code>island</code> and <code>sex</code>.
      </p>
      <div class="batch-actions">
        <input type="file" id="csvFileInput" accept=".csv,text/csv" />
        <button class="btn-sec" id="loadSampleBtn">Load 10-Row Sample CSV</button>
        <button class="btn-sec" id="downloadCsvBtn" disabled>Download Clustered CSV</button>
        <button class="btn-sec" id="clearBatchBtn">Clear Batch Overlay</button>
      </div>
      <div class="chips" id="batchSummary"></div>
      <div class="table-scroll" id="batchTableWrap" style="display:none;">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th class="num">Bill Len</th>
              <th class="num">Bill Depth</th>
              <th class="num">Flipper</th>
              <th class="num">Mass (g)</th>
              <th>Island / Sex</th>
              <th>Cluster &amp; Persona</th>
              <th class="num">Score</th>
            </tr>
          </thead>
          <tbody id="batchBody"></tbody>
        </table>
      </div>
    </section>
  </main>

  <script>
    const COLORS = ["#38bdf8", "#f59e0b", "#34d399"];
    const LABELS = {
      bill_length_mm: "Bill Length (mm)",
      bill_depth_mm: "Bill Depth (mm)",
      flipper_length_mm: "Flipper Length (mm)",
      body_mass_g: "Body Mass (g)"
    };
    const STEPS = {
      bill_length_mm: 0.1,
      bill_depth_mm: 0.1,
      flipper_length_mm: 1,
      body_mass_g: 25
    };

    let meta = null;
    let currentInputs = {};
    let lastUserPca = [0, 0];
    let lastBatchPredictions = [];

    function activeModelKey() {
      const mode = document.getElementById("modeSelect").value;
      return mode === "morphology_cat" ? "cat_kmeans" : document.getElementById("modelSelect").value;
    }

    function updateBadge() {
      const key = activeModelKey();
      const mm = meta.model_metadata[key];
      document.getElementById("modelBadge").textContent =
        `${mm.label} | Sil ${mm.silhouette} | ARI ${mm.posthoc_ari} | Acc ${(mm.posthoc_accuracy * 100).toFixed(1)}%`;
    }

    async function init() {
      const res = await fetch("/api/meta");
      meta = await res.json();

      // Model dropdown (morphology models)
      const modelSelect = document.getElementById("modelSelect");
      Object.entries(meta.model_metadata).forEach(([k, info]) => {
        if (info.mode === "morphology") {
          const opt = document.createElement("option");
          opt.value = k;
          opt.textContent = info.label;
          modelSelect.appendChild(opt);
        }
      });

      // Island & Sex dropdowns
      const islSel = document.getElementById("islandSelect");
      meta.categorical_options.island.forEach((v) => {
        const opt = document.createElement("option");
        opt.value = v;
        opt.textContent = v;
        islSel.appendChild(opt);
      });
      const sexSel = document.getElementById("sexSelect");
      meta.categorical_options.sex.forEach((v) => {
        const opt = document.createElement("option");
        opt.value = v;
        opt.textContent = v;
        sexSel.appendChild(opt);
      });

      // Presets
      const presetBox = document.getElementById("presetContainer");
      Object.values(meta.cluster_profiles).forEach((prof) => {
        const btn = document.createElement("button");
        btn.className = "btn-sec";
        btn.textContent = `C${prof.cluster_id} (${prof.posthoc_species})`;
        btn.onclick = () => applyValues(prof.representative_sample);
        presetBox.appendChild(btn);
      });

      // Controls
      const controls = document.getElementById("controls");
      meta.feature_names.forEach((fname) => {
        const b = meta.feature_bounds[fname];
        const step = STEPS[fname] || 0.1;
        const padMin = Math.floor(b.min * 0.9);
        const padMax = Math.ceil(b.max * 1.1);
        const initVal = Number(b.median.toFixed(1));
        currentInputs[fname] = initVal;

        const div = document.createElement("div");
        div.className = "field";
        div.innerHTML = `
          <div class="field-top">
            <label for="num_${fname}">${LABELS[fname] || fname}</label>
            <input type="number" id="num_${fname}" min="${padMin}" max="${padMax}" step="${step}" value="${initVal}">
          </div>
          <input type="range" id="rng_${fname}" min="${padMin}" max="${padMax}" step="${step}" value="${initVal}">
          <div class="range-hint">
            <span>Min: ${b.min.toFixed(1)}</span>
            <span>Mean: ${b.mean.toFixed(1)}</span>
            <span>Max: ${b.max.toFixed(1)}</span>
          </div>
        `;
        controls.appendChild(div);

        const numEl = div.querySelector(`#num_${fname}`);
        const rngEl = div.querySelector(`#rng_${fname}`);
        numEl.addEventListener("input", () => {
          const val = parseFloat(numEl.value);
          if (!Number.isNaN(val)) { rngEl.value = val; currentInputs[fname] = val; predict(); }
        });
        rngEl.addEventListener("input", () => {
          const val = parseFloat(rngEl.value);
          numEl.value = val; currentInputs[fname] = val; predict();
        });
      });

      // Event hooks
      document.getElementById("modeSelect").addEventListener("change", () => {
        const isCat = document.getElementById("modeSelect").value === "morphology_cat";
        document.getElementById("modelSelectWrap").style.opacity = isCat ? "0.45" : "1";
        document.getElementById("modelSelect").disabled = isCat;
        updateBadge();
        predict();
      });
      modelSelect.addEventListener("change", () => { updateBadge(); predict(); });
      islSel.addEventListener("change", predict);
      sexSel.addEventListener("change", predict);
      document.getElementById("predictBtn").addEventListener("click", predict);

      document.getElementById("csvFileInput").addEventListener("change", handleCsvUpload);
      document.getElementById("loadSampleBtn").addEventListener("click", loadSampleBatch);
      document.getElementById("downloadCsvBtn").addEventListener("click", downloadBatchCsv);
      document.getElementById("clearBatchBtn").addEventListener("click", () => {
        lastBatchPredictions = [];
        document.getElementById("batchSummary").innerHTML = "";
        document.getElementById("batchTableWrap").style.display = "none";
        document.getElementById("downloadCsvBtn").disabled = true;
        drawPCA(lastUserPca);
      });

      // Legend
      const legend = document.getElementById("pcaLegend");
      Object.values(meta.cluster_profiles).forEach((prof) => {
        const span = document.createElement("span");
        span.innerHTML = `<span class="dot" style="background:${COLORS[prof.cluster_id % 3]}"></span>C${prof.cluster_id}: ${prof.persona}`;
        legend.appendChild(span);
      });

      updateBadge();
      applyValues(Object.values(meta.cluster_profiles)[0].representative_sample);
    }

    function applyValues(sample) {
      meta.feature_names.forEach((fname) => {
        const val = sample[fname];
        currentInputs[fname] = val;
        document.getElementById(`num_${fname}`).value = val;
        document.getElementById(`rng_${fname}`).value = val;
      });
      if (sample.island) document.getElementById("islandSelect").value = sample.island;
      if (sample.sex) document.getElementById("sexSelect").value = sample.sex;
      predict();
    }

    async function predict() {
      const payload = {
        ...currentInputs,
        island: document.getElementById("islandSelect").value,
        sex: document.getElementById("sexSelect").value,
        model_key: document.getElementById("modelSelect").value,
        feature_mode: document.getElementById("modeSelect").value,
      };
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) { alert(data.error || "Prediction failed"); return; }

      const cid = data.predicted_cluster;
      const prof = meta.cluster_profiles[String(cid)];
      const pill = document.getElementById("clusterPill");
      pill.textContent = `Cluster ${cid} (n = ${prof.count})`;
      pill.style.background = COLORS[cid % 3];

      document.getElementById("personaTitle").textContent = prof.persona;
      document.getElementById("personaDesc").textContent = prof.description;
      document.getElementById("posthocNote").textContent =
        `Model: ${meta.model_metadata[data.model_used].label} | Post-hoc reference: predominantly ${prof.posthoc_species}.`;
      document.getElementById("scoreLabel").textContent = data.score_type;
      document.getElementById("confValue").textContent = `${(data.confidence * 100).toFixed(1)}%`;

      const bars = document.getElementById("probBars");
      bars.innerHTML = "";
      data.probabilities.forEach((p, idx) => {
        const pProf = meta.cluster_profiles[String(idx)];
        const row = document.createElement("div");
        row.className = "prob-row";
        row.innerHTML = `
          <span>C${idx}: ${pProf.posthoc_species}-like</span>
          <div class="bar-track"><div class="bar-fill" style="width:${(p * 100).toFixed(1)}%;background:${COLORS[idx % 3]}"></div></div>
          <span class="num">${(p * 100).toFixed(1)}%</span>
        `;
        bars.appendChild(row);
      });

      const warnBox = document.getElementById("warnBox");
      if (data.warnings && data.warnings.length > 0) {
        warnBox.style.display = "block";
        warnBox.textContent = "Out-of-range note: " + data.warnings.join(" | ");
      } else {
        warnBox.style.display = "none";
      }

      const tbody = document.getElementById("compareBody");
      tbody.innerHTML = "";
      meta.feature_names.forEach((fname) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td>${LABELS[fname] || fname}</td>
          <td class="num"><strong>${Number(currentInputs[fname]).toFixed(1)}</strong></td>
          <td class="num">${prof.means[fname].toFixed(1)} ± ${prof.stds[fname].toFixed(1)}</td>
        `;
        tbody.appendChild(tr);
      });

      lastUserPca = data.pca_coords;
      drawPCA(lastUserPca);
    }

    async function handleCsvUpload(ev) {
      const file = ev.target.files[0];
      if (!file) return;
      const text = await file.text();
      await runBatch({ csv_text: text });
    }

    async function loadSampleBatch() {
      await runBatch({ rows: meta.sample_batch_rows });
    }

    async function runBatch(extraPayload) {
      const payload = {
        ...extraPayload,
        model_key: document.getElementById("modelSelect").value,
        feature_mode: document.getElementById("modeSelect").value,
      };
      const res = await fetch("/api/predict_batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) { alert(data.error || "Batch prediction failed"); return; }

      lastBatchPredictions = data.predictions;
      const summary = document.getElementById("batchSummary");
      summary.innerHTML = `
        <span class="chip">Model: <strong>${data.model_used}</strong></span>
        <span class="chip">Predicted: <strong>${data.predicted_rows} / ${data.total_rows}</strong></span>
        <span class="chip">Skipped: <strong>${data.skipped_rows}</strong></span>
        <span class="chip" style="border-color:${COLORS[0]}">C0: <strong>${data.cluster_counts["0"]}</strong></span>
        <span class="chip" style="border-color:${COLORS[1]}">C1: <strong>${data.cluster_counts["1"]}</strong></span>
        <span class="chip" style="border-color:${COLORS[2]}">C2: <strong>${data.cluster_counts["2"]}</strong></span>
      `;

      const body = document.getElementById("batchBody");
      body.innerHTML = "";
      data.predictions.forEach((r) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td>${r.row_index}</td>
          <td class="num">${r.bill_length_mm.toFixed(1)}</td>
          <td class="num">${r.bill_depth_mm.toFixed(1)}</td>
          <td class="num">${r.flipper_length_mm.toFixed(0)}</td>
          <td class="num">${r.body_mass_g.toFixed(0)}</td>
          <td>${r.island} / ${r.sex}</td>
          <td><span style="color:${COLORS[r.predicted_cluster % 3]};font-weight:700;">C${r.predicted_cluster}</span> ${r.posthoc_species}-like</td>
          <td class="num">${(r.confidence * 100).toFixed(1)}%</td>
        `;
        body.appendChild(tr);
      });

      document.getElementById("batchTableWrap").style.display = "block";
      document.getElementById("downloadCsvBtn").disabled = false;
      drawPCA(lastUserPca);
    }

    function downloadBatchCsv() {
      if (!lastBatchPredictions.length) return;
      const headers = [
        "row_index", "bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g",
        "island", "sex", "predicted_cluster", "persona", "posthoc_species", "confidence", "pc1", "pc2"
      ];
      const lines = [headers.join(",")];
      lastBatchPredictions.forEach((r) => {
        lines.push([
          r.row_index, r.bill_length_mm, r.bill_depth_mm, r.flipper_length_mm, r.body_mass_g,
          r.island, r.sex, r.predicted_cluster, `"${r.persona}"`, r.posthoc_species,
          r.confidence, r.pca_coords[0], r.pca_coords[1]
        ].join(","));
      });
      const blob = new Blob([lines.join("\\n")], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "clustered_penguins.csv";
      a.click();
      URL.revokeObjectURL(url);
    }

    function drawPCA(userPca) {
      const canvas = document.getElementById("pcaCanvas");
      const ctx = canvas.getContext("2d");
      const W = canvas.width, H = canvas.height;
      ctx.clearRect(0, 0, W, H);

      const pts = meta.pca_points;
      const allX = pts.map((p) => p.pc1).concat([userPca[0]], lastBatchPredictions.map((b) => b.pca_coords[0]));
      const allY = pts.map((p) => p.pc2).concat([userPca[1]], lastBatchPredictions.map((b) => b.pca_coords[1]));
      const minX = Math.min(...allX) - 0.4, maxX = Math.max(...allX) + 0.4;
      const minY = Math.min(...allY) - 0.4, maxY = Math.max(...allY) + 0.4;
      const pad = 32;

      const toX = (x) => pad + ((x - minX) / (maxX - minX || 1)) * (W - 2 * pad);
      const toY = (y) => H - pad - ((y - minY) / (maxY - minY || 1)) * (H - 2 * pad);

      ctx.strokeStyle = "#263656";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad, toY(0)); ctx.lineTo(W - pad, toY(0));
      ctx.moveTo(toX(0), pad); ctx.lineTo(toX(0), H - pad);
      ctx.stroke();

      pts.forEach((p) => {
        ctx.fillStyle = COLORS[p.cluster % 3];
        ctx.globalAlpha = 0.48;
        ctx.beginPath();
        ctx.arc(toX(p.pc1), toY(p.pc2), 3.4, 0, Math.PI * 2);
        ctx.fill();
      });
      ctx.globalAlpha = 1.0;

      // Batch diamonds
      lastBatchPredictions.forEach((b) => {
        const bx = toX(b.pca_coords[0]), by = toY(b.pca_coords[1]);
        ctx.fillStyle = COLORS[b.predicted_cluster % 3];
        ctx.strokeStyle = "#0b1220";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(bx, by - 7); ctx.lineTo(bx + 7, by); ctx.lineTo(bx, by + 7); ctx.lineTo(bx - 7, by);
        ctx.closePath();
        ctx.fill(); ctx.stroke();
      });

      // User star
      const ux = toX(userPca[0]), uy = toY(userPca[1]);
      ctx.fillStyle = "#ffffff";
      ctx.strokeStyle = "#09111e";
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i < 10; i++) {
        const r = i % 2 === 0 ? 11 : 4.8;
        const a = (Math.PI / 5) * i - Math.PI / 2;
        const px = ux + Math.cos(a) * r, py = uy + Math.sin(a) * r;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.fill(); ctx.stroke();

      ctx.fillStyle = "#98a8c7";
      ctx.font = "11px Segoe UI, sans-serif";
      const ev = meta.pca_explained_variance_pct;
      ctx.fillText(`PC1 (${ev[0]}% var)`, W / 2 - 36, H - 10);
      ctx.fillText(`PC2 (${ev[1]}%)`, 8, 18);
    }

    init();
  </script>
</body>
</html>
"""


def make_handler(bundle: dict[str, Any]):
    class PenguinHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if self.path == "/api/meta":
                meta = {
                    "feature_names": bundle["feature_names"],
                    "feature_bounds": bundle["feature_bounds"],
                    "categorical_options": bundle["categorical_options"],
                    "cluster_profiles": {str(k): v for k, v in bundle["cluster_profiles"].items()},
                    "model_metadata": bundle["model_metadata"],
                    "model_summary": bundle["model_summary"],
                    "pca_explained_variance_pct": bundle["pca_explained_variance_pct"],
                    "pca_points": bundle["pca_points"],
                    "sample_batch_rows": bundle["sample_batch_rows"],
                }
                self._send_json(HTTPStatus.OK, meta)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                model_key = str(payload.get("model_key", "gmm"))
                feature_mode = str(payload.get("feature_mode", "morphology"))

                if self.path == "/api/predict":
                    result = predict_penguin(bundle, payload, model_key=model_key, feature_mode=feature_mode)
                    self._send_json(HTTPStatus.OK, result)
                    return

                if self.path == "/api/predict_batch":
                    result = predict_batch(
                        bundle,
                        rows=payload.get("rows"),
                        csv_text=payload.get("csv_text"),
                        model_key=model_key,
                        feature_mode=feature_mode,
                    )
                    self._send_json(HTTPStatus.OK, result)
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except (json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:
            return

    return PenguinHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Antarctic Penguin Clustering GUI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    bundle = load_bundle()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(bundle))
    url = f"http://{args.host}:{args.port}/"
    print(f"Penguin Clustering GUI running at {url} (Ctrl+C to stop)")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
