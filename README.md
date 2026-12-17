# AgriPulse-XAI 360: Leakage-Free Multi-Source Crop Yield Intelligence & Prescriptive Decision System

**Live Web Dashboard (Netlify):** **https://agripulse-xai-360.netlify.app**  
**Authors:** Agrim Sharma · Aditya Narayan Tiwari  
**Affiliation:** Department of Computer Science and Engineering (AI/ML), Galgotias University, Greater Noida, India  
**IEEE Research Paper:** [Compiled 7-Page IEEE PDF](paper/IEEE_Paper_AgriPulse_XAI_360.pdf) · [Overleaf LaTeX Source](paper/IEEE_Paper_AgriPulse_XAI_360.tex)

---

## Overview

**AgriPulse-XAI 360** is an end-to-end, leakage-controlled agricultural yield forecasting, conformal uncertainty quantification, and prescriptive crop-switching platform built on an audited **86,865-row** multi-source Indian panel (`1998–2015`, `33` States/UTs, `640` Districts, `10` major Cereals, Pulses, Oilseeds, and Cash Crops), fusing official **Ministry of Agriculture & Farmers Welfare (APY)** statistics with **271 NASA POWER MERRA-2/CERES** agro-climatology and surface soil wetness (`GWETTOP`) grid cells.

### Empirical Highlights (Strict Unseen Future Test `2013–2015`, $N = 10,141$)
- **AgroFormer-Stack Ensemble (`0.6837` LightGBM + `0.3163` XGBoost 3.x):** `R² = 0.9625`, `RMSE = 3.3372 t/ha`, `MAE = 0.8029 t/ha`.
- **Upgrades Over Prior Proposal & Literature:**
  - **-36.93% RMSE** & **-26.12% MAE** vs. our re-implementation of Yenkikar et al. (*MethodsX*, 2025).
  - **-18.32% RMSE** vs. legacy Random Forest and **-31.02% RMSE** vs. legacy scikit-learn Gradient Boosting.
  - **+7.49% overall skill** (**+13.13% RMSE reduction** across 9 staple food/pulse/oilseed crops) over prior-year persistence ($Y_{t-1}$).
- **Zero-Lag Spatial Generalization (5-Fold State-Held-Out):** Weather-Only XGBoost 3.x reaches `R² = 0.8193` (`RMSE = 7.136 t/ha`) vs. Legacy Random Forest (`R² = 0.7668`).
- **Mondrian Split Conformal Uncertainty:** Guarantees **91.00%** empirical 90%-interval coverage across heterogeneous crop scales.
- **Prescriptive Productivity Lift:** Simulated standardized crop-switching across `2,207` held-out multi-crop district-seasons achieves a **+24.44% yield lift** over observed district allocations (`1.541 → 1.918 t/ha`).

---

## Architecture & Repository Layout

```text
├── frontend/                  # Cultiva-inspired editorial UI, Plotly maps/charts & generated crop imagery
├── server.py                  # FastAPI REST backend & static host (PyTorch, LightGBM, XGBoost, CatBoost, SHAP)
├── netlify.toml               # Netlify CDN + Node.js Serverless Functions routing (/api/* -> api.mjs)
├── netlify_dist/              # Published Netlify static frontend & crop photography assets
├── netlify/
│   ├── functions/api.mjs      # Self-contained Netlify Function v2 handler matching FastAPI endpoints
│   ├── lib/inference_engine.mjs # Pure-JS execution of GBDTs, CatBoost BigInt CTRs, DL nets & exact TreeSHAP
│   └── data/                  # Exported model trees/weights, conformal quantiles, geo panel & contexts
├── src/
│   ├── data_pipeline.py       # Leakage-free APY + NASA POWER curation & phenological season aggregation
│   ├── inference.py           # Unified Python multi-model inference & Mondrian conformal advisory engine
│   └── models/                # Training, Optuna tuning, PyTorch FT-Transformer & TabGatedNet, TreeSHAP
├── paper/                     # IEEE Conference 2-column PDF, LaTeX (.tex), HTML & 300-DPI figures
├── scripts/
│   ├── build_netlify_bundle.py    # Exports Python ML/DL artifacts into netlify_dist/ & netlify/data/
│   └── verify_netlify_parity.py   # Verifies <1e-4 (observed 0.00000) JS vs. Python parity across models & SHAP
└── tests/                     # Automated dataset & inference test suite (pytest)
```

---

## Quickstart

### 1. Run Locally (FastAPI Web App)
```bash
pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8501
```
Open `http://127.0.0.1:8501/` in your browser.

### 2. Re-Run Pipeline, Benchmarks, Tests & Netlify Export
```bash
python src/data_pipeline.py
python src/models/train_benchmark.py
python paper/generate_figures.py
pytest tests/test_pipeline.py -v
python scripts/build_netlify_bundle.py
python scripts/verify_netlify_parity.py
```

### 3. Deploy to Netlify
```bash
netlify deploy --prod --no-build
```
Live production dashboard: **https://agripulse-xai-360.netlify.app**
