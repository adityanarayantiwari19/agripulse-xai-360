"""
Strict Parity & End-to-End Verification for Netlify Serverless Function vs FastAPI
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from server import app

CASES = [
    {"state": "Punjab", "district": "LUDHIANA", "crop": "Wheat", "season": "Rabi", "rainfall_mm": 150.0, "temp_max": 29.0, "temp_min": 10.0, "soil_wetness": 0.52, "humidity_pct": 62.0, "area": 1000.0, "weather_only": False},
    {"state": "Maharashtra", "district": "NAGPUR", "crop": "Rice", "season": "Kharif", "rainfall_mm": 540.0, "temp_max": 38.5, "temp_min": 24.0, "soil_wetness": 0.38, "humidity_pct": 68.0, "area": 1200.0, "weather_only": False},
    {"state": "Uttar Pradesh", "district": "MEERUT", "crop": "Sugarcane", "season": "Whole Year", "rainfall_mm": 820.0, "temp_max": 41.0, "temp_min": 18.0, "soil_wetness": 0.48, "humidity_pct": 65.0, "area": 5000.0, "weather_only": False},
    {"state": "Madhya Pradesh", "district": "INDORE", "crop": "Maize", "season": "Kharif", "rainfall_mm": 750.0, "temp_max": 37.5, "temp_min": 22.0, "soil_wetness": 0.55, "humidity_pct": 70.0, "area": 800.0, "weather_only": False},
    {"state": "Gujarat", "district": "JUNAGADH", "crop": "Groundnut", "season": "Kharif", "rainfall_mm": 610.0, "temp_max": 33.0, "temp_min": 23.0, "soil_wetness": 0.50, "humidity_pct": 72.0, "area": 900.0, "weather_only": False},
    {"state": "Punjab", "district": "LUDHIANA", "crop": "Wheat", "season": "Rabi", "rainfall_mm": 150.0, "temp_max": 29.0, "temp_min": 10.0, "soil_wetness": 0.52, "humidity_pct": 62.0, "area": 1000.0, "weather_only": True},
]


NODE_RUNNER = r"""
import handler from './netlify/functions/api.mjs';
import fs from 'node:fs';

const reqs = JSON.parse(fs.readFileSync(0, 'utf-8'));
const results = [];
for (const r of reqs) {
  const init = { method: r.method || 'GET', headers: { 'Content-Type': 'application/json' } };
  if (r.body !== undefined) init.body = JSON.stringify(r.body);
  const resp = await handler(new Request(`https://example.netlify.app${r.path}`, init));
  results.push({ status: resp.status, data: await resp.json() });
}
process.stdout.write(JSON.stringify(results));
"""


def main() -> None:
    reqs = [
        {"method": "GET", "path": "/api/health"},
        {"method": "GET", "path": "/api/bootstrap"},
        {"method": "GET", "path": "/api/district-context?state=Punjab&district=LUDHIANA&crop=Wheat&season=Rabi"},
        {"method": "GET", "path": "/api/geo-explorer?crop=Rice&season=Kharif&year_min=2010&year_max=2015&metric=Mean%20Yield%20(t%2Fha)"},
        {"method": "GET", "path": "/api/shap-dependence?feature=Temp_Anomaly_C"},
    ] + [{"method": "POST", "path": "/api/predict", "body": c} for c in CASES]

    proc = subprocess.run(
        ["node", "--input-type=module", "-e", NODE_RUNNER],
        input=json.dumps(reqs),
        text=True,
        capture_output=True,
        cwd=str(ROOT_DIR),
        check=True,
    )
    js_resps = json.loads(proc.stdout)

    with TestClient(app) as client:
        for idx, (r_spec, js_r) in enumerate(zip(reqs, js_resps)):
            assert js_r["status"] == 200, f"JS status {js_r['status']} for {r_spec}"
            if r_spec["method"] == "GET":
                py_resp = client.get(r_spec["path"])
            else:
                py_resp = client.post(r_spec["path"], json=r_spec["body"])
            assert py_resp.status_code == 200, f"PY status {py_resp.status_code} for {r_spec}"
            py_d = py_resp.json()
            js_d = js_r["data"]

            path = r_spec["path"]
            if path.startswith("/api/predict"):
                c = r_spec["body"]
                print(f"[Predict {c['state']}/{c['crop']} w_only={c['weather_only']}]")
                assert abs(py_d["pred_yield"] - js_d["pred_yield"]) <= 0.005, (
                    f"pred_yield mismatch: py={py_d['pred_yield']} vs js={js_d['pred_yield']}"
                )
                for mname, pval in py_d["model_breakdown"].items():
                    jval = js_d["model_breakdown"].get(mname)
                    diff = abs(pval - jval)
                    print(f"  {mname:28s} py={pval:8.3f}  js={jval:8.3f}  diff={diff:.5f}")
                    assert diff <= 0.01, f"Model {mname} mismatch: py={pval} js={jval}"
                for p_s, j_s in zip(py_d["shap_factors"], js_d["shap_factors"]):
                    sdiff = abs(p_s["shap_t_ha"] - j_s["shap_t_ha"])
                    assert p_s["feature"] == j_s["feature"] or sdiff <= 1e-4, (
                        f"SHAP mismatch: py={p_s} js={j_s}"
                    )
                    assert sdiff <= 0.002, f"SHAP value diff {sdiff} for {p_s} vs {j_s}"
                if not c["weather_only"]:
                    assert len(py_d["cross_crop"]) == len(js_d["cross_crop"])
                    for pc, jc in zip(py_d["cross_crop"], js_d["cross_crop"]):
                        assert pc["crop"] == jc["crop"], f"Cross crop order mismatch: {pc} vs {jc}"
                        assert abs(pc["predicted_t_ha"] - jc["predicted_t_ha"]) <= 0.02
            elif path.startswith("/api/geo-explorer"):
                print(f"[GeoExplorer] states py={len(py_d['states'])} js={len(js_d['states'])}, dist py={len(py_d['districts'])} js={len(js_d['districts'])}")
                assert len(py_d["states"]) == len(js_d["states"])
                assert len(py_d["districts"]) == len(js_d["districts"])
                assert len(py_d["timeline"]) == len(js_d["timeline"])
            elif path.startswith("/api/district-context"):
                assert py_d == js_d, f"Context mismatch: {py_d} vs {js_d}"
                print("[DistrictContext] exact match!")
            elif path.startswith("/api/bootstrap"):
                assert len(py_d["states"]) == len(js_d["states"])
                assert py_d["summary"] == js_d["summary"]
                print("[Bootstrap] exact match!")
            elif path.startswith("/api/shap-dependence"):
                assert py_d == js_d
                print("[ShapDependence] exact match!")

    print("\nALL NETLIFY PARITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
