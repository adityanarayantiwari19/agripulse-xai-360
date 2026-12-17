import fs from "node:fs";
import path from "node:path";
import { JsAgriInferenceEngine } from "../lib/inference_engine.mjs";

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
};

function resolveDataDir() {
  const metaDir =
    typeof import.meta !== "undefined" && typeof import.meta.url === "string"
      ? path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1"))
      : null;
  const cjsDir = typeof __dirname !== "undefined" ? __dirname : null;
  const candidates = [
    path.resolve(process.cwd(), "netlify", "data"),
    process.env.LAMBDA_TASK_ROOT ? path.resolve(process.env.LAMBDA_TASK_ROOT, "netlify", "data") : null,
    metaDir ? path.resolve(metaDir, "..", "data") : null,
    cjsDir ? path.resolve(cjsDir, "..", "data") : null,
  ].filter(Boolean);
  for (const dir of candidates) {
    if (fs.existsSync(path.join(dir, "bootstrap.json"))) return dir;
  }
  throw new Error(`Unable to locate netlify/data directory. Checked: ${candidates.join(", ")}`);
}

let CACHE = null;
function getResources() {
  if (CACHE) return CACHE;
  const dataDir = resolveDataDir();
  const loadJson = (name) => JSON.parse(fs.readFileSync(path.join(dataDir, name), "utf-8"));

  const bootstrap = loadJson("bootstrap.json");
  const contexts = loadJson("contexts.json");
  const geoCompact = loadJson("geo_compact.json");
  const shapDep = loadJson("shap_dependence.json");
  const modelsGbdt = loadJson("models_gbdt.json");
  const modelsDl = loadJson("models_dl.json");
  const engine = new JsAgriInferenceEngine(modelsGbdt, modelsDl);

  // Build state-level fallback index once
  const stateRecords = new Map();
  for (const [k, rows] of Object.entries(contexts)) {
    const st = k.split("|")[0];
    if (!stateRecords.has(st)) stateRecords.set(st, []);
    stateRecords.get(st).push(...rows);
  }
  for (const rows of stateRecords.values()) {
    rows.sort((a, b) => a.Crop_Year - b.Crop_Year);
  }

  CACHE = { bootstrap, contexts, stateRecords, geoCompact, shapDep, engine };
  return CACHE;
}

function jsonResp(data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json", ...CORS_HEADERS },
  });
}

function getLatestContext(res, state, district, crop, season) {
  let distRows = res.contexts[`${state}|${district}`];
  if (!distRows || distRows.length === 0) {
    distRows = res.stateRecords.get(state);
  }
  if (!distRows || distRows.length === 0) {
    return null;
  }
  let sub = distRows.filter((r) => r.Crop === crop && r.Season === season);
  if (sub.length === 0) sub = distRows.filter((r) => r.Crop === crop);
  if (sub.length === 0) sub = distRows;
  return { latest: sub[sub.length - 1], distRows };
}

function handleDistrictContext(res, params) {
  const state = params.get("state") || "";
  const district = params.get("district") || "";
  const crop = params.get("crop");
  const season = params.get("season");

  let distRows = res.contexts[`${state}|${district}`];
  if (!distRows || distRows.length === 0) distRows = res.stateRecords.get(state);
  if (!distRows || distRows.length === 0) return jsonResp({ detail: "Location not found" }, 404);

  const cropsAvail = Array.from(new Set(distRows.map((r) => r.Crop))).sort();
  const selCrop = crop && cropsAvail.includes(crop) ? crop : cropsAvail[0];
  const cropRows = distRows.filter((r) => r.Crop === selCrop);
  const seasonsAvail = Array.from(new Set(cropRows.map((r) => r.Season))).sort();
  const selSeason = season && seasonsAvail.includes(season) ? season : seasonsAvail[0];

  const match = cropRows.filter((r) => r.Season === selSeason);
  const latest = match[match.length - 1];

  return jsonResp({
    crops_available: cropsAvail,
    seasons_available: seasonsAvail,
    selected_crop: selCrop,
    selected_season: selSeason,
    defaults: {
      area: Number(Math.max(10.0, latest.Area).toFixed(1)),
      rainfall_mm: Number(latest.Seasonal_Rainfall_mm.toFixed(1)),
      temp_max: Number(latest.Temp_Max_C.toFixed(1)),
      temp_min: Number(latest.Temp_Min_C.toFixed(1)),
      humidity_pct: Number(latest.Relative_Humidity_pct.toFixed(1)),
      soil_wetness: Number(latest.Soil_Wetness_Top.toFixed(2)),
      last_yield: Number(latest.Yield_t_ha.toFixed(2)),
      last_year: latest.Crop_Year,
    },
  });
}

function handlePredict(res, body) {
  const req = {
    state: body.state ?? "Punjab",
    district: body.district ?? "LUDHIANA",
    crop: body.crop ?? "Wheat",
    season: body.season ?? "Rabi",
    area: Number(body.area ?? 1000.0),
    year: Number(body.year ?? 2015),
    rainfall_mm: Number(body.rainfall_mm ?? 150.0),
    temp_max: Number(body.temp_max ?? 29.0),
    temp_min: Number(body.temp_min ?? 10.0),
    humidity_pct: Number(body.humidity_pct ?? 62.0),
    soil_wetness: Number(body.soil_wetness ?? 0.52),
    weather_only: Boolean(body.weather_only ?? false),
  };

  const ctx = getLatestContext(res, req.state, req.district, req.crop, req.season);
  if (!ctx) return jsonResp({ detail: `Unknown state/district: ${req.state} / ${req.district}` }, 404);
  const { latest, distRows } = ctx;
  const tempMean = (req.temp_max + req.temp_min) / 2.0;

  const featRow = res.engine.buildFeatureRow({
    state: req.state,
    district: req.district,
    season: req.season,
    crop: req.crop,
    year: req.year,
    area: req.area,
    lat: latest.Latitude,
    lon: latest.Longitude,
    rainfall_mm: req.rainfall_mm,
    temp_mean: tempMean,
    temp_max: req.temp_max,
    temp_min: req.temp_min,
    humidity_pct: req.humidity_pct,
    solar_mj: latest.Solar_Radiation_MJ,
    soil_wetness: req.soil_wetness,
    yield_lag1: latest.Yield_t_ha,
    yield_roll3_mean: latest.Yield_Roll3_Mean,
    yield_roll3_std: latest.Yield_Roll3_Std,
    state_crop_mean: latest.State_Crop_Expanding_Mean,
    past_rain_base: latest.Past_Rain_Baseline,
    past_temp_base: latest.Past_Temp_Baseline,
    area_lag1: latest.Area,
    dist_total_area_lag1: latest.District_Total_Area_Lag1,
  });

  const predRes = res.engine.predict(featRow, req.weather_only);
  const advisories = res.engine.generateAdvisory(featRow, predRes);

  const crossCrop = [];
  if (!req.weather_only) {
    const candCrops = Array.from(new Set(distRows.filter((r) => r.Crop !== "Sugarcane").map((r) => r.Crop))).sort();
    for (const cc of candCrops) {
      let ccHist = distRows.filter((r) => r.Crop === cc && r.Season === req.season);
      if (ccHist.length === 0) ccHist = distRows.filter((r) => r.Crop === cc);
      const ccLat = ccHist[ccHist.length - 1];
      const fCc = res.engine.buildFeatureRow({
        state: req.state,
        district: req.district,
        season: req.season,
        crop: cc,
        year: req.year,
        area: req.area,
        lat: ccLat.Latitude,
        lon: ccLat.Longitude,
        rainfall_mm: req.rainfall_mm,
        temp_mean: tempMean,
        temp_max: req.temp_max,
        temp_min: req.temp_min,
        humidity_pct: req.humidity_pct,
        solar_mj: ccLat.Solar_Radiation_MJ,
        soil_wetness: req.soil_wetness,
        yield_lag1: ccLat.Yield_t_ha,
        yield_roll3_mean: ccLat.Yield_Roll3_Mean,
        yield_roll3_std: ccLat.Yield_Roll3_Std,
        state_crop_mean: ccLat.State_Crop_Expanding_Mean,
        past_rain_base: ccLat.Past_Rain_Baseline,
        past_temp_base: ccLat.Past_Temp_Baseline,
        area_lag1: ccLat.Area,
        dist_total_area_lag1: ccLat.District_Total_Area_Lag1,
      });
      const rCc = res.engine.predict(fCc, false);
      const cbRow = res.engine.cropBaselineMap.get(cc);
      const zCc = (rCc.pred_yield - cbRow.Mean_Yield) / Math.max(cbRow.Std_Yield, 0.1);
      crossCrop.push({
        crop: cc,
        predicted_t_ha: Number(rCc.pred_yield.toFixed(2)),
        ci_90: `${rCc.lo90.toFixed(2)} – ${rCc.hi90.toFixed(2)}`,
        national_mean_t_ha: Number(cbRow.Mean_Yield.toFixed(2)),
        relative_z: Number(zCc.toFixed(2)),
      });
    }
    crossCrop.sort((a, b) => b.relative_z - a.relative_z);
  }

  const breakdownRounded = {};
  for (const [k, v] of Object.entries(predRes.model_breakdown)) {
    breakdownRounded[k] = Number(v.toFixed(3));
  }

  return jsonResp({
    mode: predRes.mode,
    prior_yield: Number(latest.Yield_t_ha.toFixed(2)),
    pred_yield: Number(predRes.pred_yield.toFixed(3)),
    pred_production_t: Number(predRes.pred_production_t.toFixed(1)),
    lo90: Number(predRes.lo90.toFixed(2)),
    hi90: Number(predRes.hi90.toFixed(2)),
    lo80: Number(predRes.lo80.toFixed(2)),
    hi80: Number(predRes.hi80.toFixed(2)),
    model_breakdown: breakdownRounded,
    shap_factors: predRes.shap_factors.slice(0, 10).map((sf) => ({
      feature: sf.feature,
      value: typeof sf.value === "string" ? sf.value : Number(Number(sf.value).toFixed(3)),
      shap_t_ha: Number(sf.shap_log.toFixed(4)),
    })),
    advisories,
    cross_crop: crossCrop,
  });
}

function handleGeoExplorer(res, params) {
  const g = res.geoCompact;
  const crop = params.get("crop") || "Rice";
  const season = params.get("season") || "All Seasons";
  const yearMin = Number(params.get("year_min") || 2010);
  const yearMax = Number(params.get("year_max") || 2015);
  const metric = params.get("metric") || "Mean Yield (t/ha)";

  const mArrMap = {
    "Mean Yield (t/ha)": g.y,
    "Seasonal Rainfall (mm)": g.rn,
    "Surface Soil Wetness": g.wt,
    "Peak Max Temp (°C)": g.tx,
  };
  const mArr = mArrMap[metric] || g.y;
  const cropIdx = crop === "All Crops" ? -1 : g.crops.indexOf(crop);
  const seasonIdx = season === "All Seasons" ? -1 : g.seasons.indexOf(season);

  const stMap = new Map();
  const dtMap = new Map();
  const yrMap = new Map();

  const n = g.yr.length;
  for (let i = 0; i < n; i++) {
    const yr = g.yr[i];
    if (yr < yearMin || yr > yearMax) continue;
    if (cropIdx !== -1 && g.cr[i] !== cropIdx) continue;
    if (seasonIdx !== -1 && g.ss[i] !== seasonIdx) continue;

    const mv = mArr[i];
    const yv = g.y[i];
    const rn = g.rn[i];
    const tm = g.tm[i];
    const ar = g.ar[i];

    const gsId = g.gs[i];
    let stAcc = stMap.get(gsId);
    if (!stAcc) {
      stAcc = { valSum: 0, n: 0, areaSum: 0, rainSum: 0 };
      stMap.set(gsId, stAcc);
    }
    stAcc.valSum += mv;
    stAcc.n += 1;
    stAcc.areaSum += ar;
    stAcc.rainSum += rn;

    const dtId = g.dt[i];
    let dtAcc = dtMap.get(dtId);
    if (!dtAcc) {
      dtAcc = { valSum: 0, areaSum: 0, rainSum: 0, n: 0 };
      dtMap.set(dtId, dtAcc);
    }
    dtAcc.valSum += mv;
    dtAcc.areaSum += ar;
    dtAcc.rainSum += rn;
    dtAcc.n += 1;

    let yrAcc = yrMap.get(yr);
    if (!yrAcc) {
      yrAcc = { ySum: 0, rSum: 0, tSum: 0, n: 0 };
      yrMap.set(yr, yrAcc);
    }
    yrAcc.ySum += yv;
    yrAcc.rSum += rn;
    yrAcc.tSum += tm;
    yrAcc.n += 1;
  }

  const statesOut = Array.from(stMap.entries()).map(([gsId, a]) => ({
    Geo_State: g.geo_states[gsId],
    value: Number((a.valSum / a.n).toFixed(3)),
    records: a.n,
    total_area: Number(a.areaSum.toFixed(3)),
    mean_rain: Number((a.rainSum / a.n).toFixed(3)),
  }));

  const districtsOut = Array.from(dtMap.entries()).map(([dtId, a]) => {
    const [stId, dtName, lat, lon] = g.districts[dtId];
    return {
      State_Name: g.states[stId],
      District_Name: dtName,
      lat,
      lon,
      value: Number((a.valSum / a.n).toFixed(3)),
      area: Number((a.areaSum / a.n).toFixed(3)),
      rainfall: Number((a.rainSum / a.n).toFixed(3)),
    };
  });

  const timelineOut = Array.from(yrMap.entries())
    .sort((a, b) => a[0] - b[0])
    .map(([yr, a]) => ({
      Crop_Year: yr,
      mean_yield: Number((a.ySum / a.n).toFixed(3)),
      mean_rain: Number((a.rSum / a.n).toFixed(3)),
      mean_temp: Number((a.tSum / a.n).toFixed(3)),
    }));

  return jsonResp({
    geojson: g.geojson,
    states: statesOut,
    districts: districtsOut,
    timeline: timelineOut,
  });
}

export default async function handler(req) {
  if (req.method === "OPTIONS") {
    return new Response("", { status: 204, headers: CORS_HEADERS });
  }

  try {
    const res = getResources();
    const url = new URL(req.url);
    let route = url.pathname
      .replace(/^\/\.netlify\/functions\/api/, "")
      .replace(/^\/api/, "");
    if (!route.startsWith("/")) route = "/" + route;

    if (route === "/health") {
      return jsonResp({ status: "ok", model: "AgroFormer-Stack v2.0 (Netlify Edge/Lambda JS)", rows: res.geoCompact.yr.length });
    }
    if (route === "/bootstrap") {
      return jsonResp(res.bootstrap);
    }
    if (route === "/district-context") {
      return handleDistrictContext(res, url.searchParams);
    }
    if (route === "/predict" && req.method === "POST") {
      const body = await req.json();
      return handlePredict(res, body);
    }
    if (route === "/geo-explorer") {
      return handleGeoExplorer(res, url.searchParams);
    }
    if (route === "/shap-dependence") {
      const feat = url.searchParams.get("feature") || "Temp_Anomaly_C";
      return jsonResp({ feature: feat, points: res.shapDep[feat] || [] });
    }
    return jsonResp({ detail: `Unknown endpoint: ${url.pathname}` }, 404);
  } catch (err) {
    return jsonResp({ detail: String(err?.stack || err) }, 500);
  }
}
