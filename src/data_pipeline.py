"""
Multi-Source Leakage-Free Data Acquisition & Feature Engineering Pipeline
-------------------------------------------------------------------------
Sources:
1. Ministry of Agriculture & Farmers Welfare (data.gov.in / Kaggle APY):
   District-Season-Crop-Year Area, Production, Yield records across India (1997-2015).
2. India District Centroid Coordinates (732 districts) + India States GeoJSON.
3. NASA POWER Agro-Climatology API (MERRA-2 / CERES satellite reanalysis, 1997-2016):
   Precipitation, T2M, T2M_MAX, T2M_MIN, Relative Humidity, Solar Radiation, Surface Soil Wetness.

All temporal features (yield lags, rolling stats, climate anomalies, regional priors) are computed
strictly using past-only observations (k >= 1) to prevent any temporal data leakage.
"""

from __future__ import annotations

import concurrent.futures
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROC_DIR = ROOT_DIR / "data" / "processed"

APY_URL = "https://raw.githubusercontent.com/FuriXD/crop-production-analysis/main/crop_production.csv"
DIST_COORDS_URL = "https://raw.githubusercontent.com/SaravananSuriya/Phonepe-Pulse-Data-Visualization-and-Exploration/main/lat-&-lon-india-district.csv"
STATES_GEOJSON_URL = "https://gist.githubusercontent.com/jbrobst/56c13bbbf9d97d187fea01ca62ea5112/raw/e388c4cae20aa53cb5090210a42ebb9b765c0a36/india_states.geojson"

TOP_10_CROPS = [
    "Rice",
    "Maize",
    "Moong(Green Gram)",
    "Urad",
    "Sesamum",
    "Groundnut",
    "Wheat",
    "Sugarcane",
    "Rapeseed &Mustard",
    "Arhar/Tur",
]

CROP_CLEAN_NAMES = {
    "Rice": "Rice",
    "Maize": "Maize",
    "Moong(Green Gram)": "Moong (Green Gram)",
    "Urad": "Urad",
    "Sesamum": "Sesamum",
    "Groundnut": "Groundnut",
    "Wheat": "Wheat",
    "Sugarcane": "Sugarcane",
    "Rapeseed &Mustard": "Rapeseed & Mustard",
    "Arhar/Tur": "Arhar / Tur",
}

CROP_GROUP_MAP = {
    "Rice": "Cereal",
    "Wheat": "Cereal",
    "Maize": "Cereal",
    "Moong (Green Gram)": "Pulse",
    "Urad": "Pulse",
    "Arhar / Tur": "Pulse",
    "Groundnut": "Oilseed",
    "Rapeseed & Mustard": "Oilseed",
    "Sesamum": "Oilseed",
    "Sugarcane": "Cash Crop",
}

# Biological upper yield bounds (tonnes/ha) to filter census entry typos (e.g., unit errors)
CROP_MAX_YIELD_THA = {
    "Rice": 15.0,
    "Wheat": 12.0,
    "Maize": 15.0,
    "Moong (Green Gram)": 5.0,
    "Urad": 5.0,
    "Arhar / Tur": 6.0,
    "Groundnut": 10.0,
    "Rapeseed & Mustard": 6.0,
    "Sesamum": 4.0,
    "Sugarcane": 250.0,
}

# Common historical district spelling aliases -> modern standardized names
DISTRICT_ALIASES = {
    "bangalore": "bengaluru urban",
    "bangalore rural": "bengaluru rural",
    "gulbarga": "kalaburagi",
    "belgaum": "belagavi",
    "bellary": "ballari",
    "mysore": "mysuru",
    "shimoga": "shivamogga",
    "tumkur": "tumakuru",
    "bijapur": "vijayapura",
    "chikmagalur": "chikkamagaluru",
    "allahabad": "prayagraj",
    "faizabad": "ayodhya",
    "gurgaon": "gurugram",
    "mewat": "nuh",
    "osmanabad": "dharashiv",
    "aurangabad": "chhatrapati sambhajinagar",
    "ahmadabad": "ahmedabad",
    "baroda": "vadodara",
    "broach": "bharuch",
    "baleshwar": "balasore",
    "cuttak": "cuttack",
    "koch bihar": "cooch behar",
    "darjiling": "darjeeling",
    "haora": "howrah",
    "hugli": "hooghly",
    "maldah": "malda",
    "medinipur": "paschim medinipur",
    "medinipur east": "purba medinipur",
    "medinipur west": "paschim medinipur",
    "north twenty four parganas": "north 24 parganas",
    "south twenty four parganas": "south 24 parganas",
    "pondicherry": "puducherry",
    "cuddapah": "ysr",
    "kadapa": "ysr",
    "nellore": "sri potti sriramulu nellore",
    "rangareddi": "ranga reddy",
    "rangareddy": "ranga reddy",
    "mahbubnagar": "mahabubnagar",
    "karimnagar": "karimnagar",
    "khammam": "khammam",
    "dangs": "dang",
    "panch mahals": "panchmahal",
    "banas kantha": "banaskantha",
    "sabar kantha": "sabarkantha",
    "dohad": "dahod",
    "kachchh": "kutch",
    "the nilgiris": "nilgiris",
    "tiruchirappalli": "tiruchirappalli",
    "kanchipuram": "kancheepuram",
    "thoothukkudi": "thoothukudi",
    "viluppuram": "villupuram",
    "tiruvallur": "thiruvallur",
    "tiruvannamalai": "thiruvannamalai",
    "tiruvarur": "thiruvarur",
    "kheri": "lakhimpur kheri",
    "sant ravidas nagar": "bhadohi",
    "jyotiba phule nagar": "amroha",
    "mahamaya nagar": "hathras",
    "kushinagar": "kushinagar",
    "siddharth nagar": "siddharthnagar",
    "muktsar": "sri muktsar sahib",
    "nawanshahr": "shahid bhagat singh nagar",
    "firozpur": "ferozepur",
    "ropar": "rupnagar",
    "sibsagar": "sivasagar",
    "marigaon": "morigaon",
    "kamrup metro": "kamrup metropolitan",
    "dima hasao": "dima hasao",
    "north cachar hills": "dima hasao",
    "karbi anglong": "karbi anglong",
    "purbi singhbhum": "east singhbhum",
    "pashchimi singhbhum": "west singhbhum",
    "kodarma": "koderma",
    "palamu": "palamau",
    "sahibganj": "sahebganj",
    "khordha": "khordha",
    "baudh": "boudh",
    "subarnapur": "sonepur",
    "anugul": "angul",
    "jagatsinghapur": "jagatsinghpur",
    "kendrapara": "kendrapara",
    "nabarangapur": "nabarangpur",
    "debagarh": "deogarh",
    "keonjhar": "kendujhar",
    "baragarh": "bargarh",
    "balangir": "balangir",
    "kalahandi": "kalahandi",
    "sundargarh": "sundargarh",
    "hardwar": "haridwar",
    "nainital": "nainital",
    "garwal": "pauri garhwal",
    "pauri garhwal": "pauri garhwal",
    "tehri garhwal": "tehri garhwal",
    "udham singh nagar": "udham singh nagar",
    "west nimar": "khargone",
    "east nimar": "khandwa",
    "narsimhapur": "narsinghpur",
    "kawardha": "kabirdham",
    "koriya": "korea",
    "janjgir champa": "janjgir-champa",
    "mahasamund": "mahasamund",
    "durg": "durg",
    "bilaspur": "bilaspur",
    "ganganagar": "sri ganganagar",
    "jalor": "jalore",
    "jhunjhunun": "jhunjhunu",
    "dhaulpur": "dholpur",
    "chittaurgarh": "chittorgarh",
    "sawai madhopur": "sawai madhopur",
    "rajsamand": "rajsamand",
}

STATE_CENTROIDS = {
    "Andaman and Nicobar Islands": (11.74, 92.65),
    "Andhra Pradesh": (15.91, 79.74),
    "Arunachal Pradesh": (28.21, 94.72),
    "Assam": (26.20, 92.93),
    "Bihar": (25.09, 85.31),
    "Chandigarh": (30.73, 76.77),
    "Chhattisgarh": (21.27, 81.86),
    "Dadra and Nagar Haveli": (20.18, 73.01),
    "Goa": (15.29, 74.12),
    "Gujarat": (22.25, 71.19),
    "Haryana": (29.05, 76.08),
    "Himachal Pradesh": (31.10, 77.17),
    "Jammu and Kashmir": (33.77, 76.57),
    "Jharkhand": (23.61, 85.27),
    "Karnataka": (15.31, 75.71),
    "Kerala": (10.85, 76.27),
    "Madhya Pradesh": (22.97, 78.65),
    "Maharashtra": (19.75, 75.71),
    "Manipur": (24.66, 93.90),
    "Meghalaya": (25.46, 91.36),
    "Mizoram": (23.16, 92.93),
    "Nagaland": (26.15, 94.56),
    "Odisha": (20.95, 85.09),
    "Puducherry": (11.94, 79.80),
    "Punjab": (31.14, 75.34),
    "Rajasthan": (27.02, 74.21),
    "Sikkim": (27.53, 88.51),
    "Tamil Nadu": (11.12, 78.65),
    "Telangana": (18.11, 79.01),
    "Tripura": (23.94, 91.98),
    "Uttar Pradesh": (26.84, 80.94),
    "Uttarakhand": (30.06, 79.01),
    "West Bengal": (22.98, 87.85),
}

DAYS_IN_MONTH = {1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}


def normalize_name(name: str) -> str:
    s = re.sub(r"[^a-z0-9\s]", " ", str(name).lower()).strip()
    return re.sub(r"\s+", " ", s)


def download_file(url: str, dest: Path, timeout: int = 30) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100:
        return dest
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest


def map_district_coordinates(df: pd.DataFrame, coords_df: pd.DataFrame) -> pd.DataFrame:
    coords_df = coords_df.copy()
    coords_df["norm_dist"] = coords_df["District"].apply(normalize_name)
    coord_map: Dict[str, Tuple[float, float]] = {}
    for _, row in coords_df.iterrows():
        lat = float(row["lat"] if pd.notna(row["lat"]) else row["Latitude"])
        lon = float(row["lon"] if pd.notna(row["lon"]) else row["Longitude"])
        coord_map[row["norm_dist"]] = (lat, lon)

    lats, lons, match_types = [], [], []
    for st, dt in zip(df["State_Name"], df["District_Name"]):
        nd = normalize_name(dt)
        nd_alias = DISTRICT_ALIASES.get(nd, nd)
        if nd in coord_map:
            lat, lon = coord_map[nd]
            mtype = "exact"
        elif nd_alias in coord_map:
            lat, lon = coord_map[nd_alias]
            mtype = "alias"
        else:
            lat, lon = STATE_CENTROIDS.get(st, (22.5, 79.0))
            mtype = "state_centroid"
        lats.append(lat)
        lons.append(lon)
        match_types.append(mtype)

    out = df.copy()
    out["Latitude"] = lats
    out["Longitude"] = lons
    out["Coord_Match"] = match_types
    # Snap to 1.0 deg grid for NASA POWER batch download (~130 Indian cells)
    out["Grid_Lat"] = (out["Latitude"]).round(0)
    out["Grid_Lon"] = (out["Longitude"]).round(0)
    return out


def fetch_nasa_power_cell(lat: float, lon: float) -> List[dict]:
    url = (
        "https://power.larc.nasa.gov/api/temporal/monthly/point"
        f"?parameters=T2M,T2M_MAX,T2M_MIN,PRECTOTCORR,RH2M,ALLSKY_SFC_SW_DWN,GWETTOP"
        f"&community=AG&longitude={lon}&latitude={lat}&start=1997&end=2016&format=JSON"
    )
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=25)
            if r.status_code == 200:
                params = r.json()["properties"]["parameter"]
                rows = []
                keys = [k for k in params["T2M"].keys() if not k.endswith("13")]
                for ym in keys:
                    yr = int(ym[:4])
                    mo = int(ym[4:])
                    rows.append(
                        {
                            "Grid_Lat": lat,
                            "Grid_Lon": lon,
                            "Year": yr,
                            "Month": mo,
                            "T2M": params["T2M"][ym],
                            "T2M_MAX": params["T2M_MAX"][ym],
                            "T2M_MIN": params["T2M_MIN"][ym],
                            "PRECTOTCORR": params["PRECTOTCORR"][ym],
                            "RH2M": params["RH2M"][ym],
                            "ALLSKY_SFC_SW_DWN": params["ALLSKY_SFC_SW_DWN"][ym],
                            "GWETTOP": params["GWETTOP"][ym],
                        }
                    )
                return rows
        except Exception:
            time.sleep(1.0 + attempt)
    return []


def build_nasa_power_table(grid_cells: List[Tuple[float, float]]) -> pd.DataFrame:
    cache_path = RAW_DIR / "nasa_power_monthly.parquet"
    if cache_path.exists():
        cached = pd.read_parquet(cache_path)
        existing = set(zip(cached["Grid_Lat"], cached["Grid_Lon"]))
        missing = [c for c in grid_cells if c not in existing]
        if not missing:
            return cached
    else:
        cached = pd.DataFrame()
        missing = grid_cells

    print(f"Fetching NASA POWER monthly agro-climatology for {len(missing)} grid cells...")
    all_rows: List[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(fetch_nasa_power_cell, lat, lon) for lat, lon in missing]
        for f in concurrent.futures.as_completed(futs):
            all_rows.extend(f.result())

    new_df = pd.DataFrame(all_rows)
    if not cached.empty and not new_df.empty:
        out = pd.concat([cached, new_df], ignore_index=True).drop_duplicates(
            subset=["Grid_Lat", "Grid_Lon", "Year", "Month"]
        )
    elif not new_df.empty:
        out = new_df
    else:
        out = cached

    for col in ["T2M", "T2M_MAX", "T2M_MIN", "PRECTOTCORR", "RH2M", "ALLSKY_SFC_SW_DWN", "GWETTOP"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out.loc[out[col] < -900, col] = np.nan

    out["Monthly_Rain_mm"] = out["PRECTOTCORR"] * out["Month"].map(DAYS_IN_MONTH)
    out.to_parquet(cache_path, index=False)
    return out


def aggregate_seasonal_weather(weather_df: pd.DataFrame) -> pd.DataFrame:
    """
    Align NASA POWER monthly series to Indian agricultural year phenological windows.
    In Indian DES statistics, Crop_Year t spans July(t) to June(t+1):
      - Kharif: Jun-Oct (t)
      - Autumn: Jul-Oct (t)
      - Rabi: Nov-Dec (t) + Jan-Mar (t+1)
      - Winter: Nov-Dec (t) + Jan-Feb (t+1)
      - Summer: Mar-Jun (t+1)
      - Whole Year: Jul-Dec (t) + Jan-Jun (t+1)
    """
    season_defs = {
        "Kharif": [(0, m) for m in [6, 7, 8, 9, 10]],
        "Autumn": [(0, m) for m in [7, 8, 9, 10]],
        "Rabi": [(0, 11), (0, 12), (1, 1), (1, 2), (1, 3)],
        "Winter": [(0, 11), (0, 12), (1, 1), (1, 2)],
        "Summer": [(1, m) for m in [3, 4, 5, 6]],
        "Whole Year": [(0, m) for m in [7, 8, 9, 10, 11, 12]] + [(1, m) for m in [1, 2, 3, 4, 5, 6]],
    }
    records = []
    # Build lookup index by (Grid_Lat, Grid_Lon, Year, Month)
    w = weather_df.copy()
    cells = w[["Grid_Lat", "Grid_Lon"]].drop_duplicates().to_records(index=False)
    w_idx = w.set_index(["Grid_Lat", "Grid_Lon", "Year", "Month"])

    # Fast vectorized pivot approach
    for season, offsets in season_defs.items():
        parts = []
        for yr_off, mo in offsets:
            sub = w[w["Month"] == mo].copy()
            sub["Crop_Year"] = sub["Year"] - yr_off
            parts.append(sub)
        cat = pd.concat(parts, ignore_index=True)
        cat = cat[(cat["Crop_Year"] >= 1997) & (cat["Crop_Year"] <= 2015)]
        agg = (
            cat.groupby(["Grid_Lat", "Grid_Lon", "Crop_Year"], as_index=False)
            .agg(
                Seasonal_Rainfall_mm=("Monthly_Rain_mm", "sum"),
                Temp_Mean_C=("T2M", "mean"),
                Temp_Max_C=("T2M_MAX", "max"),
                Temp_Min_C=("T2M_MIN", "min"),
                Relative_Humidity_pct=("RH2M", "mean"),
                Solar_Radiation_MJ=("ALLSKY_SFC_SW_DWN", "mean"),
                Soil_Wetness_Top=("GWETTOP", "mean"),
                Season_Months=("Month", "count"),
            )
        )
        agg["Season"] = season
        records.append(agg)

    seasonal = pd.concat(records, ignore_index=True)
    seasonal["Diurnal_Temp_Range_C"] = seasonal["Temp_Max_C"] - seasonal["Temp_Min_C"]
    seasonal["Aridity_Moisture_Index"] = seasonal["Seasonal_Rainfall_mm"] / (seasonal["Temp_Mean_C"] + 10.0)
    seasonal["Heat_Stress_Excess_C"] = np.maximum(0.0, seasonal["Temp_Max_C"] - 35.0)
    seasonal["GDD_Proxy"] = (
        np.maximum(0.0, ((seasonal["Temp_Max_C"] + seasonal["Temp_Min_C"]) / 2.0) - 10.0)
        * seasonal["Season_Months"]
        * 30.0
    )
    return seasonal


def run_pipeline() -> Tuple[pd.DataFrame, dict]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    apy_path = download_file(APY_URL, RAW_DIR / "crop_production.csv")
    coords_path = download_file(DIST_COORDS_URL, RAW_DIR / "india_district_coords.csv")
    download_file(STATES_GEOJSON_URL, RAW_DIR / "india_states.geojson")

    raw_df = pd.read_csv(apy_path)
    coords_df = pd.read_csv(coords_path)

    audit = {"raw_rows": int(len(raw_df))}
    df = raw_df.copy()
    for col in ["State_Name", "District_Name", "Season", "Crop"]:
        df[col] = df[col].astype(str).str.strip()

    # Step 1: Drop nulls & invalid areas/production
    df = df.dropna(subset=["Production"]).copy()
    df = df[(df["Area"] >= 1.0) & (df["Production"] > 0.0)].copy()
    audit["valid_area_prod_rows"] = int(len(df))

    # Step 2: Exclude Coconut (units in nuts/ha) and filter to Top 10 major crops
    df = df[df["Crop"].isin(TOP_10_CROPS)].copy()
    df["Crop"] = df["Crop"].map(CROP_CLEAN_NAMES)
    df["Crop_Group"] = df["Crop"].map(CROP_GROUP_MAP)
    df["Yield_t_ha"] = df["Production"] / df["Area"]
    audit["top10_crops_rows"] = int(len(df))

    # Step 3: Remove extreme biological data-entry glitches
    max_bounds = df["Crop"].map(CROP_MAX_YIELD_THA)
    df = df[(df["Yield_t_ha"] > 0.01) & (df["Yield_t_ha"] <= max_bounds)].copy()
    audit["biologically_valid_rows"] = int(len(df))

    # Step 4: Map coordinates and compute district total sown area per year (past-only lag later)
    df = map_district_coordinates(df, coords_df)
    grid_cells = sorted(set(zip(df["Grid_Lat"], df["Grid_Lon"])))
    weather_monthly = build_nasa_power_table(grid_cells)
    seasonal_weather = aggregate_seasonal_weather(weather_monthly)

    df = df.merge(
        seasonal_weather,
        on=["Grid_Lat", "Grid_Lon", "Crop_Year", "Season"],
        how="left",
    )
    audit["after_weather_join_rows"] = int(len(df))

    # Step 5: Compute strictly past-only autoregressive & climate-anomaly features
    df = df.sort_values(["State_Name", "District_Name", "Season", "Crop", "Crop_Year"]).reset_index(drop=True)

    grp_cols = ["State_Name", "District_Name", "Season", "Crop"]
    g = df.groupby(grp_cols, sort=False)

    df["Yield_Lag1"] = g["Yield_t_ha"].shift(1)
    df["Yield_Lag2"] = g["Yield_t_ha"].shift(2)
    df["Yield_Lag3"] = g["Yield_t_ha"].shift(3)
    df["Area_Lag1"] = g["Area"].shift(1)

    # Trailing 3-year mean & std strictly prior to year t (using shifted series!)
    shifted_y = g["Yield_t_ha"].shift(1)
    df["Yield_Roll3_Mean"] = (
        shifted_y.groupby([df["State_Name"], df["District_Name"], df["Season"], df["Crop"]], sort=False)
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=[0, 1, 2, 3], drop=True)
    )
    df["Yield_Roll3_Std"] = (
        shifted_y.groupby([df["State_Name"], df["District_Name"], df["Season"], df["Crop"]], sort=False)
        .rolling(3, min_periods=1)
        .std()
        .fillna(0.0)
        .reset_index(level=[0, 1, 2, 3], drop=True)
    )

    # Expanding prior mean strictly < t for each (State, Crop, Season)
    df = df.sort_values(["State_Name", "Crop", "Season", "Crop_Year"]).reset_index(drop=True)
    st_grp = df.groupby(["State_Name", "Crop", "Season"], sort=False)["Yield_t_ha"]
    cum_sum = st_grp.cumsum() - df["Yield_t_ha"]
    cum_cnt = df.groupby(["State_Name", "Crop", "Season"], sort=False).cumcount()
    df["State_Crop_Expanding_Mean"] = np.where(cum_cnt > 0, cum_sum / np.maximum(cum_cnt, 1), np.nan)

    # Past-only district climate anomalies (< t)
    df = df.sort_values(["State_Name", "District_Name", "Season", "Crop_Year"]).reset_index(drop=True)
    # Deduplicate district-season-year weather before computing expanding baseline
    dist_w = (
        df[["State_Name", "District_Name", "Season", "Crop_Year", "Seasonal_Rainfall_mm", "Temp_Mean_C"]]
        .drop_duplicates()
        .sort_values(["State_Name", "District_Name", "Season", "Crop_Year"])
        .reset_index(drop=True)
    )
    w_grp = dist_w.groupby(["State_Name", "District_Name", "Season"], sort=False)
    r_cum = w_grp["Seasonal_Rainfall_mm"].cumsum() - dist_w["Seasonal_Rainfall_mm"]
    t_cum = w_grp["Temp_Mean_C"].cumsum() - dist_w["Temp_Mean_C"]
    w_cnt = w_grp.cumcount()
    dist_w["Past_Rain_Baseline"] = np.where(w_cnt > 0, r_cum / np.maximum(w_cnt, 1), dist_w["Seasonal_Rainfall_mm"])
    dist_w["Past_Temp_Baseline"] = np.where(w_cnt > 0, t_cum / np.maximum(w_cnt, 1), dist_w["Temp_Mean_C"])
    dist_w["Rainfall_Anomaly_Pct"] = (
        (dist_w["Seasonal_Rainfall_mm"] - dist_w["Past_Rain_Baseline"])
        / np.maximum(dist_w["Past_Rain_Baseline"], 10.0)
    ) * 100.0
    dist_w["Temp_Anomaly_C"] = dist_w["Temp_Mean_C"] - dist_w["Past_Temp_Baseline"]

    df = df.merge(
        dist_w[
            [
                "State_Name",
                "District_Name",
                "Season",
                "Crop_Year",
                "Past_Rain_Baseline",
                "Past_Temp_Baseline",
                "Rainfall_Anomaly_Pct",
                "Temp_Anomaly_C",
            ]
        ],
        on=["State_Name", "District_Name", "Season", "Crop_Year"],
        how="left",
    )

    # District total cultivated area in year t-1 (pre-season proxy)
    dist_area = (
        df.groupby(["State_Name", "District_Name", "Crop_Year"], as_index=False)["Area"]
        .sum()
        .rename(columns={"Area": "District_Total_Area"})
        .sort_values(["State_Name", "District_Name", "Crop_Year"])
    )
    dist_area["District_Total_Area_Lag1"] = dist_area.groupby(["State_Name", "District_Name"])[
        "District_Total_Area"
    ].shift(1)
    df = df.merge(
        dist_area[["State_Name", "District_Name", "Crop_Year", "District_Total_Area_Lag1"]],
        on=["State_Name", "District_Name", "Crop_Year"],
        how="left",
    )

    # Filter strictly to records with valid Yield_Lag1 (k >= 1 guarantees zero lag imputation leakage)
    df = df[df["Yield_Lag1"].notna()].copy()
    df["Yield_Lag2"] = df["Yield_Lag2"].fillna(df["Yield_Lag1"])
    df["Yield_Lag3"] = df["Yield_Lag3"].fillna(df["Yield_Lag2"])
    df["State_Crop_Expanding_Mean"] = df["State_Crop_Expanding_Mean"].fillna(df["Yield_Lag1"])
    df["Area_Lag1"] = df["Area_Lag1"].fillna(df["Area"])
    df["District_Total_Area_Lag1"] = df["District_Total_Area_Lag1"].fillna(df["Area"])

    df["Yield_Momentum"] = df["Yield_Lag1"] - df["Yield_Roll3_Mean"]
    df["Yield_Trend_Slope"] = df["Yield_Lag1"] - df["Yield_Lag2"]
    df["Log_Area"] = np.log1p(df["Area"])
    df["Area_Change_Pct"] = np.clip((df["Area"] - df["Area_Lag1"]) / (df["Area_Lag1"] + 1.0), -2.0, 5.0)
    df["Crop_Area_Share_Lag1"] = np.clip(df["Area_Lag1"] / np.maximum(df["District_Total_Area_Lag1"], 1.0), 0.0, 1.0)
    df["Years_Since_1997"] = df["Crop_Year"] - 1997

    # Fill rare edge-case missing weather cells using state-season-year median
    weather_cols = [
        "Seasonal_Rainfall_mm",
        "Temp_Mean_C",
        "Temp_Max_C",
        "Temp_Min_C",
        "Relative_Humidity_pct",
        "Solar_Radiation_MJ",
        "Soil_Wetness_Top",
        "Diurnal_Temp_Range_C",
        "Aridity_Moisture_Index",
        "Heat_Stress_Excess_C",
        "GDD_Proxy",
        "Rainfall_Anomaly_Pct",
        "Temp_Anomaly_C",
    ]
    for wc in weather_cols:
        df[wc] = df[wc].fillna(df.groupby(["State_Name", "Season"])[wc].transform("median"))
        df[wc] = df[wc].fillna(df[wc].median())

    df = df.sort_values(["Crop_Year", "State_Name", "District_Name", "Season", "Crop"]).reset_index(drop=True)
    audit["final_curated_rows"] = int(len(df))
    audit["n_states"] = int(df["State_Name"].nunique())
    audit["n_districts"] = int(df["District_Name"].nunique())
    audit["n_crops"] = int(df["Crop"].nunique())
    audit["year_min"] = int(df["Crop_Year"].min())
    audit["year_max"] = int(df["Crop_Year"].max())
    audit["coord_match_counts"] = df["Coord_Match"].value_counts().to_dict()
    audit["crop_counts"] = df["Crop"].value_counts().to_dict()

    out_parquet = PROC_DIR / "agri_yield_panel.parquet"
    out_csv = PROC_DIR / "agri_yield_panel.csv"
    audit_json = PROC_DIR / "dataset_audit.json"
    df.to_parquet(out_parquet, index=False)
    df.to_csv(out_csv, index=False)
    audit_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("Pipeline complete! Audit summary:")
    print(json.dumps(audit, indent=2))
    return df, audit


if __name__ == "__main__":
    run_pipeline()
