# Data Dictionary — Multi-Source Leakage-Free Indian Crop Yield Panel (`agri_yield_panel`)

## Dataset Provenance & Curation Summary
- **Primary Agricultural Source:** Ministry of Agriculture & Farmers Welfare, Government of India — District-wise, Season-wise Area, Production, and Yield (APY) open archive (`data.gov.in` / Kaggle `crop_production.csv`, raw `246,091` rows, 1997–2015).
- **Meteorological & Soil Source:** NASA Langley Research Center POWER Project (`community=AG`, MERRA-2 / CERES agro-climatology monthly reanalysis, 1997–2016) queried across `271` 1.0° × 1.0° spatial grid cells covering all Indian districts.
- **Geospatial Source:** India District Centroid Coordinates (`732` districts) + India States GeoJSON.
- **Filtering & Quality Control:**
  1. Dropped rows with missing `Production`, `Area < 1.0 ha`, or `Production <= 0` (`246,091 -> 238,828`).
  2. Excluded `Coconut` (units recorded in nuts/ha rather than tonnes/ha) and focused on India's Top 10 major crops across Cereals, Pulses, Oilseeds, and Cash Crops (`96,610` rows).
  3. Removed census unit-error extremes exceeding crop-specific biological upper bounds (`96,485` rows).
  4. Enforced strictly past-only autoregressive lag availability (`k >= 1`, `Yield_Lag1` non-null) to guarantee zero lag-imputation leakage (`86,865` final validated rows, `1998–2015`, `33` States/UTs, `640` Districts, `0` missing values).

## Feature Schema (`44` Columns)

| Column | Type | Category | Description & Leakage Guarantee |
| :--- | :--- | :--- | :--- |
| `State_Name` | string | Identifier | Indian State or Union Territory (`33` unique). |
| `District_Name` | string | Identifier | Canonical Indian District (`640` unique). |
| `Crop_Year` | int | Identifier | Agricultural year `t` (`1998–2015`, July `t` to June `t+1`). |
| `Season` | string | Identifier | Cropping season (`Kharif`, `Rabi`, `Whole Year`, `Summer`, `Autumn`, `Winter`). |
| `Crop` | string | Identifier | Standardized crop name (`10` crops: Rice, Maize, Moong, Urad, Groundnut, Sesamum, Wheat, Sugarcane, Rapeseed & Mustard, Arhar / Tur). |
| `Crop_Group` | string | Categorical | Agronomic class (`Cereal`, `Pulse`, `Oilseed`, `Cash Crop`). |
| `Area` | float | Pre-Sown Input | Cultivated/harvested area in hectares (`ha`). |
| `Production` | float | Target Audit Only | Total crop production in tonnes (NEVER used as predictor). |
| `Yield_t_ha` | float | **Target** | Primary regression target: `Production / Area` in metric tonnes per hectare (`t/ha`). |
| `Latitude`, `Longitude` | float | Geospatial | District centroid (or state centroid fallback) coordinates. |
| `Yield_Lag1`, `Yield_Lag2`, `Yield_Lag3` | float | Past Yield Lags | Prior-season district-crop yields strictly at `t-1`, `t-2`, `t-3` (`k >= 1`). |
| `Yield_Roll3_Mean`, `Yield_Roll3_Std` | float | Past Yield Stats | Trailing 3-year rolling mean and standard deviation strictly up to `t-1`. |
| `Yield_Momentum`, `Yield_Trend_Slope` | float | Past Trajectory | `Yield_Lag1 - Yield_Roll3_Mean` and `Yield_Lag1 - Yield_Lag2`. |
| `State_Crop_Expanding_Mean` | float | Past Regional Prior | Expanding state-season-crop mean yield strictly over years `< t`. |
| `Area_Lag1`, `District_Total_Area_Lag1`, `Crop_Area_Share_Lag1`, `Area_Change_Pct`, `Log_Area` | float | Area Dynamics | Pre-season area scale, year-over-year expansion, and prior district crop share. |
| `Seasonal_Rainfall_mm` | float | NASA POWER Weather | Accumulated `PRECTOTCORR` precipitation strictly over season phenological window (`mm`). |
| `Temp_Mean_C`, `Temp_Max_C`, `Temp_Min_C`, `Diurnal_Temp_Range_C` | float | NASA POWER Weather | Seasonal mean, peak, minimum temperature, and diurnal spread (`°C`). |
| `Relative_Humidity_pct` | float | NASA POWER Weather | Mean 2m relative humidity `RH2M` (`%`). |
| `Solar_Radiation_MJ` | float | NASA POWER Weather | Mean downward shortwave radiation `ALLSKY_SFC_SW_DWN` (`MJ/m²/day`). |
| `Soil_Wetness_Top` | float | NASA POWER Soil | Mean surface soil wetness `GWETTOP` (`0–1` saturation fraction). |
| `Aridity_Moisture_Index` | float | Engineered Agro-Index | De Martonne seasonal moisture index `Seasonal_Rainfall_mm / (Temp_Mean_C + 10)`. |
| `Heat_Stress_Excess_C` | float | Engineered Agro-Index | Degree excess above 35 °C threshold `max(0, Temp_Max_C - 35)`. |
| `GDD_Proxy` | float | Engineered Agro-Index | Accumulated seasonal Growing Degree Days (`base 10 °C`). |
| `Past_Rain_Baseline`, `Past_Temp_Baseline`, `Rainfall_Anomaly_Pct`, `Temp_Anomaly_C` | float | Past-Only Climate Anomaly | Seasonal rainfall/temperature deviations relative strictly to expanding past years `< t`. |
