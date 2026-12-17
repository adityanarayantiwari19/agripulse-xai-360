"""
AgriPulse-XAI 360: Interactive Crop Yield Intelligence & Prescriptive Decision Dashboard
----------------------------------------------------------------------------------------
Run with: streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.inference import ART_DIR, DATA_PATH, GEOJSON_PATH, AgriInferenceEngine

st.set_page_config(
    page_title="AgriPulse-XAI 360 | Crop Yield Intelligence",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom Modern Agritech Styling
st.markdown(
    """
<style>
    .stApp {
        background: radial-gradient(circle at top right, #0f2027 0%, #0b111e 55%, #070b14 100%);
        color: #e2e8f0;
    }
    .hero-banner {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.16) 0%, rgba(14, 165, 233, 0.12) 100%);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 16px;
        padding: 1.35rem 1.75rem;
        margin-bottom: 1.1rem;
        backdrop-filter: blur(10px);
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #34d399, #38bdf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hero-sub {
        color: #cbd5e1;
        font-size: 0.96rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .badge-row {
        margin-top: 0.65rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .pill {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #bae6fd;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .advisory-card {
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
        border-left: 4px solid;
        background: rgba(15, 23, 42, 0.72);
    }
    .adv-positive { border-color: #10b981; }
    .adv-warning { border-color: #f59e0b; }
    .adv-danger { border-color: #ef4444; }
    .adv-info { border-color: #38bdf8; }
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 0.75rem 0.9rem;
    }
    div[data-testid="stMetricValue"] > div {
        font-size: 1.28rem !important;
    }
    div[data-testid="stMetricLabel"] p {
        font-size: 0.78rem !important;
    }
    div[data-testid="stMetricDelta"] > div {
        font-size: 0.75rem !important;
    }
    div[data-testid="stTabs"] button[data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.94rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_engine() -> AgriInferenceEngine:
    return AgriInferenceEngine()


@st.cache_data
def load_dashboard_data():
    df_panel = pd.read_parquet(DATA_PATH)
    temporal_df = pd.read_csv(ART_DIR / "temporal_benchmark.csv")
    spatial_df = pd.read_csv(ART_DIR / "spatial_benchmark.csv")
    per_crop_df = pd.read_csv(ART_DIR / "per_crop_benchmark.csv")
    shap_global = pd.read_csv(ART_DIR / "shap_global_importance.csv")
    ft_attn = pd.read_csv(ART_DIR / "ft_attention_importance.csv")
    test_preds = pd.read_parquet(ART_DIR / "test_predictions.parquet")
    prod_sim = pd.read_parquet(ART_DIR / "productivity_simulation.parquet")
    shap_details = pd.read_parquet(ART_DIR / "shap_sample_details.parquet")
    summary = json.loads((ART_DIR / "experiment_summary.json").read_text(encoding="utf-8"))
    geojson = json.loads(Path(GEOJSON_PATH).read_text(encoding="utf-8"))

    crop_baselines = (
        df_panel.groupby("Crop", as_index=False)
        .agg(Mean_Yield=("Yield_t_ha", "mean"), Std_Yield=("Yield_t_ha", "std"))
    )
    return (
        df_panel,
        temporal_df,
        spatial_df,
        per_crop_df,
        shap_global,
        ft_attn,
        test_preds,
        prod_sim,
        shap_details,
        summary,
        geojson,
        crop_baselines,
    )


def style_fig(
    fig: go.Figure, height: int = 400, bottom_legend: bool = True, is_geo: bool = False
) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.55)",
        height=height,
        margin=dict(l=12, r=28, t=52, b=64 if (bottom_legend and not is_geo) else 16),
        font=dict(color="#e2e8f0", size=12),
        title=dict(font=dict(size=14), x=0.01, xanchor="left"),
    )
    if not is_geo:
        fig.update_xaxes(automargin=True)
        fig.update_yaxes(automargin=True)
    if bottom_legend and not is_geo:
        fig.update_layout(
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.16,
                xanchor="center",
                x=0.5,
                title=None,
            )
        )
    return fig


def main() -> None:
    if not (ART_DIR / "experiment_summary.json").exists():
        st.error("Model artifacts not found. Run `python src/data_pipeline.py` and `python src/models/train_benchmark.py` first.")
        st.stop()

    engine = get_engine()
    (
        df_panel,
        temporal_df,
        spatial_df,
        per_crop_df,
        shap_global,
        ft_attn,
        test_preds,
        prod_sim,
        shap_details,
        summary,
        geojson,
        crop_baselines,
    ) = load_dashboard_data()

    # Hero Header
    st.markdown(
        f"""
        <div class="hero-banner">
            <p class="hero-title">AgriPulse-XAI 360 — Next-Gen Crop Yield Intelligence & Prescriptive Decision System</p>
            <p class="hero-sub">
                Leakage-Free Multi-Source Panel ({summary['dataset_rows']:,} records | 33 States | 640 Districts | 10 Major Crops | 1998–2015)
                fusing Govt. of India APY Statistics with NASA POWER Agro-Climatology &amp; Soil Wetness.
            </p>
            <div class="badge-row">
                <span class="pill">CatBoost + LightGBM + XGBoost 3.x (Optuna)</span>
                <span class="pill">PyTorch FT-Transformer &amp; TabGatedNet</span>
                <span class="pill">AgroFormer-Stack + Mondrian Split Conformal (90% CI)</span>
                <span class="pill">TreeSHAP + Counterfactual Crop Switching</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top KPI Strip
    agro_row = temporal_df[temporal_df["Model"] == "AgroFormer-Stack (Proposed)"].iloc[0]
    old_rf_row = temporal_df[temporal_df["Model"] == "Random Forest (Old Paper)"].iloc[0]
    spatial_best = spatial_df.iloc[0]
    imp = summary["improvements"]
    conf = summary["conformal"]
    prod = summary["productivity_simulation"]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Dataset Rows",
        f"{summary['dataset_rows']:,}",
        delta="APY + NASA",
        delta_color="off",
        border=True,
    )
    k2.metric(
        "Best Model R²",
        f"{agro_row['R2']:.4f}",
        delta=f"-{imp['rmse_reduction_vs_old_rf_pct']:.1f}% vs Old RF",
        border=True,
    )
    k3.metric(
        "Test MAE",
        f"{agro_row['MAE_t_ha']:.3f} t/ha",
        delta=f"-{imp['mae_reduction_vs_yenkikar_hybrid_pct']:.1f}% vs Yenkikar",
        border=True,
    )
    k4.metric(
        "90% Conformal",
        f"{conf['picp_90_pct']:.1f}%",
        delta="Target ≥90%",
        delta_color="off",
        border=True,
    )
    k5.metric(
        "Yield Lift",
        f"+{prod['crop_selection_gain_vs_observed_pct']:.1f}%",
        delta=f"+{prod['crop_selection_gain_vs_persistence_pct']:.1f}% vs Persist",
        border=True,
    )

    # Sidebar Global Info & Quick Filters
    with st.sidebar:
        st.header("System Controls")
        st.caption("Dataset: Official Ministry of Agriculture APY + NASA POWER MERRA-2 Agro-Climatology")
        st.markdown(
            f"""
            - **Train (`1998–2010`):** `{summary['train_rows']:,}` rows
            - **Meta-Blend (`2011`):** `{summary['val_blend_rows']:,}` rows
            - **Conformal Cal (`2012`):** `{summary['cal_rows']:,}` rows
            - **Unseen Test (`2013–2015`):** `{summary['test_rows']:,}` rows
            """
        )
        st.divider()
        st.subheader("AgroFormer-Stack Weights")
        w_df = pd.DataFrame(
            [{"Model": k.replace(" (Optuna-Tuned)", "").replace(" (PyTorch)", ""), "Weight": v} for k, v in summary["meta_weights"].items()]
        )
        st.dataframe(w_df, hide_index=True, width="stretch")
        st.divider()
        st.subheader("Zero-Lag Spatial Skill")
        st.write(f"**Best Unseen-State Model:** `{spatial_best['Model']}`")
        st.write(f"**5-Fold State-Held-Out R²:** `{spatial_best['R2']:.4f}`")
        st.write(f"**Spatial RMSE:** `{spatial_best['RMSE_t_ha']:.3f} t/ha`")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🎯 Live Yield & What-If Simulator",
            "🗺️ India Geo-Climatic Explorer",
            "📊 Trending Models vs. Published Papers",
            "🧠 TreeSHAP, Attention & Productivity Lift",
        ]
    )

    # =========================================================================
    # TAB 1: LIVE PREDICTOR, CONFORMAL UNCERTAINTY & COUNTERFACTUAL SIMULATOR
    # =========================================================================
    with tab1:
        col_in, col_out = st.columns([0.92, 1.68], gap="large")

        with col_in:
            st.subheader("Scenario Configuration")
            preset = st.selectbox(
                "Quick Benchmark Scenario",
                [
                    "Custom Selection",
                    "Punjab — Ludhiana (Wheat, Rabi High-Yield)",
                    "Maharashtra — Nagpur (Rice, Kharif Drought Stress)",
                    "Uttar Pradesh — Meerut (Sugarcane, Whole Year)",
                    "Madhya Pradesh — Indore (Maize, Kharif Heat Watch)",
                ],
            )

            states = sorted(df_panel["State_Name"].unique())
            def_state, def_dist, def_season, def_crop = "Punjab", "LUDHIANA", "Rabi", "Wheat"
            rain_override, tmax_override, wet_override = None, None, None

            if preset.startswith("Punjab"):
                def_state, def_dist, def_season, def_crop = "Punjab", "LUDHIANA", "Rabi", "Wheat"
            elif preset.startswith("Maharashtra"):
                def_state, def_dist, def_season, def_crop = "Maharashtra", "NAGPUR", "Kharif", "Rice"
                rain_override, tmax_override, wet_override = 540.0, 38.5, 0.38
            elif preset.startswith("Uttar Pradesh"):
                def_state, def_dist, def_season, def_crop = "Uttar Pradesh", "MEERUT", "Whole Year", "Sugarcane"
                tmax_override = 41.0
            elif preset.startswith("Madhya Pradesh"):
                def_state, def_dist, def_season, def_crop = "Madhya Pradesh", "INDORE", "Kharif", "Maize"
                tmax_override = 37.5

            st_idx = states.index(def_state) if def_state in states else 0
            sel_state = st.selectbox("State / UT", states, index=st_idx)

            state_df = df_panel[df_panel["State_Name"] == sel_state]
            districts = sorted(state_df["District_Name"].unique())
            dt_idx = districts.index(def_dist) if def_dist in districts else 0
            sel_district = st.selectbox("District", districts, index=dt_idx)

            dist_df = state_df[state_df["District_Name"] == sel_district]
            crops_avail = sorted(dist_df["Crop"].unique())
            if not crops_avail:
                crops_avail = sorted(df_panel["Crop"].unique())
            cr_idx = crops_avail.index(def_crop) if def_crop in crops_avail else 0
            sel_crop = st.selectbox("Target Crop", crops_avail, index=cr_idx)

            crop_dist_df = dist_df[dist_df["Crop"] == sel_crop]
            seasons_avail = sorted(crop_dist_df["Season"].unique()) if not crop_dist_df.empty else sorted(dist_df["Season"].unique())
            ss_idx = seasons_avail.index(def_season) if def_season in seasons_avail else 0
            sel_season = st.selectbox("Cropping Season", seasons_avail, index=ss_idx)

            ref_slice = crop_dist_df[crop_dist_df["Season"] == sel_season].sort_values("Crop_Year")
            if ref_slice.empty:
                ref_slice = dist_df.sort_values("Crop_Year")
            latest = ref_slice.iloc[-1]

            c_a, c_y = st.columns(2)
            sel_area = c_a.number_input("Sown Area (ha)", min_value=1.0, max_value=1_000_000.0, value=float(max(10.0, round(latest["Area"], 1))), step=50.0)
            sel_year = c_y.slider("Forecast Year", min_value=2013, max_value=2026, value=2015)

            weather_only_mode = st.toggle(
                "Zero-Lag Climate-Only Mode (Unseen District / No Prior Yield)",
                value=False,
                help="Uses purely satellite weather, soil wetness, geography, and crop season without prior-year yield lags.",
            )

            st.markdown("#### Agro-Climatic What-If Controls (NASA POWER)")
            def_rain = float(rain_override if rain_override is not None else latest["Seasonal_Rainfall_mm"])
            def_tmean = float(latest["Temp_Mean_C"])
            def_tmax = float(tmax_override if tmax_override is not None else latest["Temp_Max_C"])
            def_tmin = float(latest["Temp_Min_C"])
            def_hum = float(latest["Relative_Humidity_pct"])
            def_wet = float(wet_override if wet_override is not None else latest["Soil_Wetness_Top"])
            def_sol = float(latest["Solar_Radiation_MJ"])

            in_rain = st.slider("Seasonal Rainfall (mm)", 20.0, 3500.0, float(np.clip(def_rain, 20.0, 3500.0)), step=10.0)
            c_t1, c_t2 = st.columns(2)
            in_tmax = c_t1.slider("Peak Max Temp (°C)", 15.0, 48.0, float(np.clip(def_tmax, 15.0, 48.0)), step=0.5)
            in_tmin = c_t2.slider("Min Temp (°C)", 0.0, 32.0, float(np.clip(def_tmin, 0.0, 32.0)), step=0.5)
            in_tmean = float((in_tmax + in_tmin) / 2.0)
            c_h1, c_h2 = st.columns(2)
            in_wet = c_h1.slider("Surface Soil Wetness (0–1)", 0.10, 0.95, float(np.clip(def_wet, 0.10, 0.95)), step=0.02)
            in_hum = c_h2.slider("Relative Humidity (%)", 15.0, 95.0, float(np.clip(def_hum, 15.0, 95.0)), step=1.0)

        with col_out:
            feat_row = engine.build_feature_row(
                state=sel_state,
                district=sel_district,
                season=sel_season,
                crop=sel_crop,
                year=sel_year,
                area=sel_area,
                lat=float(latest["Latitude"]),
                lon=float(latest["Longitude"]),
                rainfall_mm=in_rain,
                temp_mean=in_tmean,
                temp_max=in_tmax,
                temp_min=in_tmin,
                humidity_pct=in_hum,
                solar_mj=def_sol,
                soil_wetness=in_wet,
                yield_lag1=float(latest["Yield_t_ha"]),
                yield_roll3_mean=float(latest["Yield_Roll3_Mean"]),
                yield_roll3_std=float(latest["Yield_Roll3_Std"]),
                state_crop_mean=float(latest["State_Crop_Expanding_Mean"]),
                past_rain_base=float(latest["Past_Rain_Baseline"]),
                past_temp_base=float(latest["Past_Temp_Baseline"]),
                area_lag1=float(latest["Area"]),
                dist_total_area_lag1=float(latest["District_Total_Area_Lag1"]),
            )
            res = engine.predict(feat_row, weather_only=weather_only_mode)

            st.subheader(f"Forecast Output — {sel_crop} ({sel_district.title()}, {sel_state})")
            st.caption(f"Active Inference Engine: **{res['mode']}**")

            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Yield", f"{res['pred_yield']:.2f} t/ha", delta=f"{res['pred_yield'] - float(latest['Yield_t_ha']):+.2f} vs prior", border=True)
            m2.metric("Expected Harvest", f"{res['pred_production_t']:,.0f} t", delta=f"{sel_area:,.0f} ha sown", delta_color="off", border=True)
            m3.metric("90% Conformal CI", f"{res['lo90']:.2f}–{res['hi90']:.2f}", delta=f"80%: {res['lo80']:.2f}–{res['hi80']:.2f} t/ha", delta_color="off", border=True)

            # Model Consensus + Conformal Uncertainty Interval Chart
            c_left, c_right = st.columns([1.0, 1.0])
            with c_left:
                mb_df = pd.DataFrame(
                    [
                        {
                            "Model": k.replace(" (Proposed)", "").replace(" (Optuna)", "").replace(" (PyTorch)", ""),
                            "Predicted_Yield_t_ha": v,
                        }
                        for k, v in res["model_breakdown"].items()
                    ]
                ).sort_values("Predicted_Yield_t_ha")
                fig_mb = px.bar(
                    mb_df,
                    x="Predicted_Yield_t_ha",
                    y="Model",
                    orientation="h",
                    color="Predicted_Yield_t_ha",
                    color_continuous_scale="Tealgrn",
                    title="Multi-Model Consensus (90% CI Shaded)",
                    text=mb_df["Predicted_Yield_t_ha"].map(lambda x: f"{x:.2f}"),
                )
                fig_mb.add_vrect(
                    x0=res["lo90"],
                    x1=res["hi90"],
                    fillcolor="rgba(245, 158, 11, 0.14)",
                    line_width=1,
                    line_dash="dot",
                    line_color="#f59e0b",
                )
                max_x = max(float(mb_df["Predicted_Yield_t_ha"].max()), float(res["hi90"]), 0.5)
                fig_mb.update_traces(textposition="outside", cliponaxis=False)
                fig_mb.update_layout(coloraxis_showscale=False, xaxis_range=[0, max_x * 1.22], yaxis_title=None, xaxis_title="Yield (t/ha)")
                st.plotly_chart(style_fig(fig_mb, height=340, bottom_legend=False), width="stretch")

            with c_right:
                if res["shap_factors"]:
                    top_s = pd.DataFrame(res["shap_factors"][:10]).iloc[::-1]
                    top_s["feature_short"] = top_s["feature"].str.replace("State_Crop_Expanding_Mean", "State_Crop_Mean")
                    top_s["Direction"] = np.where(top_s["shap_log"] >= 0, "Positive", "Negative")
                    fig_sh = px.bar(
                        top_s,
                        x="shap_log",
                        y="feature_short",
                        orientation="h",
                        color="Direction",
                        color_discrete_map={"Positive": "#10b981", "Negative": "#f43f5e"},
                        title="Local TreeSHAP Drivers (t/ha Shift)",
                        labels={"shap_log": "SHAP Attribution (t/ha)"},
                    )
                    fig_sh.update_yaxes(title=None)
                    st.plotly_chart(style_fig(fig_sh, height=340, bottom_legend=True), width="stretch")
                else:
                    st.info("Local TreeSHAP waterfall is active in Full AgroFormer-Stack mode. Toggle off Zero-Lag mode to inspect full autoregressive + climate attributions.")

            # Agronomic Advisories
            st.markdown("#### Prescriptive Agronomic Recommendations")
            advisories = engine.generate_advisory(feat_row, res, crop_baselines)
            for adv in advisories:
                cls = f"adv-{adv['level']}"
                st.markdown(
                    f"""
                    <div class="advisory-card {cls}">
                        <strong>{adv['title']}</strong><br/>
                        <span style="color:#cbd5e1;font-size:0.9rem;">{adv['detail']}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Cross-Crop Comparison for Same District & Season
            if not weather_only_mode:
                cand_crops = sorted(dist_df[dist_df["Crop"] != "Sugarcane"]["Crop"].unique())
                if len(cand_crops) >= 2:
                    st.markdown(f"#### Cross-Crop Relative Advantage in {sel_district.title()} ({sel_season})")
                    cand_rows = []
                    for cc in cand_crops:
                        cc_hist = dist_df[(dist_df["Crop"] == cc) & (dist_df["Season"] == sel_season)].sort_values("Crop_Year")
                        if cc_hist.empty:
                            cc_hist = dist_df[dist_df["Crop"] == cc].sort_values("Crop_Year")
                        cc_lat = cc_hist.iloc[-1]
                        f_cc = engine.build_feature_row(
                            state=sel_state, district=sel_district, season=sel_season, crop=cc,
                            year=sel_year, area=sel_area, lat=float(cc_lat["Latitude"]), lon=float(cc_lat["Longitude"]),
                            rainfall_mm=in_rain, temp_mean=in_tmean, temp_max=in_tmax, temp_min=in_tmin,
                            humidity_pct=in_hum, solar_mj=def_sol, soil_wetness=in_wet,
                            yield_lag1=float(cc_lat["Yield_t_ha"]), yield_roll3_mean=float(cc_lat["Yield_Roll3_Mean"]),
                            yield_roll3_std=float(cc_lat["Yield_Roll3_Std"]),
                            state_crop_mean=float(cc_lat["State_Crop_Expanding_Mean"]),
                            past_rain_base=float(cc_lat["Past_Rain_Baseline"]), past_temp_base=float(cc_lat["Past_Temp_Baseline"]),
                            area_lag1=float(cc_lat["Area"]), dist_total_area_lag1=float(cc_lat["District_Total_Area_Lag1"]),
                        )
                        r_cc = engine.predict(f_cc, weather_only=False)
                        cb_info = crop_baselines[crop_baselines["Crop"] == cc].iloc[0]
                        z_cc = (r_cc["pred_yield"] - float(cb_info["Mean_Yield"])) / max(float(cb_info["Std_Yield"]), 0.1)
                        cand_rows.append(
                            {
                                "Crop": cc,
                                "Predicted_t_ha": round(r_cc["pred_yield"], 2),
                                "90%_CI": f"{r_cc['lo90']:.2f} – {r_cc['hi90']:.2f}",
                                "National_Mean_t_ha": round(float(cb_info["Mean_Yield"]), 2),
                                "Relative_Z_Advantage": round(z_cc, 2),
                            }
                        )
                    cand_df = pd.DataFrame(cand_rows).sort_values("Relative_Z_Advantage", ascending=False)
                    st.dataframe(cand_df, hide_index=True, width="stretch")

    # =========================================================================
    # TAB 2: INDIA GEO-CLIMATIC EXPLORER
    # =========================================================================
    with tab2:
        st.subheader("Geospatial & Multi-Year Agro-Climatic Intelligence (1998–2015)")
        f1, f2, f3, f4 = st.columns(4)
        map_crop = f1.selectbox("Filter Crop", ["All Crops"] + sorted(df_panel["Crop"].unique()), index=1)
        map_season = f2.selectbox("Filter Season", ["All Seasons"] + sorted(df_panel["Season"].unique()), index=0)
        yr_range = f3.slider("Year Window", 1998, 2015, (2010, 2015))
        metric_choice = f4.selectbox(
            "Map Metric",
            ["Mean Yield (t/ha)", "Seasonal Rainfall (mm)", "Surface Soil Wetness", "Peak Max Temp (°C)"],
        )

        sub = df_panel[(df_panel["Crop_Year"] >= yr_range[0]) & (df_panel["Crop_Year"] <= yr_range[1])].copy()
        if map_crop != "All Crops":
            sub = sub[sub["Crop"] == map_crop]
        if map_season != "All Seasons":
            sub = sub[sub["Season"] == map_season]

        metric_col_map = {
            "Mean Yield (t/ha)": "Yield_t_ha",
            "Seasonal Rainfall (mm)": "Seasonal_Rainfall_mm",
            "Surface Soil Wetness": "Soil_Wetness_Top",
            "Peak Max Temp (°C)": "Temp_Max_C",
        }
        mcol = metric_col_map[metric_choice]

        # Harmonize state names slightly to match GeoJSON ST_NM
        geo_alias = {
            "Andaman and Nicobar Islands": "Andaman & Nicobar Island",
            "Arunachal Pradesh": "Arunanchal Pradesh",
            "Dadra and Nagar Haveli": "Dadra and Nagar Haveli",
            "Jammu and Kashmir": "Jammu & Kashmir",
            "Odisha": "Odisha",
            "Telangana": "Telangana",
            "Uttarakhand": "Uttarakhand",
        }
        sub["Geo_State"] = sub["State_Name"].map(lambda s: geo_alias.get(s, s))
        state_agg = (
            sub.groupby("Geo_State", as_index=False)
            .agg(
                Value=(mcol, "mean"),
                Records=("Yield_t_ha", "count"),
                Total_Area_ha=("Area", "sum"),
                Mean_Rain=("Seasonal_Rainfall_mm", "mean"),
            )
        )

        g1, g2 = st.columns(2)
        with g1:
            fig_choro = px.choropleth(
                state_agg,
                geojson=geojson,
                featureidkey="properties.ST_NM",
                locations="Geo_State",
                color="Value",
                hover_data={"Records": True, "Total_Area_ha": ":,.0f", "Mean_Rain": ":.1f"},
                color_continuous_scale="Viridis",
                title=f"State {metric_choice} ({map_crop})",
            )
            fig_choro.update_geos(
                lataxis_range=[6.5, 37.5],
                lonaxis_range=[67.5, 98.0],
                visible=False,
                bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(style_fig(fig_choro, height=490, bottom_legend=False, is_geo=True), width="stretch")

        with g2:
            dist_agg = (
                sub.groupby(["State_Name", "District_Name"], as_index=False)
                .agg(
                    Latitude=("Latitude", "first"),
                    Longitude=("Longitude", "first"),
                    Value=(mcol, "mean"),
                    Total_Area=("Area", "mean"),
                    Rainfall=("Seasonal_Rainfall_mm", "mean"),
                )
            )
            fig_pts = px.scatter_geo(
                dist_agg,
                lat="Latitude",
                lon="Longitude",
                color="Value",
                size="Total_Area",
                size_max=16,
                hover_name="District_Name",
                hover_data={"State_Name": True, "Rainfall": ":.1f"},
                color_continuous_scale="Turbo",
                title=f"District Distribution ({len(dist_agg)} Districts)",
            )
            fig_pts.update_geos(
                lataxis_range=[6.5, 37.5],
                lonaxis_range=[67.5, 98.0],
                showcountries=True,
                countrycolor="#334155",
                bgcolor="rgba(0,0,0,0)",
                landcolor="#0f172a",
            )
            st.plotly_chart(style_fig(fig_pts, height=490, bottom_legend=False, is_geo=True), width="stretch")

        # Temporal Yield & Climate Trajectory
        yr_agg = (
            sub.groupby("Crop_Year", as_index=False)
            .agg(
                Mean_Yield=("Yield_t_ha", "mean"),
                Mean_Rain=("Seasonal_Rainfall_mm", "mean"),
                Mean_Temp=("Temp_Mean_C", "mean"),
            )
        )
        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(x=yr_agg["Crop_Year"], y=yr_agg["Mean_Yield"], name="Mean Yield (t/ha)", mode="lines+markers", line=dict(color="#10b981", width=3)))
        fig_ts.add_trace(go.Bar(x=yr_agg["Crop_Year"], y=yr_agg["Mean_Rain"], name="Seasonal Rainfall (mm)", yaxis="y2", opacity=0.32, marker_color="#38bdf8"))
        fig_ts.update_layout(
            title=f"Longitudinal Yield vs. NASA POWER Rainfall Trajectory ({map_crop})",
            yaxis=dict(title="Mean Yield (t/ha)"),
            yaxis2=dict(title="Rainfall (mm)", overlaying="y", side="right"),
        )
        st.plotly_chart(style_fig(fig_ts, height=370, bottom_legend=True), width="stretch")

    # =========================================================================
    # TAB 3: MODEL BENCHMARKS & PUBLISHED LITERATURE COMPARISON
    # =========================================================================
    with tab3:
        st.subheader("Head-to-Head Model Leaderboard (Strict Unseen Future Test: 2013–2015, N = 10,141)")
        st.dataframe(
            temporal_df[
                ["Model", "Category", "R2", "RMSE_t_ha", "MAE_t_ha", "FoodCrops_RMSE_t_ha", "Skill_vs_Persistence_pct", "Train_Time_s"]
            ].style.format(
                {
                    "R2": "{:.4f}",
                    "RMSE_t_ha": "{:.4f}",
                    "MAE_t_ha": "{:.4f}",
                    "FoodCrops_RMSE_t_ha": "{:.4f}",
                    "Skill_vs_Persistence_pct": "{:+.2f}%",
                    "Train_Time_s": "{:.2f}s",
                }
            ),
            hide_index=True,
            width="stretch",
        )

        b1, b2 = st.columns(2)
        with b1:
            t_rmse = temporal_df.sort_values("RMSE_t_ha", ascending=False)
            fig_rmse = px.bar(
                t_rmse,
                x="RMSE_t_ha",
                y="Model",
                color="Category",
                orientation="h",
                title="Test RMSE Comparison (Lower = Better, t/ha)",
                text=t_rmse["RMSE_t_ha"].map(lambda v: f"{v:.3f}"),
            )
            fig_rmse.update_traces(textposition="outside", cliponaxis=False)
            fig_rmse.update_layout(yaxis_title=None, xaxis_range=[0, float(t_rmse["RMSE_t_ha"].max()) * 1.16])
            st.plotly_chart(style_fig(fig_rmse, height=520, bottom_legend=True), width="stretch")

        with b2:
            t_mae = temporal_df.sort_values("MAE_t_ha", ascending=False)
            fig_mae = px.bar(
                t_mae,
                x="MAE_t_ha",
                y="Model",
                color="Category",
                orientation="h",
                title="Test MAE Comparison (Lower = Better, t/ha)",
                text=t_mae["MAE_t_ha"].map(lambda v: f"{v:.3f}"),
            )
            fig_mae.update_traces(textposition="outside", cliponaxis=False)
            fig_mae.update_layout(yaxis_title=None, xaxis_range=[0, float(t_mae["MAE_t_ha"].max()) * 1.16])
            st.plotly_chart(style_fig(fig_mae, height=520, bottom_legend=True), width="stretch")

        st.divider()
        st.subheader("Published Literature Benchmark & Methodological Audit")
        lit_rows = [
            {
                "Study / System": "Old Student Proposal (Rejected)",
                "Models": "Linear Reg., Random Forest, Sklearn GBR",
                "Dataset Scope": "ICRISAT (Rice & Wheat only, [Pending])",
                "Validation Protocol": "Planned temporal/state splits (Unexecuted)",
                "Key Gap Resolved by New Project": "Zero executed metrics; outdated 2001 algorithms; only 2 crops; no DL or conformal uncertainty.",
            },
            {
                "Study / System": "Yenkikar et al. (MethodsX, 2025) [DOI: 10.1016/j.mex.2025.103442]",
                "Models": "LSTM + RF + XGBoost + SHAP/LIME",
                "Dataset Scope": "India APY (246,091 rows, mixed units incl. Coconut)",
                "Validation Protocol": "Random train/test split + Mean Imputer",
                "Key Gap Resolved by New Project": f"Random split leaks future years (R²={summary['leakage_audit']['random_80_20_split']['R2']:.4f} vs strict temporal {summary['leakage_audit']['strict_temporal_split']['R2']:.4f}); our AgroFormer-Stack cuts MAE by {imp['mae_reduction_vs_yenkikar_hybrid_pct']:.1f}% under strict future holdout.",
            },
            {
                "Study / System": "Nikhil et al. (MDPI Computers, 2024) [DOI: 10.3390/computers13060137]",
                "Models": "Extra Trees (R²=0.9615), RF (0.9437), LGBM (0.9398)",
                "Dataset Scope": "South India regional compiled dataset",
                "Validation Protocol": "Standard cross-validation",
                "Key Gap Resolved by New Project": "No pan-India 33-state scale, no Tabular Transformer, no Mondrian conformal CI.",
            },
            {
                "Study / System": "Arai & Sanwal (MDPI Remote Sensing, 2026) [DOI: 10.3390/rs18183107]",
                "Models": "LR (R²=-10.67), GB (0.908), CatBoost (0.969), RF (0.982)",
                "Dataset Scope": "India states + MODIS NDVI (2000–2026)",
                "Validation Protocol": "Expanding-window walk-forward",
                "Key Gap Resolved by New Project": "State-level only (no 640-district granularity); no PyTorch DL or prescriptive crop-switching simulation.",
            },
            {
                "Study / System": "AgroFormer-Stack (This Project, 2026)",
                "Models": "CatBoost + LightGBM + XGBoost 3.x + FT-Transformer + TabGatedNet + Mondrian Conformal",
                "Dataset Scope": f"86,865 curated APY + NASA POWER rows (33 States, 640 Districts, 10 Crops)",
                "Validation Protocol": "Strict Future Holdout (2013–15) + 5-Fold State-Held-Out Spatial CV",
                "Key Gap Resolved by New Project": f"R²={agro_row['R2']:.4f}, RMSE={agro_row['RMSE_t_ha']:.3f} t/ha, {conf['picp_90_pct']:.1f}% Conformal Coverage, +{prod['crop_selection_gain_vs_observed_pct']:.1f}% crop-selection productivity gain.",
            },
        ]
        st.dataframe(pd.DataFrame(lit_rows), hide_index=True, width="stretch")

        c_sp, c_cr = st.columns(2)
        with c_sp:
            sp_s = spatial_df.sort_values("R2")
            fig_sp = px.bar(
                sp_s,
                x="R2",
                y="Model",
                orientation="h",
                color="R2",
                color_continuous_scale="Tealgrn",
                title="5-Fold State-Held-Out Spatial R² (Zero Lags)",
                text=sp_s["R2"].map(lambda v: f"{v:.4f}"),
            )
            fig_sp.update_traces(textposition="outside", cliponaxis=False)
            fig_sp.update_layout(coloraxis_showscale=False, yaxis_title=None, xaxis_range=[0, 0.96])
            st.plotly_chart(style_fig(fig_sp, height=410, bottom_legend=False), width="stretch")

        with c_cr:
            pc_s = per_crop_df.sort_values("RMSE_Gain_vs_Old_RF_pct")
            fig_pc = px.bar(
                pc_s,
                x="RMSE_Gain_vs_Old_RF_pct",
                y="Crop",
                orientation="h",
                color="Crop_Group",
                title="Per-Crop RMSE Gain vs. Old Paper RF (%)",
                text=pc_s["RMSE_Gain_vs_Old_RF_pct"].map(lambda v: f"{v:+.1f}%"),
            )
            fig_pc.update_traces(textposition="outside", cliponaxis=False)
            fig_pc.update_layout(
                yaxis_title=None,
                xaxis_range=[float(pc_s["RMSE_Gain_vs_Old_RF_pct"].min()) - 4.0, float(pc_s["RMSE_Gain_vs_Old_RF_pct"].max()) + 4.5],
            )
            st.plotly_chart(style_fig(fig_pc, height=410, bottom_legend=True), width="stretch")

    # =========================================================================
    # TAB 4: GLOBAL XAI (TREESHAP vs FT-TRANSFORMER) & PRODUCTIVITY GAIN
    # =========================================================================
    with tab4:
        x1, x2 = st.columns(2)
        with x1:
            sg_top = shap_global.head(15).iloc[::-1]
            fig_sg = px.bar(
                sg_top,
                x="Share_Pct",
                y="Feature",
                orientation="h",
                color="Share_Pct",
                color_continuous_scale="Emrld",
                title="Global TreeSHAP Driver Share (%)",
                text=sg_top["Share_Pct"].map(lambda v: f"{v:.1f}%"),
            )
            fig_sg.update_traces(textposition="outside", cliponaxis=False)
            fig_sg.update_layout(coloraxis_showscale=False, yaxis_title=None, xaxis_range=[0, float(sg_top["Share_Pct"].max()) * 1.18])
            st.plotly_chart(style_fig(fig_sg, height=460, bottom_legend=False), width="stretch")

        with x2:
            ft_top = ft_attn.head(15).iloc[::-1]
            fig_ft = px.bar(
                ft_top,
                x="Mean_CLS_Attention",
                y="Feature",
                orientation="h",
                color="Mean_CLS_Attention",
                color_continuous_scale="Blues",
                title="FT-Transformer [CLS] Self-Attention Weights",
                text=ft_top["Mean_CLS_Attention"].map(lambda v: f"{v:.3f}"),
            )
            fig_ft.update_traces(textposition="outside", cliponaxis=False)
            fig_ft.update_layout(coloraxis_showscale=False, yaxis_title=None, xaxis_range=[0, float(ft_top["Mean_CLS_Attention"].max()) * 1.18])
            st.plotly_chart(style_fig(fig_ft, height=460, bottom_legend=False), width="stretch")

        st.subheader("Empirical Productivity & Uncertainty Calibration Analysis")
        p1, p2 = st.columns(2)
        with p1:
            prod_comp = pd.DataFrame(
                [
                    {"Strategy": "Observed Mean", "Realized_Yield_t_ha": prod["observed_mean_t_ha"]},
                    {"Strategy": "Persistence-Guided", "Realized_Yield_t_ha": prod["persistence_guided_t_ha"]},
                    {"Strategy": "AgroFormer-Stack Guided", "Realized_Yield_t_ha": prod["agroformer_guided_t_ha"]},
                ]
            )
            fig_pr = px.bar(
                prod_comp,
                x="Strategy",
                y="Realized_Yield_t_ha",
                color="Strategy",
                title=f"Multi-Crop Allocation Yield ({prod['multi_crop_district_seasons']:,} District-Seasons)",
                text=prod_comp["Realized_Yield_t_ha"].map(lambda v: f"{v:.3f} t/ha"),
            )
            fig_pr.update_traces(textposition="outside", cliponaxis=False)
            fig_pr.update_layout(showlegend=False, xaxis_title=None, yaxis_range=[0, float(prod_comp["Realized_Yield_t_ha"].max()) * 1.20])
            st.plotly_chart(style_fig(fig_pr, height=400, bottom_legend=False), width="stretch")

        with p2:
            fig_cov = px.bar(
                per_crop_df,
                x="Crop",
                y="Conformal_PICP_90_pct",
                color="Crop_Group",
                title="Mondrian Conformal 90% Coverage (Dashed = 90% Target)",
                text=per_crop_df["Conformal_PICP_90_pct"].map(lambda v: f"{v:.1f}%"),
            )
            fig_cov.add_hline(y=90.0, line_dash="dash", line_color="#f59e0b")
            fig_cov.update_traces(textposition="outside", cliponaxis=False)
            fig_cov.update_yaxes(range=[74, 106])
            fig_cov.update_xaxes(title=None, tickangle=-28)
            fig_cov_styled = style_fig(fig_cov, height=440, bottom_legend=True)
            fig_cov_styled.update_layout(margin=dict(t=52, b=115, l=12, r=28), legend=dict(y=-0.38))
            st.plotly_chart(fig_cov_styled, width="stretch")

        st.markdown("#### Interactive SHAP Stress Dependence Explorer")
        dep_feat = st.selectbox(
            "Select Agro-Climatic Driver",
            ["Seasonal_Rainfall_mm", "Soil_Wetness_Top", "Temp_Max_C", "Yield_Lag1"],
        )
        fig_dep = px.scatter(
            shap_details,
            x=dep_feat,
            y=f"SHAP_{dep_feat}",
            color="Crop_Group",
            opacity=0.65,
            hover_data=["State_Name", "District_Name", "Crop", "Crop_Year", "Yield_t_ha"],
            title=f"Test-Set SHAP Dependence: {dep_feat} vs. Crop-Normalized Yield Deviation",
            labels={f"SHAP_{dep_feat}": f"SHAP Attribution (Z_delta)"},
        )
        fig_dep.add_hline(y=0.0, line_dash="dot", line_color="#94a3b8")
        st.plotly_chart(style_fig(fig_dep, height=400, bottom_legend=True), width="stretch")


if __name__ == "__main__":
    main()
