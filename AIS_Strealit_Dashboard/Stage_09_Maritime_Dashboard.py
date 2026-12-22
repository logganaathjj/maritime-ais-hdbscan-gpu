from pathlib import Path
import time

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib

from pyproj import CRS, Transformer
from hdbscan.prediction import approximate_predict


# ============================================================
# 1. DASHBOARD CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Maritime AIS Discovery",
    page_icon="⚓",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

TABLE_DIR = BASE_DIR.parent / "Results_and_Visualization" / "Tables"
MODEL_DIR = BASE_DIR / "06_Trained_Models"

VALIDATION_FILE = (
    BASE_DIR
    / "05_Benchmarking"
    / "02_Temporal_Validation"
    / "Temporal_Validation_Predictions.parquet"
)

VESSEL_FILE = (
    BASE_DIR
    / "05_Benchmarking"
    / "03_Anomaly_Investigation"
    / "Selected_Vessel_Full_Predictions.parquet"
)

PAGES = [
    "Overview & Pipeline",
    "Interactive Maritime Map",
    "Traffic Corridor Discovery",
    "Models & Benchmarks",
    "Live Inference",
    "Vessel Investigation Profile",
    "Vessel Playback Simulation",
]

COLORS = {
    "Both_Models_Noise": "#D1495B",
    "Behavioural_Only_Noise": "#E9A23B",
    "Spatial_Only_Noise": "#548BCB",
    "Both_Models_Assigned": "#149C95",
    "Candidate Corridor": "#149C95",
    "Other Observations": "#A4B1BF"
}

st.markdown("""
<style>
[data-testid="stSidebar"] {
    background-color: #102B40;
}
[data-testid="stSidebar"] * {
    color: #FFFFFF;
}
[data-testid="stMetric"] {
    border: 1px solid #D5DEE7;
    padding: 15px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 2. NAVIGATION & CROSS-PAGE STATE HELPERS
# ============================================================

if "nav_page" not in st.session_state or st.session_state["nav_page"] not in PAGES:
    st.session_state["nav_page"] = PAGES[0]

if "shared_mmsi" not in st.session_state:
    st.session_state["shared_mmsi"] = None

if "prefill_obs" not in st.session_state:
    st.session_state["prefill_obs"] = None

if "prefill_counter" not in st.session_state:
    st.session_state["prefill_counter"] = 0


def navigate_to(target_page):
    st.session_state["nav_page"] = target_page


def sync_mmsi(source_key):
    st.session_state["shared_mmsi"] = st.session_state[source_key]


def ensure_mmsi_widget_state(widget_key, mmsi_list):
    if st.session_state.get("shared_mmsi") not in mmsi_list:
        st.session_state["shared_mmsi"] = mmsi_list[0]
    st.session_state[widget_key] = st.session_state["shared_mmsi"]


def jump_to_playback(mmsi):
    st.session_state["shared_mmsi"] = mmsi
    st.session_state["playback_mmsi_select"] = mmsi
    st.session_state["nav_page"] = "Vessel Playback Simulation"


def jump_to_inference(obs_dict):
    st.session_state["prefill_obs"] = obs_dict
    st.session_state["prefill_counter"] += 1
    st.session_state["nav_page"] = "Live Inference"


def clear_prefill():
    st.session_state["prefill_obs"] = None
    st.session_state["prefill_counter"] += 1


def render_page_footer(current_page):
    idx = PAGES.index(current_page)
    st.divider()
    left, _, right = st.columns([2, 3, 2])
    with left:
        if idx > 0:
            prev_page = PAGES[idx - 1]
            st.button(
                f"← {prev_page}",
                key=f"prev_btn_{idx}",
                on_click=navigate_to,
                args=(prev_page,),
                use_container_width=True,
            )
    with right:
        if idx < len(PAGES) - 1:
            next_page = PAGES[idx + 1]
            st.button(
                f"{next_page} →",
                key=f"next_btn_{idx}",
                type="primary",
                on_click=navigate_to,
                args=(next_page,),
                use_container_width=True,
            )


# ============================================================
# 3. CACHED DATA AND MODELS
# ============================================================

@st.cache_data
def load_validation():
    return pd.read_parquet(VALIDATION_FILE)


@st.cache_data
def load_table(filename):
    return pd.read_csv(TABLE_DIR / filename)


@st.cache_data
def load_vessel_cases():
    return pd.read_parquet(VESSEL_FILE)


@st.cache_data
def load_gpu_benchmarks():
    """Load Stage 7B & 7C CSVs if present in Tables/, else use verified RTX 2070 results."""

    comp_file = TABLE_DIR / "40_CPU_GPU_HDBSCAN_Comparison.csv"
    scale_file = TABLE_DIR / "39_GPU_HDBSCAN_Scalability_Summary.csv"

    if comp_file.exists():
        comp_df = pd.read_csv(comp_file)
    else:
        comp_df = pd.DataFrame([
            {
                "Records": 10000, "CPU_Completed_Runs": 3, "GPU_Completed_Runs": 3,
                "Comparison_Status": "Completed",
                "CPU_Median_Fit_Seconds": 0.365897, "GPU_Median_Fit_Seconds": 0.501084,
                "GPU_Median_Fit_And_Transfers_Seconds": 0.511180,
                "Fit_Speedup_CPU_over_GPU": 0.730211, "Fit_And_Transfers_Speedup": 0.715789,
                "CPU_Noise_Percentage": 0.960, "GPU_Noise_Percentage": 2.680,
                "GPU_Minus_CPU_Noise_PP": 1.720, "ARI_All": 0.876144,
                "ARI_Joint_Clustered": 1.000000, "Clustered_Jaccard": 0.982633,
                "Joint_Clustered_Records": 9732,
            },
            {
                "Records": 25000, "CPU_Completed_Runs": 3, "GPU_Completed_Runs": 3,
                "Comparison_Status": "Completed",
                "CPU_Median_Fit_Seconds": 1.037841, "GPU_Median_Fit_Seconds": 0.705714,
                "GPU_Median_Fit_And_Transfers_Seconds": 0.716042,
                "Fit_Speedup_CPU_over_GPU": 1.470625, "Fit_And_Transfers_Speedup": 1.449414,
                "CPU_Noise_Percentage": 49.212, "GPU_Noise_Percentage": 50.148,
                "GPU_Minus_CPU_Noise_PP": 0.936, "ARI_All": 0.899655,
                "ARI_Joint_Clustered": 0.914485, "Clustered_Jaccard": 0.928708,
                "Joint_Clustered_Records": 12115,
            },
            {
                "Records": 50000, "CPU_Completed_Runs": 3, "GPU_Completed_Runs": 3,
                "Comparison_Status": "Completed",
                "CPU_Median_Fit_Seconds": 2.261888, "GPU_Median_Fit_Seconds": 0.893650,
                "GPU_Median_Fit_And_Transfers_Seconds": 0.903563,
                "Fit_Speedup_CPU_over_GPU": 2.531067, "Fit_And_Transfers_Speedup": 2.503298,
                "CPU_Noise_Percentage": 45.532, "GPU_Noise_Percentage": 44.304,
                "GPU_Minus_CPU_Noise_PP": -1.228, "ARI_All": 0.853357,
                "ARI_Joint_Clustered": 0.984315, "Clustered_Jaccard": 0.904831,
                "Joint_Clustered_Records": 26165,
            },
            {
                "Records": 100000, "CPU_Completed_Runs": 3, "GPU_Completed_Runs": 3,
                "Comparison_Status": "Completed",
                "CPU_Median_Fit_Seconds": 11.692696, "GPU_Median_Fit_Seconds": 2.173033,
                "GPU_Median_Fit_And_Transfers_Seconds": 2.184920,
                "Fit_Speedup_CPU_over_GPU": 5.380819, "Fit_And_Transfers_Speedup": 5.351544,
                "CPU_Noise_Percentage": 40.827, "GPU_Noise_Percentage": 38.051,
                "GPU_Minus_CPU_Noise_PP": -2.776, "ARI_All": 0.793478,
                "ARI_Joint_Clustered": 0.959165, "Clustered_Jaccard": 0.886753,
                "Joint_Clustered_Records": 56926,
            },
        ])

    if scale_file.exists():
        scale_df = pd.read_csv(scale_file)
    else:
        scale_df = pd.DataFrame([
            {
                "Model": "GPU_HDBSCAN", "Records": 250000, "Completed_Runs": 3,
                "Median_Training_Time_Seconds": 8.482085, "Median_Peak_RSS_MiB": 903.027344,
                "Median_Training_Throughput": 29473.885990,
                "Median_Fit_And_Transfers_Seconds": 8.508022,
                "Median_Host_to_Device_Seconds": 0.016572,
                "Median_Device_to_Host_Seconds": 0.000933,
                "Median_GPU_Device_Used_VRAM_Peak_MiB": 712.679688,
                "Median_GPU_Device_Used_VRAM_Increase_MiB": 426.0,
                "Clusters": 1150, "Noise_Percentage": 34.3676, "Silhouette": 0.139986,
            },
            {
                "Model": "GPU_HDBSCAN", "Records": 500000, "Completed_Runs": 3,
                "Median_Training_Time_Seconds": 42.870506, "Median_Peak_RSS_MiB": 940.195312,
                "Median_Training_Throughput": 11663.029971,
                "Median_Fit_And_Transfers_Seconds": 42.900731,
                "Median_Host_to_Device_Seconds": 0.028965,
                "Median_Device_to_Host_Seconds": 0.001450,
                "Median_GPU_Device_Used_VRAM_Peak_MiB": 754.679688,
                "Median_GPU_Device_Used_VRAM_Increase_MiB": 464.0,
                "Clusters": 2333, "Noise_Percentage": 27.7142, "Silhouette": 0.065719,
            },
            {
                "Model": "GPU_HDBSCAN", "Records": 1000000, "Completed_Runs": 3,
                "Median_Training_Time_Seconds": 223.842517, "Median_Peak_RSS_MiB": 1024.359375,
                "Median_Training_Throughput": 4467.426543,
                "Median_Fit_And_Transfers_Seconds": 223.897331,
                "Median_Host_to_Device_Seconds": 0.050990,
                "Median_Device_to_Host_Seconds": 0.003825,
                "Median_GPU_Device_Used_VRAM_Peak_MiB": 1180.679688,
                "Median_GPU_Device_Used_VRAM_Increase_MiB": 880.0,
                "Clusters": 4901, "Noise_Percentage": 22.3165, "Silhouette": 0.083011,
            },
        ])

    return comp_df, scale_df


@st.cache_resource
def load_models():
    spatial = joblib.load(MODEL_DIR / "T03_Spatial.joblib")
    behaviour = joblib.load(MODEL_DIR / "W09_Spatio_Behavioural.joblib")
    return spatial, behaviour


@st.cache_resource
def load_projection():
    projection = CRS.from_proj4(
        "+proj=aeqd +lat_0=56 +lon_0=10.5 "
        "+datum=WGS84 +units=m +no_defs"
    )
    return Transformer.from_crs("EPSG:4326", projection, always_xy=True)


# ============================================================
# 4. FEATURE TRANSFORMATION & PLOT HELPERS
# ============================================================

def transform_input(latitude, longitude, sog, cog):
    transformer = load_projection()
    east_m, north_m = transformer.transform(longitude, latitude)
    east_km = east_m / 1000
    north_km = north_m / 1000
    x_scaled = east_km / 25
    y_scaled = north_km / 25
    radians = np.deg2rad(cog)

    spatial_features = np.array([[x_scaled, y_scaled]], dtype=np.float64)
    behaviour_features = np.array(
        [[
            x_scaled, y_scaled, sog / 10,
            0.25 * np.sin(radians),
            0.25 * np.cos(radians)
        ]],
        dtype=np.float64
    )
    return spatial_features, behaviour_features, east_km, north_km


def find_timestamp_col(df):
    for candidate in ["Timestamp", "timestamp", "BaseDateTime", "UTC", "DateTime", "datetime", "Time"]:
        if candidate in df.columns:
            return candidate
    for col in df.columns:
        if "time" in col.lower() or "date" in col.lower():
            return col
    return None


def movement_map(data, color_column, title):
    if len(data) > 30000:
        data = data.sample(30000, random_state=42)

    fig = px.scatter(
        data,
        x="East_km",
        y="North_km",
        color=color_column,
        color_discrete_map=COLORS,
        hover_data=["MMSI", "Latitude", "Longitude", "SOG", "COG"],
        render_mode="webgl",
        title=title,
        labels={
            "East_km": "East displacement (km)",
            "North_km": "North displacement (km)"
        }
    )
    fig.update_traces(marker=dict(size=4, opacity=0.65))
    fig.update_layout(
        height=620,
        template="plotly_white",
        legend_title="Category",
        margin=dict(l=30, r=30, t=60, b=45)
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


# ============================================================
# 5. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("⚓ Maritime AIS")
st.sidebar.caption("Traffic corridor discovery and vessel movement investigation")

page = st.sidebar.radio("Navigation", PAGES, key="nav_page")

st.sidebar.divider()
st.sidebar.write("**Study period**")
st.sidebar.write("17–18 December 2026")
st.sidebar.write("**Processing mode**")
st.sidebar.write("Local CPU + RTX 2070 GPU (WSL2)")


# ============================================================
# 6. OVERVIEW & PIPELINE (MERGED)
# ============================================================

if page == "Overview & Pipeline":

    st.title("Maritime AIS Discovery")
    st.markdown(
        "Scalable Maritime Traffic Corridor Discovery & Anomalous Vessel Isolation "
        "on High-Volume AIS Telemetry"
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Raw AIS observations", "35,332,909")
    col2.metric("Model-ready observations", "9,407,994")
    col3.metric("Candidate corridors", "198")
    col4.metric("Validation vessels", "1,378")

    st.info(
        "Noise observations indicate a lack of assignment to learned clusters. "
        "They do not establish suspicious or illegal activity—only candidates for human review."
    )

    left_col, right_col = st.columns([1.15, 1])

    with left_col:
        # Keep the funnel strictly in observation units so every stage scales visibly
        funnel_df = pd.DataFrame({
            "Stage": [
                "Raw AIS Observations",
                "Model-Ready After Screening",
                "GPU Benchmark Matrix (W09)",
            ],
            "Count": [35332909, 9407994, 1000000]
        })
        fig_funnel = go.Figure(go.Funnel(
            y=funnel_df["Stage"],
            x=funnel_df["Count"],
            textinfo="value+percent initial",
            marker=dict(color=["#102B40", "#153C59", "#149C95"])
        ))
        fig_funnel.update_layout(
            title="Observation Reduction Funnel (Stages 1–5B)",
            height=400,
            template="plotly_white"
        )
        st.plotly_chart(fig_funnel, use_container_width=True)

    with right_col:
        noise = load_validation()["Review_Category"].value_counts().reset_index()
        noise.columns = ["Category", "Observations"]

        fig_donut = px.pie(
            noise,
            names="Category",
            values="Observations",
            color="Category",
            color_discrete_map=COLORS,
            hole=0.45,
            title="Joint Noise Screening Results (Next-Day Validation)"
        )
        fig_donut.update_layout(height=400, template="plotly_white")
        st.plotly_chart(fig_donut, use_container_width=True)

    st.subheader("Complete Pipeline Stage Status")
    stages = [
        ("1–2", "Project setup, data acquisition & audit", "Completed", "35,332,909 raw AIS rows ingested"),
        ("3", "Data preprocessing & quality screening", "Completed", "Filtered to 9,407,994 valid observations"),
        ("4", "Exploratory Data Analysis", "Completed", "Spatial, speed, and heading distributions"),
        ("5A", "Feature engineering", "Completed", "AEQD projection + W09 spatio-behavioural scaling"),
        ("5B", "Experimental sampling", "Completed", "1,000,000-row float32 matrix built"),
        ("6A–6D", "HDBSCAN development & model confirmation", "Completed", "T03 Spatial & W09 models saved"),
        ("7A", "CPU comparative benchmark", "Completed", "Single-threaded CPU baseline completed"),
        ("7B", "GPU benchmark", "Completed", "RTX 2070 cuML scaled to 1,000,000 rows"),
        ("7C", "CPU–GPU performance comparison", "Completed", "5.38× peak speedup at 100k rows"),
        ("8A", "Temporal validation", "Completed", "Next-day generalization on 1,378 vessels"),
        ("8B", "Traffic corridor identification", "Completed", "198 candidate maritime corridors"),
        ("8C", "Anomalous vessel isolation", "Completed", "Joint noise screening & case rankings"),
        ("9", "Maritime AIS Dashboard", "Completed", "Interactive Streamlit demo deployed"),
    ]
    stage_df = pd.DataFrame(stages, columns=["Stage", "Process", "Status", "Key Output"])
    st.dataframe(stage_df, hide_index=True, use_container_width=True, height=495)

    render_page_footer(page)


# ============================================================
# 7. INTERACTIVE MARITIME MAP
# ============================================================

elif page == "Interactive Maritime Map":

    st.title("Interactive Maritime Map")
    st.caption("Geographic view of AIS validation observations using MapLibre tiles (no API key required).")

    data = load_validation()

    c1, c2, c3 = st.columns([2, 1, 1])
    available_cats = sorted(data["Review_Category"].dropna().unique().tolist())
    selected_cats = c1.multiselect(
        "Filter categories",
        available_cats,
        default=available_cats
    )
    map_style = c2.selectbox(
        "Basemap style",
        ["carto-positron", "open-street-map", "carto-darkmatter"]
    )
    max_points = c3.slider(
        "Max observations plotted",
        min_value=2000,
        max_value=50000,
        value=20000,
        step=2000
    )

    filtered = data[data["Review_Category"].isin(selected_cats)].copy()
    if filtered.empty:
        st.warning("Select at least one category to display observations.")
        st.stop()

    if len(filtered) > max_points:
        filtered = filtered.sample(max_points, random_state=42)

    center_lat = float(filtered["Latitude"].mean())
    center_lon = float(filtered["Longitude"].mean())

    fig = px.scatter_map(
        filtered,
        lat="Latitude",
        lon="Longitude",
        color="Review_Category",
        color_discrete_map=COLORS,
        hover_name="MMSI",
        hover_data={"SOG": ":.2f", "COG": ":.1f", "Latitude": ":.4f", "Longitude": ":.4f"},
        zoom=5.5,
        center={"lat": center_lat, "lon": center_lon},
        map_style=map_style,
        title=f"Geographic Distribution ({len(filtered):,} sampled observations)"
    )
    fig.update_traces(marker=dict(size=4, opacity=0.7))
    fig.update_layout(
        height=660,
        margin=dict(l=0, r=0, t=50, b=0),
        legend_title="Category"
    )
    st.plotly_chart(fig, use_container_width=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Displayed points", f"{len(filtered):,}")
    m2.metric("Unique vessels (sample)", f"{filtered['MMSI'].nunique():,}")
    m3.metric("Mean speed (knots)", f"{filtered['SOG'].mean():.2f}")

    render_page_footer(page)


# ============================================================
# 8. TRAFFIC CORRIDOR DISCOVERY
# ============================================================

elif page == "Traffic Corridor Discovery":

    st.title("Maritime Traffic Corridor Discovery")

    corridors = load_table("30_Candidate_Maritime_Corridors.csv")
    data = load_validation().copy()

    corridor_ids = set(corridors["Cluster_ID"])
    data["Corridor_Status"] = np.where(
        data["Spatial_Cluster"].isin(corridor_ids),
        "Candidate Corridor",
        "Other Observations"
    )
    candidate_mask = data["Spatial_Cluster"].isin(corridor_ids)

    col1, col2, col3 = st.columns(3)
    col1.metric("Candidate corridors", len(corridors))
    col2.metric("Validation corridor observations", f"{candidate_mask.sum():,}")
    col3.metric("Corridor coverage", f"{100 * candidate_mask.mean():.2f}%")

    options = ["All corridors"] + corridors["Cluster_ID"].astype(int).tolist()
    selected = st.selectbox("Select corridor", options)

    if selected == "All corridors":
        selected_data = data
        selected_corridors = corridors
    else:
        selected_data = data[data["Spatial_Cluster"] == selected]
        selected_corridors = corridors[corridors["Cluster_ID"] == selected]

    fig = movement_map(
        selected_data,
        "Corridor_Status",
        "Candidate Maritime Traffic Corridors"
    )

    line_x, line_y = [], []
    for _, corridor in selected_corridors.iterrows():
        line_x.extend([corridor["Start_East_km"], corridor["End_East_km"], None])
        line_y.extend([corridor["Start_North_km"], corridor["End_North_km"], None])

    fig.add_trace(
        go.Scatter(
            x=line_x,
            y=line_y,
            mode="lines",
            name="Estimated cluster axis",
            line=dict(color="#153C59", width=2)
        )
    )
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Projected AIS observation map. Up to 30,000 observations displayed. "
        "Lines represent estimated cluster axes, not official navigation routes."
    )

    st.subheader("Corridor profiles")
    st.dataframe(
        selected_corridors[[
            "Corridor_Rank", "Cluster_ID", "Development_Unique_MMSI",
            "Validation_Unique_MMSI", "Length_km", "Width_km",
            "Elongation_Ratio", "Axial_Concentration"
        ]].round(3),
        hide_index=True,
        use_container_width=True
    )

    render_page_footer(page)


# ============================================================
# 9. MODELS & BENCHMARKS (MERGED: COMPARISON + STAGES 7A/7C/7B)
# ============================================================

elif page == "Models & Benchmarks":

    st.title("Models & Benchmarks")
    st.caption(
        "Next-day model validation (T03 Spatial vs. W09 Spatio-Behavioural) and compute scaling "
        "(Stages 7A, 7C, and 7B · NVIDIA GeForce RTX 2070, 8 GB VRAM via WSL2 Ubuntu | RAPIDS cuML)"
    )

    tab_val, tab_cpu, tab_compare, tab_gpu = st.tabs([
        "T03 vs. W09 (Validation)",
        "Stage 7A: CPU Baselines",
        "Stage 7C: CPU vs. GPU",
        "Stage 7B: GPU Scale (250k–1M)"
    ])

    # --- Tab 1: T03 Spatial vs. W09 Spatio-Behavioural ---
    with tab_val:
        temporal = load_table("27_Temporal_Validation_Summary.csv")
        st.dataframe(temporal.round(3), hide_index=True, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_cov = px.bar(
                temporal,
                x="Configuration",
                y=["Validation_Coverage_Percentage", "Validation_Noise_Percentage"],
                barmode="group",
                title="Coverage vs. Noise Percentage by Configuration",
                labels={"value": "Percentage (%)", "variable": "Metric"}
            )
            fig_cov.update_layout(template="plotly_white")
            st.plotly_chart(fig_cov, use_container_width=True)

        with c2:
            fig_thr = px.bar(
                temporal,
                x="Configuration",
                y="Inference_Throughput_Records_Per_Second",
                color="Configuration",
                title="Inference Throughput (records / second)",
                text_auto=".0f"
            )
            fig_thr.update_layout(template="plotly_white", showlegend=False)
            st.plotly_chart(fig_thr, use_container_width=True)

    # --- Tab 2: Stage 7A CPU Comparative Benchmark ---
    with tab_cpu:
        benchmark = load_table("26_CPU_Comparative_Benchmark_Summary.csv")
        runtime_fig = px.line(
            benchmark.sort_values("Records"),
            x="Records", y="Median_Training_Time_Seconds",
            color="Model", markers=True,
            title="CPU Training Time Comparison"
        )
        runtime_fig.update_layout(template="plotly_white")

        memory_fig = px.line(
            benchmark.sort_values("Records"),
            x="Records", y="Median_Peak_RSS_MiB",
            color="Model", markers=True,
            title="CPU Peak Memory Comparison"
        )
        memory_fig.update_layout(template="plotly_white")

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(runtime_fig, use_container_width=True)
        with col2:
            st.plotly_chart(memory_fig, use_container_width=True)

        st.subheader("CPU benchmark results")
        st.dataframe(benchmark.round(4), hide_index=True, use_container_width=True)

    # --- Tab 3: Stage 7C Matched CPU vs. GPU Comparison ---
    with tab_compare:
        comp_df, _ = load_gpu_benchmarks()
        row_100k = comp_df[comp_df["Records"] == 100000].iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Peak speedup (100k)", f"{row_100k['Fit_Speedup_CPU_over_GPU']:.2f}×")
        k2.metric("100k GPU fit time", f"{row_100k['GPU_Median_Fit_Seconds']:.2f} s")
        k3.metric("100k CPU fit time", f"{row_100k['CPU_Median_Fit_Seconds']:.2f} s")
        k4.metric("100k ARI (Joint Clustered)", f"{row_100k['ARI_Joint_Clustered']:.3f}")

        time_melt = comp_df.melt(
            id_vars="Records",
            value_vars=["CPU_Median_Fit_Seconds", "GPU_Median_Fit_Seconds"],
            var_name="Device",
            value_name="Median Fit Time (s)"
        )
        time_melt["Device"] = time_melt["Device"].replace({
            "CPU_Median_Fit_Seconds": "CPU (1 thread)",
            "GPU_Median_Fit_Seconds": "GPU (RTX 2070 cuML)"
        })

        fig_time = px.line(
            time_melt, x="Records", y="Median Fit Time (s)",
            color="Device", markers=True,
            title="Matched CPU vs. GPU Fit Time (10k–100k)"
        )
        fig_time.update_layout(template="plotly_white")

        fig_speedup = px.bar(
            comp_df,
            x=comp_df["Records"].map(lambda x: f"{int(x):,}"),
            y="Fit_Speedup_CPU_over_GPU",
            text=comp_df["Fit_Speedup_CPU_over_GPU"].map(lambda x: f"{x:.2f}×"),
            labels={"x": "Records", "Fit_Speedup_CPU_over_GPU": "Speedup (CPU / GPU)"},
            title="GPU Speedup Factor Over Single-Threaded CPU"
        )
        fig_speedup.add_hline(y=1.0, line_dash="dash", line_color="#D1495B", annotation_text="Break-even (1.0×)")
        fig_speedup.update_traces(textposition="outside", marker_color="#149C95")
        fig_speedup.update_layout(template="plotly_white")

        r1c1, r1c2 = st.columns(2)
        with r1c1:
            st.plotly_chart(fig_time, use_container_width=True)
        with r1c2:
            st.plotly_chart(fig_speedup, use_container_width=True)

        fig_ari = px.line(
            comp_df,
            x="Records",
            y=["ARI_All", "ARI_Joint_Clustered", "Clustered_Jaccard"],
            markers=True,
            title="CPU vs. GPU Clustering Agreement",
            labels={"value": "Score", "variable": "Metric"}
        )
        fig_ari.update_yaxes(range=[0.7, 1.05])
        fig_ari.update_layout(template="plotly_white")

        noise_melt = comp_df.melt(
            id_vars="Records",
            value_vars=["CPU_Noise_Percentage", "GPU_Noise_Percentage"],
            var_name="Device",
            value_name="Noise (%)"
        )
        noise_melt["Device"] = noise_melt["Device"].replace({
            "CPU_Noise_Percentage": "CPU HDBSCAN",
            "GPU_Noise_Percentage": "GPU cuML HDBSCAN"
        })
        fig_noise = px.bar(
            noise_melt,
            x=noise_melt["Records"].map(lambda x: f"{int(x):,}"),
            y="Noise (%)",
            color="Device",
            barmode="group",
            title="Noise Percentage Comparison (CPU vs. GPU)",
            labels={"x": "Records"}
        )
        fig_noise.update_layout(template="plotly_white")

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            st.plotly_chart(fig_ari, use_container_width=True)
        with r2c2:
            st.plotly_chart(fig_noise, use_container_width=True)

        st.subheader("Stage 7C comparison table")
        st.dataframe(comp_df.round(4), hide_index=True, use_container_width=True)

    # --- Tab 4: Stage 7B GPU-Only Scalability ---
    with tab_gpu:
        _, scale_df = load_gpu_benchmarks()
        row_1m = scale_df[scale_df["Records"] == 1000000].iloc[0]

        g1, g2, g3, g4 = st.columns(4)
        g1.metric("1M GPU fit time", f"{row_1m['Median_Training_Time_Seconds']:.1f} s")
        g2.metric("1M throughput", f"{row_1m['Median_Training_Throughput']:,.0f} rows/s")
        g3.metric("1M peak VRAM", f"{row_1m['Median_GPU_Device_Used_VRAM_Peak_MiB']:.0f} MiB")
        g4.metric("1M clusters found", f"{int(row_1m['Clusters']):,}")

        fig_scale = px.line(
            scale_df, x="Records", y="Median_Training_Time_Seconds",
            markers=True,
            text=scale_df["Median_Training_Time_Seconds"].map(lambda x: f"{x:.1f}s"),
            title="GPU HDBSCAN Fit Time Scaling (250k–1M)",
            labels={"Median_Training_Time_Seconds": "Median Fit Time (s)"}
        )
        fig_scale.update_traces(textposition="top center", line_color="#149C95")
        fig_scale.update_layout(template="plotly_white")

        fig_vram = go.Figure()
        fig_vram.add_trace(go.Bar(
            name="Peak Used VRAM (MiB)",
            x=scale_df["Records"].map(lambda x: f"{int(x):,}"),
            y=scale_df["Median_GPU_Device_Used_VRAM_Peak_MiB"],
            text=scale_df["Median_GPU_Device_Used_VRAM_Peak_MiB"].map(lambda x: f"{x:.0f} MiB"),
            textposition="outside", marker_color="#153C59"
        ))
        fig_vram.add_trace(go.Bar(
            name="VRAM Increase (MiB)",
            x=scale_df["Records"].map(lambda x: f"{int(x):,}"),
            y=scale_df["Median_GPU_Device_Used_VRAM_Increase_MiB"],
            text=scale_df["Median_GPU_Device_Used_VRAM_Increase_MiB"].map(lambda x: f"{x:.0f} MiB"),
            textposition="outside", marker_color="#548BCB"
        ))
        fig_vram.update_layout(
            barmode="group",
            title="GPU VRAM Usage (8,192 MiB Total)",
            xaxis_title="Records",
            yaxis_title="Memory (MiB)",
            template="plotly_white"
        )

        s1, s2 = st.columns(2)
        with s1:
            st.plotly_chart(fig_scale, use_container_width=True)
        with s2:
            st.plotly_chart(fig_vram, use_container_width=True)

        st.subheader("Stage 7B GPU scalability table")
        st.dataframe(scale_df.round(4), hide_index=True, use_container_width=True)

    render_page_footer(page)


# ============================================================
# 10. LIVE INFERENCE
# ============================================================

elif page == "Live Inference":

    st.title("Live Vessel Observation Inference")

    spatial_model, behaviour_model = load_models()
    data = load_validation()

    st.write("Select a recorded reference observation or modify its parameters to test both models.")

    scenario = st.selectbox(
        "Reference observation",
        ["Both_Models_Assigned", "Both_Models_Noise", "Spatial_Only_Noise", "Behavioural_Only_Noise"],
        on_change=clear_prefill,
    )

    reference = data[data["Review_Category"] == scenario].iloc[0]

    test_spatial, test_behaviour, _, _ = transform_input(
        float(reference["Latitude"]),
        float(reference["Longitude"]),
        float(reference["SOG"]),
        float(reference["COG"])
    )

    expected_spatial = reference[["X_scaled", "Y_scaled"]].to_numpy(dtype=float)
    expected_behaviour = reference[
        ["X_scaled", "Y_scaled", "SOG_scaled", "COG_sin_scaled", "COG_cos_scaled"]
    ].to_numpy(dtype=float)
    expected_behaviour[2:] *= 0.5

    compatible = (
        np.allclose(test_spatial[0], expected_spatial, atol=1e-4)
        and np.allclose(test_behaviour[0], expected_behaviour, atol=1e-4)
    )

    if not compatible:
        st.error("Feature transformation mismatch. Check Stage 5A and W09 configuration.")
        st.stop()

    prefill = st.session_state.get("prefill_obs")
    if prefill is not None:
        st.info(
            f"Loaded observation from **MMSI {prefill['MMSI']}** ({prefill['Category']}). "
            "Click **Run Live Inference** below, or change the reference dropdown to reset."
        )
        init_lat = float(prefill["Latitude"])
        init_lon = float(prefill["Longitude"])
        init_sog = float(prefill["SOG"])
        init_cog = float(prefill["COG"]) % 360.0
    else:
        st.success("Feature transformation verification passed.")
        init_lat = float(reference["Latitude"])
        init_lon = float(reference["Longitude"])
        init_sog = float(reference["SOG"])
        init_cog = float(reference["COG"]) % 360.0

    key_suffix = f"{scenario}_{st.session_state['prefill_counter']}"

    with st.form("inference_form"):
        col1, col2 = st.columns(2)
        latitude = col1.number_input("Latitude (°N)", min_value=53.0, max_value=59.0, value=init_lat, format="%.6f", key=f"lat_{key_suffix}")
        longitude = col2.number_input("Longitude (°E)", min_value=3.0, max_value=18.0, value=init_lon, format="%.6f", key=f"lon_{key_suffix}")
        sog = col1.number_input("Speed over ground (knots)", min_value=0.5, max_value=102.2, value=init_sog, format="%.2f", key=f"sog_{key_suffix}")
        cog = col2.number_input("Course over ground (degrees)", min_value=0.0, max_value=360.0, value=init_cog, format="%.2f", key=f"cog_{key_suffix}")
        submitted = st.form_submit_button("Run Live Inference", type="primary")

    if submitted:
        if not (53 <= latitude < 59 and 3 <= longitude < 18 and 0.5 <= sog < 102.2 and 0 <= cog < 360):
            st.error("Input is outside the model's preprocessing limits.")
            st.stop()

        X_spatial, X_behaviour, east_km, north_km = transform_input(latitude, longitude, sog, cog)

        start = time.perf_counter()
        spatial_label, spatial_strength = approximate_predict(spatial_model, X_spatial)
        behaviour_label, behaviour_strength = approximate_predict(behaviour_model, X_behaviour)
        elapsed_ms = (time.perf_counter() - start) * 1000

        spatial_label = int(spatial_label[0])
        behaviour_label = int(behaviour_label[0])
        spatial_noise = spatial_label == -1
        behaviour_noise = behaviour_label == -1

        col1, col2, col3 = st.columns(3)
        col1.metric("Spatial prediction", "Noise" if spatial_noise else f"Cluster {spatial_label}")
        col2.metric("Behavioural prediction", "Noise" if behaviour_noise else f"Cluster {behaviour_label}")
        col3.metric("Model inference time", f"{elapsed_ms:.2f} ms")

        st.write("**Spatial membership strength:**", round(float(spatial_strength[0]), 4))
        st.write("**Behavioural membership strength:**", round(float(behaviour_strength[0]), 4))

        if spatial_noise and behaviour_noise:
            st.warning("Both models returned noise. Prioritise for further review.")
        elif spatial_noise:
            st.warning("Spatial-only noise. Position does not fit the learned spatial clusters.")
        elif behaviour_noise:
            st.warning("Behavioural-only noise. The spatial model assigns a cluster, but the combined model does not.")
        else:
            st.success("Both models returned cluster assignments.")

        background = data.sample(min(20000, len(data)), random_state=42)
        fig = go.Figure()
        fig.add_trace(go.Scattergl(
            x=background["East_km"], y=background["North_km"],
            mode="markers", name="Recorded AIS observations",
            marker=dict(size=3, color="#7899AC", opacity=0.22)
        ))
        fig.add_trace(go.Scatter(
            x=[east_km], y=[north_km],
            mode="markers", name="Input observation",
            marker=dict(size=18, symbol="star", color="#D1495B")
        ))
        fig.update_layout(
            title="Input Position Relative to Historical AIS",
            height=580, template="plotly_white",
            xaxis_title="East displacement (km)",
            yaxis_title="North displacement (km)"
        )
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "This is on-demand inference using stored models, not a live AIS feed. "
            "Membership strength is not anomaly probability."
        )

    render_page_footer(page)


# ============================================================
# 11. VESSEL INVESTIGATION PROFILE
# ============================================================

elif page == "Vessel Investigation Profile":

    st.title("Vessel Investigation Profile")

    if not VESSEL_FILE.exists():
        st.warning("Complete Stage 8C before using this module.")
        st.stop()

    ranking = load_table("33_Vessel_Review_Ranking.csv")
    cases = load_table("37_Detailed_Vessel_Case_Analysis.csv")

    with st.expander("Top 20 Vessels in Review Ranking", expanded=False):
        st.dataframe(
            ranking[[
                "Review_Rank", "MMSI", "Dominant_Ship_Type", "Observations",
                "Both_Noise_Percentage", "Behavioural_Only_Noise_Percentage",
                "Both_Assigned_Percentage"
            ]].head(20).round(3),
            hide_index=True,
            use_container_width=True
        )

    mmsi_list = cases["MMSI"].tolist()
    ensure_mmsi_widget_state("profile_mmsi_select", mmsi_list)

    sel_col, btn1_col, btn2_col = st.columns([2, 1.1, 1.1])
    with sel_col:
        selected_mmsi = st.selectbox(
            "Select vessel MMSI",
            mmsi_list,
            key="profile_mmsi_select",
            on_change=sync_mmsi,
            args=("profile_mmsi_select",),
        )

    full = load_vessel_cases()
    vessel = full[full["MMSI"].astype(str) == str(selected_mmsi)].copy()

    if vessel.empty:
        st.warning("No matching vessel observations.")
        st.stop()

    valid_obs = vessel[
        (vessel["Latitude"] >= 53) & (vessel["Latitude"] < 59)
        & (vessel["Longitude"] >= 3) & (vessel["Longitude"] < 18)
        & (vessel["SOG"] >= 0.5) & (vessel["SOG"] < 102.2)
        & (vessel["COG"].notna())
    ]

    with btn1_col:
        st.write("")
        st.button(
            "▶ Replay on Map",
            key="btn_jump_playback",
            type="primary",
            on_click=jump_to_playback,
            args=(selected_mmsi,),
            use_container_width=True,
        )

    with btn2_col:
        st.write("")
        if not valid_obs.empty:
            sample_row = valid_obs.iloc[0]
            obs_payload = {
                "MMSI": selected_mmsi,
                "Latitude": float(sample_row["Latitude"]),
                "Longitude": float(sample_row["Longitude"]),
                "SOG": float(sample_row["SOG"]),
                "COG": float(sample_row["COG"]) % 360.0,
                "Category": str(sample_row["Review_Category"]),
            }
            st.button(
                "⚡ Score in Live Inference",
                key="btn_jump_inference",
                on_click=jump_to_inference,
                args=(obs_payload,),
                use_container_width=True,
            )

    case_row = cases[cases["MMSI"] == selected_mmsi]
    ship_type = (
        case_row["Dominant_Ship_Type"].iloc[0]
        if not case_row.empty and "Dominant_Ship_Type" in case_row.columns
        else "Unknown"
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Ship type", str(ship_type))
    col2.metric("Observations", f"{len(vessel):,}")
    col3.metric("Joint noise", f"{100 * vessel['Both_Noise'].mean():.2f}%")
    col4.metric("Mean speed", f"{vessel['SOG'].mean():.2f} kn")

    map_col, cat_col = st.columns([2, 1])

    with map_col:
        fig = movement_map(vessel, "Review_Category", f"Movement Profile — MMSI {selected_mmsi}")
        st.plotly_chart(fig, use_container_width=True)

    with cat_col:
        cat_counts = vessel["Review_Category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Count"]
        fig_cat = px.bar(
            cat_counts,
            x="Category",
            y="Count",
            color="Category",
            color_discrete_map=COLORS,
            title="Classification Breakdown"
        )
        fig_cat.update_layout(height=300, template="plotly_white", showlegend=False)
        st.plotly_chart(fig_cat, use_container_width=True)

        fig_sog = px.histogram(
            vessel,
            x="SOG",
            nbins=25,
            title="Speed Over Ground (knots)",
            color_discrete_sequence=["#153C59"]
        )
        fig_sog.update_layout(height=300, template="plotly_white")
        st.plotly_chart(fig_sog, use_container_width=True)

    bins = np.arange(0, 361, 15)
    hist_counts, _ = np.histogram(vessel["COG"].dropna() % 360, bins=bins)
    fig_cog = go.Figure(
        go.Barpolar(
            r=hist_counts,
            theta=bins[:-1] + 7.5,
            width=14,
            marker_color="#149C95",
            opacity=0.85
        )
    )
    fig_cog.update_layout(
        title=f"Course Over Ground (COG) Heading Distribution — MMSI {selected_mmsi}",
        height=420,
        polar=dict(
            angularaxis=dict(direction="clockwise", rotation=90)
        ),
        template="plotly_white"
    )
    st.plotly_chart(fig_cog, use_container_width=True)

    st.subheader("Detailed case statistics")
    st.dataframe(case_row.round(4), hide_index=True, use_container_width=True)

    render_page_footer(page)


# ============================================================
# 12. VESSEL PLAYBACK SIMULATION
# ============================================================

elif page == "Vessel Playback Simulation":

    st.title("Vessel Playback Simulation")
    st.caption("Animated step-by-step replay of a selected vessel's recorded AIS trajectory.")

    if not VESSEL_FILE.exists():
        st.warning("Complete Stage 8C before using this module.")
        st.stop()

    cases = load_table("37_Detailed_Vessel_Case_Analysis.csv")
    full = load_vessel_cases()

    mmsi_list = cases["MMSI"].tolist()
    ensure_mmsi_widget_state("playback_mmsi_select", mmsi_list)

    c1, c2, c3 = st.columns([2, 1, 1])
    selected_mmsi = c1.selectbox(
        "Select vessel MMSI to replay",
        mmsi_list,
        key="playback_mmsi_select",
        on_change=sync_mmsi,
        args=("playback_mmsi_select",),
    )
    max_frames = c2.slider("Max playback frames", min_value=20, max_value=150, value=60, step=10)
    map_style = c3.selectbox("Basemap style", ["carto-positron", "open-street-map", "carto-darkmatter"], key="playback_style")

    vessel = full[full["MMSI"].astype(str) == str(selected_mmsi)].copy()
    if vessel.empty:
        st.warning("No observations found for this vessel.")
        st.stop()

    ts_col = find_timestamp_col(vessel)
    if ts_col is not None:
        vessel = vessel.sort_values(ts_col).reset_index(drop=True)
    else:
        vessel = vessel.reset_index(drop=True)

    step = max(1, len(vessel) // max_frames)
    sampled = vessel.iloc[::step].reset_index(drop=True)
    if len(sampled) < 2:
        st.warning("Not enough points to animate this vessel.")
        st.stop()

    frame_labels = (
        sampled[ts_col].astype(str).tolist()
        if ts_col is not None
        else [f"Step {i + 1}" for i in range(len(sampled))]
    )

    center_lat = float(sampled["Latitude"].mean())
    center_lon = float(sampled["Longitude"].mean())

    frames = []
    for i in range(len(sampled)):
        sub = sampled.iloc[: i + 1]
        cur = sampled.iloc[i]
        point_color = COLORS.get(cur["Review_Category"], "#D1495B")
        hover_txt = (
            f"MMSI: {selected_mmsi}<br>"
            f"Step: {frame_labels[i]}<br>"
            f"SOG: {cur['SOG']:.2f} kn | COG: {cur['COG']:.1f}°<br>"
            f"Category: {cur['Review_Category']}"
        )
        frames.append(
            go.Frame(
                data=[
                    go.Scattermap(
                        lat=sub["Latitude"],
                        lon=sub["Longitude"],
                        mode="lines",
                        line=dict(width=3, color="#153C59"),
                        name="Track trail",
                        hoverinfo="skip"
                    ),
                    go.Scattermap(
                        lat=[cur["Latitude"]],
                        lon=[cur["Longitude"]],
                        mode="markers",
                        marker=dict(size=14, color=point_color),
                        name="Current position",
                        text=[hover_txt],
                        hoverinfo="text"
                    )
                ],
                name=str(i),
                layout=go.Layout(
                    title_text=f"MMSI {selected_mmsi} — {frame_labels[i]} | SOG: {cur['SOG']:.1f} kn | {cur['Review_Category']}"
                )
            )
        )

    cur0 = sampled.iloc[0]
    fig_anim = go.Figure(
        data=[
            go.Scattermap(
                lat=[cur0["Latitude"]],
                lon=[cur0["Longitude"]],
                mode="lines",
                line=dict(width=3, color="#153C59"),
                name="Track trail"
            ),
            go.Scattermap(
                lat=[cur0["Latitude"]],
                lon=[cur0["Longitude"]],
                mode="markers",
                marker=dict(size=14, color=COLORS.get(cur0["Review_Category"], "#D1495B")),
                name="Current position"
            )
        ],
        layout=go.Layout(
            title=f"MMSI {selected_mmsi} — {frame_labels[0]}",
            height=640,
            margin=dict(l=0, r=0, t=50, b=0),
            map=dict(
                style=map_style,
                center=dict(lat=center_lat, lon=center_lon),
                zoom=7
            ),
            updatemenus=[
                dict(
                    type="buttons",
                    showactive=False,
                    x=0.02, y=0.04,
                    buttons=[
                        dict(
                            label="▶ Play",
                            method="animate",
                            args=[None, {"frame": {"duration": 220, "redraw": True}, "fromcurrent": True}]
                        ),
                        dict(
                            label="⏸ Pause",
                            method="animate",
                            args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]
                        )
                    ]
                )
            ],
            sliders=[
                dict(
                    steps=[
                        dict(
                            method="animate",
                            args=[[str(i)], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}],
                            label=str(i + 1)
                        )
                        for i in range(len(sampled))
                    ],
                    x=0.14, len=0.82, y=0.04,
                    currentvalue=dict(prefix="Frame: ")
                )
            ]
        ),
        frames=frames
    )

    st.plotly_chart(fig_anim, use_container_width=True)
    st.caption(
        f"Showing {len(sampled)} evenly spaced frames sampled from {len(vessel):,} total observations"
        + (f" (sorted by `{ts_col}`)." if ts_col else " (sorted by recorded row order).")
    )

    render_page_footer(page)