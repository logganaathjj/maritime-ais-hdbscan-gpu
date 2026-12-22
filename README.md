================================================================================
MARITIME AIS DISCOVERY
Scalable Maritime Traffic Corridor Discovery & Anomalous Vessel Isolation
on High-Volume AIS Telemetry
================================================================================

1. PROJECT OVERVIEW
--------------------------------------------------------------------------------
This project presents an end-to-end unsupervised clustering and benchmarking
pipeline for high-volume Automatic Identification System (AIS) maritime data
(17-18 December 2026). Using Hierarchical Density-Based Spatial Clustering of
Applications with Noise (HDBSCAN), the system extracts normal maritime traffic
corridors, isolates unusual vessel movement observations for human review, and
benchmarks CPU vs. GPU-accelerated clustering using NVIDIA RAPIDS cuML.

Key Dataset & Analytical Figures:
- Raw AIS observations:           35,332,909
- Model-ready observations:        9,407,994
- Candidate traffic corridors:           198
- Validation vessels tracked:          1,378
- Pipeline status:               Stages 1-9 Completed (including 7B & 7C)

Note: Observations labelled as "noise" (-1) do not establish illegal or
suspicious activity. They indicate observations that do not fit learned normal
traffic patterns and should be prioritised for human review.


2. TEAM MEMBERS & ROLES
--------------------------------------------------------------------------------
- Kathir  : Project Lead
- Jeya    : Data Engineer
- Atikah  : Lead ML / Modeling Engineer
- Logan   : Systems & Optimization Engineer
- Yusra   : Evaluation & Publication Lead


3. DATASET ACCESS (ONEDRIVE)
--------------------------------------------------------------------------------
The raw AIS dataset files exceed GitHub's 100 MB file-size limit and are
excluded from this repository via .gitignore. They are hosted on OneDrive:

  OneDrive Link: https://upnm-my.sharepoint.com/:f:/g/personal/2241032_alfateh_upnm_edu_my/IgAKOjuGA2QKQ7GxJvGKzlufATzTq5ra1JcR9osbWBlFQTE?e=s3lnSv

Excluded raw files:
- aisdk-2026-12-17.csv  (3,099.52 MB)
- aisdk-2026-12-17.zip  (  599.46 MB)
- aisdk-2026-12-18.csv  (3,036.12 MB)
- aisdk-2026-12-18.zip  (  595.24 MB)

After downloading, place the files in the root directory of the project if you
intend to re-run the raw data ingestion stages from scratch.


4. REPOSITORY STRUCTURE
--------------------------------------------------------------------------------
GROUP ASSIGNMENT/
|-- readme.txt
|-- .gitignore
|-- 01 - Complete Research Pipeline/
|-- 02 - Results for Report & Poster/
|-- 03 - Dashboard Demo Package/
|   `-- Maritime AIS/
|       |-- Stage_09_Maritime_Dashboard.py
|       |-- 05_Benchmarking/
|       |   |-- 02_Temporal_Validation/
|       |   |   `-- Temporal_Validation_Predictions.parquet
|       |   `-- 03_Anomaly_Investigation/
|       |       `-- Selected_Vessel_Full_Predictions.parquet
|       |-- 06_Trained_Models/
|       |   |-- T03_Spatial.joblib
|       |   |-- W09_Spatio_Behavioural.joblib
|       |   `-- Model_Configuration.json
|       |-- 07_Results_and_Visualization/
|       |   `-- Tables/
|       |       |-- 26_CPU_Comparative_Benchmark_Summary.csv
|       |       |-- 27_Temporal_Validation_Summary.csv
|       |       |-- 30_Candidate_Maritime_Corridors.csv
|       |       |-- 33_Vessel_Review_Ranking.csv
|       |       |-- 37_Detailed_Vessel_Case_Analysis.csv
|       |       |-- 39_GPU_HDBSCAN_Scalability_Summary.csv
|       |       `-- 40_CPU_GPU_HDBSCAN_Comparison.csv
|       `-- 08_Dashboard_Assets/
|           `-- ne_50m_coastline.geojson
`-- 04 - GPU Benchmark Package/
    |-- Stage_07B_GPU_HDBSCAN_Benchmark.py
    `-- 05_Benchmarking/
        `-- 04_GPU_Benchmark/
            |-- BENCHMARK_<10k-100k_run>/
            `-- BENCHMARK_<250k-1M_run>/


5. HARDWARE & SOFTWARE ENVIRONMENT
--------------------------------------------------------------------------------
CPU Baseline Environment:
- OS / Python:    Windows 11 | Python 3.14.2
- Processor:      AMD Ryzen 5 7430U (12 logical processors)
- System RAM:     15.34 GiB

GPU Benchmark Environment:
- OS / Python:    Linux WSL2 (Ubuntu) | Python 3.12.16
- GPU / VRAM:     NVIDIA GeForce RTX 2070 | 8 GB VRAM (8,192 MiB)
- System RAM:     7.68 GiB (allocated to WSL2)
- Library:        NVIDIA RAPIDS cuML (CUDA 12.8 Conda environment)


6. HOW TO REPRODUCE THE GPU BENCHMARKS (STAGES 7B & 7C)
--------------------------------------------------------------------------------
Step 1 - Create and activate the RAPIDS cuML environment inside Ubuntu (WSL2):
  conda create -n rapids_hdbscan -c rapidsai -c conda-forge -c nvidia cuml python=3.12 cuda-version=12.8 -y
  conda activate rapids_hdbscan
  conda install -c conda-forge psutil -y

Step 2 - Verify GPU access:
  python -c "import cupy as cp; import cuml; from cuml.cluster import HDBSCAN; print('cuML:', cuml.__version__); print('GPU count:', cp.cuda.runtime.getDeviceCount()); print('GPU test:', cp.arange(1000).sum())"

Step 3 - Run the benchmarks from inside 04_GPU_Benchmark_Package/:
  # Smoke test (10,000 rows)
  python Stage_07B_GPU_HDBSCAN_Benchmark.py --smoke

  # Matched CPU vs. GPU comparison (10k, 25k, 50k, 100k rows, 3 repetitions)
  python Stage_07B_GPU_HDBSCAN_Benchmark.py

  # GPU-only scalability benchmark (250k, 500k, 1M rows, 3 repetitions)
  python Stage_07B_GPU_HDBSCAN_Benchmark.py --gpu-only --sizes 250000 500000 1000000


7. HOW TO RUN THE STREAMLIT DASHBOARD (STAGE 9)
--------------------------------------------------------------------------------
Step 1 - Copy the GPU benchmark CSV outputs into the dashboard Tables folder:
  03 - Dashboard Demo Package/Maritime AIS/07_Results_and_Visualization/Tables/
  - Copy 40_CPU_GPU_HDBSCAN_Comparison.csv (from 10k-100k run)
  - Copy 39_GPU_HDBSCAN_Summary.csv from the 250k-1M run and rename it to:
    39_GPU_HDBSCAN_Scalability_Summary.csv

Step 2 - Open PowerShell inside "03 - Dashboard Demo Package/Maritime AIS/" and
install the required packages:
  python -m pip install streamlit plotly pandas numpy joblib pyproj hdbscan pyarrow

Step 3 - Launch the dashboard:
  python -m streamlit run Stage_09_Maritime_Dashboard.py

Dashboard Modules:
  1. Project Overview
  2. Interactive Maritime Map
  3. Traffic Corridor Discovery
  4. Vessel Investigation Profile
  5. Vessel Playback Simulation
  6. Live Inference (T03 Spatial + W09 Spatio-Behavioural)
  7. Data Processing Pipeline
  8. Model Comparison
  9. Performance Benchmark (Stages 7A, 7B, and 7C)


8. SUMMARY OF GPU BENCHMARK RESULTS (RTX 2070, 3 REPETITIONS)
--------------------------------------------------------------------------------
Stage 7C - Matched CPU vs. GPU HDBSCAN (10k-100k rows):
  Records | CPU Fit (s) | GPU Fit (s) | Speedup | ARI (Joint Clustered)
  --------|-------------|-------------|---------|----------------------
   10,000 |      0.3659 |      0.5011 |   0.73x |                1.0000
   25,000 |      1.0378 |      0.7057 |   1.47x |                0.9145
   50,000 |      2.2619 |      0.8937 |   2.53x |                0.9843
  100,000 |     11.6927 |      2.1730 |   5.38x |                0.9592

  * GPU crossover occurs between 10,000 and 25,000 records.
  * Data transfer overhead at 100k rows is ~0.012 seconds.

Stage 7B - GPU-Only Scalability (250k-1M rows):
  Records   | GPU Fit (s) | Throughput (rows/s) | Peak VRAM (MiB) | Clusters
  ----------|-------------|---------------------|-----------------|---------
    250,000 |      8.4821 |            29,473.9 |           712.7 |    1,150
    500,000 |     42.8705 |            11,663.0 |           754.7 |    2,333
  1,000,000 |    223.8425 |             4,467.4 |         1,180.7 |    4,901

  * 1,000,000 rows completed in ~3.7 minutes using <15% of 8 GB VRAM.
  * Transfer overhead remained below 0.06 seconds across all scales.
================================================================================
