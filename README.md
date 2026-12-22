# Maritime AIS Discovery

**Scalable Maritime Traffic Corridor Discovery & Anomalous Vessel Isolation on High-Volume AIS Telemetry**

An end-to-end unsupervised clustering and GPU benchmarking pipeline for high-volume Automatic Identification System (AIS) telemetry (**17–18 December 2026**). Using **HDBSCAN**, the system extracts normal maritime traffic corridors, flags unusual vessel observations for human review, and benchmarks CPU baselines against GPU-accelerated **NVIDIA RAPIDS cuML**.

> **Important framing note:** Observations labelled as **noise (`-1`)** do *not* establish illegal or suspicious activity. They indicate observations that did not fit learned normal traffic patterns and should be prioritised for human review.

---

## Key Figures

| Metric | Value |
| :--- | ---: |
| Raw AIS observations | 35,332,909 |
| Model-ready observations | 9,407,994 |
| Candidate traffic corridors | 198 |
| Validation vessels tracked | 1,378 |
| Peak GPU speedup (100k rows) | 5.38× |
| 1M-row GPU fit time (RTX 2070) | 223.8 s (~3.7 min) |
| Pipeline status | Stages 1–9 Completed (including 7B & 7C) |

---

## Dataset Access (OneDrive)

The raw AIS files exceed GitHub's 100 MB limit and are excluded via `.gitignore`. Download them from OneDrive:

- **OneDrive link:** `https://upnm-my.sharepoint.com/:f:/g/personal/2241032_alfateh_upnm_edu_my/IgAKOjuGA2QKQ7GxJvGKzlufATzTq5ra1JcR9osbWBlFQTE?e=gzF4BC`

| Excluded File | Size |
| :--- | ---: |
| `aisdk-2026-12-17.csv` | 3,099.52 MB |
| `aisdk-2026-12-17.zip` | 599.46 MB |
| `aisdk-2026-12-18.csv` | 3,036.12 MB |
| `aisdk-2026-12-18.zip` | 595.24 MB |

> **Note for running the dashboard locally:** The `.parquet` validation and vessel case files (`*.parquet` is excluded by `.gitignore`) must be placed in `AIS_Strealit_Dashboard/05_Benchmarking/` (`02_Temporal_Validation/Temporal_Validation_Predictions.parquet` and `03_Anomaly_Investigation/Selected_Vessel_Full_Predictions.parquet`).

---

## Repository Structure

```text
├── README.md
├── .gitignore
├── AIS_Strealit_Dashboard/
│   ├── Stage_09_Maritime_Dashboard.py
│   ├── 05_Benchmarking/                        # Local .parquet files (gitignored)
│   └── 06_Trained_Models/
│       ├── Model_Configuration.json
│       ├── T03_Spatial.joblib
│       └── W09_Spatio_Behavioural.joblib
├── GPU_Benchmark/
│   ├── Stage_07A_CPU_Comparative_Benchmark.py
│   ├── Stage_07B_GPU_HDBSCAN_Benchmark.py
│   └── 05_Benchmarking/
│       ├── 00_Benchmark_Input/
│       │   └── Benchmark_Configuration.json
│       └── 04_GPU_Benchmark/
│           ├── BENCHMARK_<10k-100k_run>/
│           └── BENCHMARK_<250k-1M_run>/
└── Results_and_Visualization/
    ├── Figures/                                # 13 report & poster PNG charts
    └── Tables/                                 # 35 final CSV summary tables
```

---

## Hardware & Software Environment

| Component | CPU Baseline Environment | GPU Benchmark Environment |
| :--- | :--- | :--- |
| **OS** | Windows 11 | Linux WSL2 (Ubuntu) |
| **Python** | 3.14.2 | 3.12.16 |
| **Processor** | AMD Ryzen 5 7430U | x86_64 |
| **Logical processors** | 12 | 12 |
| **System RAM** | 15.34 GiB | 7.68 GiB (allocated to WSL2) |
| **GPU / VRAM** | Not used | NVIDIA GeForce RTX 2070 (8 GB VRAM) |
| **Clustering library** | `hdbscan` (single-threaded) | NVIDIA RAPIDS `cuML` (CUDA 12.8) |

---

## Quick Start

### 1. Reproduce GPU Benchmarks (Stages 7B & 7C)

Inside **Ubuntu (WSL2)**, create and activate the RAPIDS `cuML` environment:

```bash
conda create -n rapids_hdbscan -c rapidsai -c conda-forge -c nvidia cuml python=3.12 cuda-version=12.8 -y
conda activate rapids_hdbscan
conda install -c conda-forge psutil -y
```

Verify GPU access:

```bash
python -c "import cupy as cp; import cuml; from cuml.cluster import HDBSCAN; print('cuML:', cuml.__version__); print('GPU count:', cp.cuda.runtime.getDeviceCount()); print('GPU test:', cp.arange(1000).sum())"
```

Run the benchmarks from inside `GPU_Benchmark/`:

```bash
# Smoke test (10,000 rows)
python Stage_07B_GPU_HDBSCAN_Benchmark.py --smoke

# Matched CPU vs. GPU comparison (10k–100k rows, 3 repetitions)
python Stage_07B_GPU_HDBSCAN_Benchmark.py

# GPU-only scalability benchmark (250k–1M rows, 3 repetitions)
python Stage_07B_GPU_HDBSCAN_Benchmark.py --gpu-only --sizes 250000 500000 1000000
```

### 2. Launch the Streamlit Dashboard (Stage 9)

Open **PowerShell** inside `AIS_Strealit_Dashboard/`, install dependencies, and run the app:

```powershell
python -m pip install streamlit plotly pandas numpy joblib pyproj hdbscan pyarrow
python -m streamlit run Stage_09_Maritime_Dashboard.py
```

The dashboard automatically reads CSV tables from `../Results_and_Visualization/Tables/` and trained models from `./06_Trained_Models/`.

### Dashboard Pages (7 Linked Modules)

1. **Overview & Pipeline** — headline metrics, observation reduction funnel, joint noise donut chart, and stage completion table
2. **Interactive Maritime Map** — filterable MapLibre geographic view of validation observations
3. **Traffic Corridor Discovery** — 198 candidate corridors with estimated cluster axes and profiles
4. **Models & Benchmarks** — tabs for `T03 vs. W09` validation, `Stage 7A` CPU baselines, `Stage 7C` CPU vs. GPU comparison, and `Stage 7B` GPU scalability
5. **Live Inference** — on-demand scoring using both `T03 Spatial` and `W09 Spatio-Behavioural` models
6. **Vessel Investigation Profile** — per-vessel MMSI metrics, speed histogram, heading rose chart, and direct handoff to playback or live inference
7. **Vessel Playback Simulation** — animated trajectory replay synced with the selected vessel

---

## GPU Benchmark Results (RTX 2070, 3 Repetitions)

### Stage 7C — Matched CPU vs. GPU HDBSCAN (10k–100k Rows)

| Records | CPU Fit (s) | GPU Fit (s) | Speedup | ARI (Joint Clustered) |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | 0.3659 | 0.5011 | 0.73× | 1.0000 |
| 25,000 | 1.0378 | 0.7057 | 1.47× | 0.9145 |
| 50,000 | 2.2619 | 0.8937 | 2.53× | 0.9843 |
| 100,000 | 11.6927 | 2.1730 | **5.38×** | 0.9592 |

- GPU crossover occurs between **10,000 and 25,000 records**.
- Data transfer overhead at 100k rows is **~0.012 seconds**.

### Stage 7B — GPU-Only Scalability (250k–1M Rows)

| Records | GPU Fit (s) | Throughput (rows/s) | Peak VRAM (MiB) | Clusters |
| ---: | ---: | ---: | ---: | ---: |
| 250,000 | 8.48 | 29,474 | 712.7 | 1,150 |
| 500,000 | 42.87 | 11,663 | 754.7 | 2,333 |
| 1,000,000 | 223.84 | 4,467 | 1,180.7 | 4,901 |

- **1,000,000 rows** completed in **~3.7 minutes** using **14.4%** of 8 GB VRAM (`8,192 MiB`).
- Host/device transfer overhead remained under **0.06 seconds** across all tested scales.