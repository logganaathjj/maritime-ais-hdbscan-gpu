import os

# Controlled single-thread CPU benchmark

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from pathlib import Path
from queue import Empty

import multiprocessing as mp
import threading
import time
import json
import warnings

import numpy as np
import pandas as pd
import psutil
import hdbscan

from scipy.spatial import cKDTree

from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from hdbscan.validity import validity_index


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(
    r"C:\Users\user\Documents\sem5\big data analytics"
    r"\Group project\Maritime AIS"
)

INPUT_FILE = (

    BASE_DIR
    / "03_Experimental_Datasets"
    / "01_Development_Samples"
    / "Development_1000000.parquet"
)

OUTPUT_DIR = (

    BASE_DIR
    / "05_Benchmarking"
    / "01_CPU_Benchmark"
)

MATRIX_DIR = (

    BASE_DIR
    / "05_Benchmarking"
    / "00_Benchmark_Input"
)

TABLE_DIR = (

    BASE_DIR
    / "07_Results_and_Visualization"
    / "Tables"
)

MATRIX_FILE = (

    MATRIX_DIR
    / "W09_Development_1000000.npy"
)

SAMPLE_SIZES = [

    10_000,

    25_000,

    50_000,

    100_000
]

MODELS = [

    "CPU_KMeans",

    "CPU_DBSCAN",

    "CPU_HDBSCAN"
]

REPEATS = 3

RANDOM_SEED = 42

KMEANS_K = 77
KMEANS_N_INIT = 3

DBSCAN_MIN_SAMPLES = 6

HDBSCAN_MIN_CLUSTER_SIZE = 50
HDBSCAN_MIN_SAMPLES = 5

TIMEOUT_SECONDS = 180

MEMORY_LIMIT_GIB = 3.0


# ============================================================
# 2. EXPORT COMPACT W09 FEATURE MATRIX
# ============================================================

def prepare_matrix():

    columns = [

        "Source_Row_ID",

        "Sample_Rank",

        "X_scaled",

        "Y_scaled",

        "SOG_scaled",

        "COG_sin_scaled",

        "COG_cos_scaled"
    ]

    df = pd.read_parquet(

        INPUT_FILE,

        columns=columns
    )

    assert len(df) == 1_000_000

    assert np.array_equal(

        df["Sample_Rank"].to_numpy(),

        np.arange(1, 1_000_001)
    )

    assert df["Source_Row_ID"].is_unique

    X = np.column_stack(

        [

            df["X_scaled"].to_numpy(),

            df["Y_scaled"].to_numpy(),

            df["SOG_scaled"].to_numpy() * 0.5,

            df["COG_sin_scaled"].to_numpy() * 0.5,

            df["COG_cos_scaled"].to_numpy() * 0.5
        ]
    )

    X = np.ascontiguousarray(

        X,

        dtype=np.float32
    )

    assert np.isfinite(X).all()

    np.save(

        MATRIX_FILE,

        X
    )

    np.save(

        MATRIX_DIR
        / "W09_Development_Row_ID.npy",

        df["Source_Row_ID"].to_numpy()
    )

    print(

        "Exported feature matrix:",

        X.shape
    )

    print(

        "Matrix file size (MiB):",

        round(
            MATRIX_FILE.stat().st_size / 1024**2,
            2
        )
    )

    return X


# ============================================================
# 3. DBSCAN EPSILON CALIBRATION
# ============================================================

def calibrate_dbscan(X):

    calibration_X = X[:25_000]

    tree = cKDTree(calibration_X)

    distances, _ = tree.query(

        calibration_X,

        k=DBSCAN_MIN_SAMPLES
    )

    epsilon = float(

        np.quantile(

            distances[:, -1],

            0.90
        )
    )

    assert epsilon > 0

    print(

        "DBSCAN calibrated epsilon:",

        epsilon
    )

    return epsilon


# ============================================================
# 4. DBSCAN MEMORY PREFLIGHT
# ============================================================

def dbscan_neighbourhood_estimate(X, epsilon):

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    query_indices = rng.choice(

        len(X),

        size=min(1_000, len(X)),

        replace=False
    )

    tree = cKDTree(X)

    counts = tree.query_ball_point(

        X[query_indices],

        r=epsilon,

        return_length=True
    )

    mean_neighbours = float(

        np.mean(counts)
    )

    estimated_links = (

        mean_neighbours * len(X)
    )

    # Conservative heuristic allowance
    # for neighbourhood storage and overhead.

    estimated_gib = (

        estimated_links * 24 / 1024**3
    )

    return mean_neighbours, estimated_gib


# ============================================================
# 5. BENCHMARK WORKER PROCESS
# ============================================================

def benchmark_worker(
    model_name,
    sample_size,
    repetition,
    epsilon,
    result_queue
):

    try:

        X = np.array(

            np.load(
                MATRIX_FILE,
                mmap_mode="r"
            )[:sample_size],

            copy=True,

            order="C"
        )

        if model_name == "CPU_KMeans":

            model = KMeans(

                n_clusters=KMEANS_K,

                init="k-means++",

                n_init=KMEANS_N_INIT,

                max_iter=300,

                random_state=RANDOM_SEED,

                algorithm="lloyd"
            )

        elif model_name == "CPU_DBSCAN":

            model = DBSCAN(

                eps=epsilon,

                min_samples=DBSCAN_MIN_SAMPLES,

                metric="euclidean",

                algorithm="kd_tree",

                n_jobs=1
            )

        else:

            model = hdbscan.HDBSCAN(

                min_cluster_size=(
                    HDBSCAN_MIN_CLUSTER_SIZE
                ),

                min_samples=(
                    HDBSCAN_MIN_SAMPLES
                ),

                metric="euclidean",

                cluster_selection_method="eom",

                algorithm="best",

                approx_min_span_tree=True,

                core_dist_n_jobs=1,

                prediction_data=False
            )

        # ----------------------------------------------------
        # Fit-stage memory monitoring
        # ----------------------------------------------------

        process = psutil.Process()

        initial_rss = (
            process.memory_info().rss
        )

        peak_rss = [initial_rss]

        stop_event = threading.Event()

        def monitor_memory():

            while not stop_event.is_set():

                peak_rss[0] = max(

                    peak_rss[0],

                    process.memory_info().rss
                )

                stop_event.wait(0.02)

        monitor = threading.Thread(

            target=monitor_memory,

            daemon=True
        )

        monitor.start()

        fit_start = time.perf_counter()

        try:

            model.fit(X)

        finally:

            fit_seconds = (

                time.perf_counter() - fit_start
            )

            peak_rss[0] = max(

                peak_rss[0],

                process.memory_info().rss
            )

            stop_event.set()

            monitor.join()

        labels = model.labels_

        non_noise = labels != -1

        cluster_ids, counts = np.unique(

            labels[non_noise],

            return_counts=True
        )

        n_clusters = len(cluster_ids)

        largest_pct = (

            counts.max() / sample_size * 100

            if n_clusters > 0

            else 0
        )

        result = {

            "Model":
                model_name,

            "Records":
                sample_size,

            "Repetition":
                repetition,

            "Status":
                "Completed",

            "Clusters":
                n_clusters,

            "Noise_Percentage":

                float(
                    (labels == -1).mean() * 100
                ),

            "Cluster_Coverage_Percentage":

                float(
                    non_noise.mean() * 100
                ),

            "Largest_Cluster_Pct_All":
                float(largest_pct),

            "Training_Time_Seconds":
                fit_seconds,

            "Peak_Process_RSS_MiB":

                peak_rss[0] / 1024**2,

            "Fit_RSS_Increase_MiB":

                (
                    peak_rss[0] - initial_rss
                ) / 1024**2,

            "Training_Throughput_Records_Per_Second":

                sample_size / fit_seconds,

            "Silhouette":
                np.nan,

            "Sampled_DBCV":
                np.nan,

            "DBCV_Status":
                "Not evaluated",

            "Evaluation_NonNoise_Records":
                np.nan
        }

        # -----------------------------------------------
        # Quality evaluation on first repetition only.
        # The same 3,000 evaluation rows are used
        # across all models and nested sample sizes.
        # -----------------------------------------------

        if repetition == 1:

            rng = np.random.default_rng(
                RANDOM_SEED
            )

            indices = rng.choice(

                10_000,

                size=3_000,

                replace=False
            )

            X_eval = X[indices].astype(
                np.float64
            )

            labels_eval = labels[indices]

            mask = labels_eval != -1

            assigned_labels = labels_eval[
                mask
            ]

            ids, eval_counts = np.unique(

                assigned_labels,

                return_counts=True
            )

            result[
                "Evaluation_NonNoise_Records"
            ] = int(mask.sum())

            if (

                2 <= len(ids)
                < len(assigned_labels)
            ):

                result["Silhouette"] = (

                    silhouette_score(

                        X_eval[mask],

                        assigned_labels,

                        metric="euclidean"
                    )
                )

            if (

                len(ids) >= 2

                and eval_counts.min() >= 3
            ):

                try:

                    with warnings.catch_warnings():

                        warnings.simplefilter(

                            "error",

                            RuntimeWarning
                        )

                        dbcv = validity_index(

                            X_eval,

                            labels_eval,

                            metric="euclidean"
                        )

                    if np.isfinite(dbcv):

                        result["Sampled_DBCV"] = dbcv

                        result["DBCV_Status"] = (
                            "Completed"
                        )

                    else:

                        result["DBCV_Status"] = (
                            "Non-finite score"
                        )

                except Exception as error:

                    result["DBCV_Status"] = str(
                        error
                    )

            else:

                result["DBCV_Status"] = (

                    "Insufficient sampled "
                    "cluster support"
                )

            np.save(

                OUTPUT_DIR
                / f"{model_name}_{sample_size}_Labels.npy",

                labels.astype(np.int32)
            )

        result_queue.put(result)

    except Exception as error:

        result_queue.put({

            "Model": model_name,

            "Records": sample_size,

            "Repetition": repetition,

            "Status": f"Error: {error}"
        })


# ============================================================
# 6. PROCESS TIMEOUT AND MEMORY PROTECTION
# ============================================================

def run_protected(
    model_name,
    sample_size,
    repetition,
    epsilon
):

    queue = mp.Queue()

    worker = mp.Process(

        target=benchmark_worker,

        args=(

            model_name,

            sample_size,

            repetition,

            epsilon,

            queue
        )
    )

    worker.start()

    start_time = time.perf_counter()

    termination_reason = None

    result = None

    while True:

        try:

            result = queue.get_nowait()

            break

        except Empty:

            pass

        if not worker.is_alive():

            try:

                result = queue.get(timeout=5)

            except Empty:

                termination_reason = (
                    "Worker exited without result"
                )

            break

        elapsed = (

            time.perf_counter() - start_time
        )

        if elapsed > TIMEOUT_SECONDS:

            termination_reason = "Timeout"

            break

        try:

            worker_memory = (

                psutil.Process(worker.pid)
                .memory_info().rss
            )

            if (

                worker_memory
                > MEMORY_LIMIT_GIB * 1024**3
            ):

                termination_reason = (
                    "Memory limit exceeded"
                )

                break

        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied
        ):

            pass

        if (

            psutil.virtual_memory().available
            < 0.8 * 1024**3
        ):

            termination_reason = (
                "Insufficient available RAM"
            )

            break

        time.sleep(0.05)

    if termination_reason is not None:

        if worker.is_alive():

            worker.terminate()

        worker.join()

        result = {

            "Model": model_name,

            "Records": sample_size,

            "Repetition": repetition,

            "Status": termination_reason
        }

    else:

        worker.join(timeout=5)

        if worker.is_alive():

            worker.terminate()

            worker.join()

    queue.close()

    queue.join_thread()

    return result


# ============================================================
# 7. MAIN CPU BENCHMARK
# ============================================================

def main():

    for folder in [

        OUTPUT_DIR,

        MATRIX_DIR,

        TABLE_DIR
    ]:

        folder.mkdir(

            parents=True,

            exist_ok=True
        )

    print("=" * 70)

    print("STAGE 7A: COMPARATIVE CPU BENCHMARK")

    print("=" * 70)

    X_master = prepare_matrix()

    epsilon = calibrate_dbscan(
        X_master
    )

    configuration = {

        "Feature_Configuration":
            "W09",

        "Features": [

            "X_scaled",

            "Y_scaled",

            "SOG_scaled_x_0.5",

            "COG_sin_scaled_x_0.5",

            "COG_cos_scaled_x_0.5"
        ],

        "Input_Dtype":
            "float32",

        "CPU_Threads":
            1,

        "Random_Seed":
            RANDOM_SEED,

        "Sample_Sizes":
            SAMPLE_SIZES,

        "Repetitions":
            REPEATS,

        "KMeans_K":
            KMEANS_K,

        "KMeans_N_Init":
            KMEANS_N_INIT,

        "DBSCAN_Epsilon":
            epsilon,

        "DBSCAN_Min_Samples":
            DBSCAN_MIN_SAMPLES,

        "HDBSCAN_Min_Cluster_Size":
            HDBSCAN_MIN_CLUSTER_SIZE,

        "HDBSCAN_Min_Samples":
            HDBSCAN_MIN_SAMPLES,

        "HDBSCAN_Selection_Method":
            "eom",

        "Worker_Timeout_Seconds":
            TIMEOUT_SECONDS,

        "Worker_Memory_Limit_GiB":
            MEMORY_LIMIT_GIB
    }

    with open(

        MATRIX_DIR
        / "Benchmark_Configuration.json",

        "w"

    ) as file:

        json.dump(

            configuration,

            file,

            indent=4
        )

    results = []

    start_time = time.perf_counter()

    for sample_size in SAMPLE_SIZES:

        print("\n" + "=" * 70)

        print(
            f"BENCHMARK SIZE: {sample_size:,}"
        )

        print("=" * 70)

        for model_name in MODELS:

            if model_name == "CPU_DBSCAN":

                neighbours, estimated_gib = (

                    dbscan_neighbourhood_estimate(

                        X_master[:sample_size],

                        epsilon
                    )
                )

                print(

                    f"DBSCAN estimated "
                    f"neighbourhood memory: "

                    f"{estimated_gib:.3f} GiB"
                )

                if estimated_gib > 1.0:

                    results.append({

                        "Model": model_name,

                        "Records": sample_size,

                        "Repetition": 0,

                        "Status":
                            "Skipped: neighbourhood memory estimate"
                    })

                    print(
                        "DBSCAN skipped for RAM safety."
                    )

                    pd.DataFrame(results).to_csv(

                        TABLE_DIR
                        / "25_CPU_Benchmark_All_Runs.csv",

                        index=False
                    )

                    continue

            for repetition in range(
                1,
                REPEATS + 1
            ):

                print(

                    f"\n{model_name} | "

                    f"N={sample_size:,} | "

                    f"Run {repetition}/{REPEATS}"
                )

                result = run_protected(

                    model_name,

                    sample_size,

                    repetition,

                    epsilon
                )

                results.append(result)

                print(

                    "Status:",

                    result["Status"]
                )

                if result["Status"] == "Completed":

                    print(

                        "Training time:",

                        round(
                            result[
                                "Training_Time_Seconds"
                            ],
                            4
                        )
                    )

                    print(

                        "Clusters:",

                        result["Clusters"]
                    )

                    print(

                        "Noise (%):",

                        round(
                            result["Noise_Percentage"],
                            4
                        )
                    )

                pd.DataFrame(results).to_csv(

                    TABLE_DIR
                    / "25_CPU_Benchmark_All_Runs.csv",

                    index=False
                )

                if result["Status"] != "Completed":

                    print(

                        "Remaining repetitions "
                        "cancelled for this configuration."
                    )

                    break

    # ========================================================
    # 8. AGGREGATE BENCHMARK RESULTS
    # ========================================================

    results_df = pd.DataFrame(results)

    completed = results_df[

        results_df["Status"] == "Completed"
    ]

    if completed.empty:

        print("No benchmark runs completed.")

        return

    summary = (

        completed.groupby(

            ["Model", "Records"],

            as_index=False
        )

        .agg(

            Completed_Runs=(

                "Repetition",

                "count"
            ),

            Median_Training_Time_Seconds=(

                "Training_Time_Seconds",

                "median"
            ),

            Median_Peak_RSS_MiB=(

                "Peak_Process_RSS_MiB",

                "median"
            ),

            Median_Training_Throughput=(

                "Training_Throughput_Records_Per_Second",

                "median"
            ),

            Clusters=(

                "Clusters",

                "median"
            ),

            Noise_Percentage=(

                "Noise_Percentage",

                "median"
            ),

            Silhouette=(

                "Silhouette",

                "first"
            ),

            Sampled_DBCV=(

                "Sampled_DBCV",

                "first"
            )
        )
    )

    summary = summary.sort_values(

        ["Records", "Model"]
    )

    summary.to_csv(

        TABLE_DIR
        / "26_CPU_Comparative_Benchmark_Summary.csv",

        index=False
    )

    print("\n" + "=" * 70)

    print("FINAL COMPARATIVE CPU BENCHMARK")

    print("=" * 70)

    print(summary.to_string(index=False))

    print(

        "\nCompleted runs:",

        len(completed)
    )

    print(

        "Total runtime:",

        round(
            time.perf_counter() - start_time,
            2
        ),

        "seconds"
    )

    print(

        "\nSUCCESS: STAGE 7A FINISHED. "

        "Review individual run statuses."
    )


if __name__ == "__main__":

    mp.freeze_support()

    main()