import os

# Match Stage 7A single-thread CPU benchmark
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import queue
import subprocess
import sys
import threading
import time
import warnings

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psutil


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MATRIX_DIR = (
    BASE_DIR
    / "05_Benchmarking"
    / "00_Benchmark_Input"
)

MATRIX_FILE = (
    MATRIX_DIR
    / "W09_Development_1000000.npy"
)

CONFIG_FILE = (
    MATRIX_DIR
    / "Benchmark_Configuration.json"
)

OUTPUT_ROOT = (
    BASE_DIR
    / "05_Benchmarking"
    / "04_GPU_Benchmark"
)

SAMPLE_SIZES = [
    10_000,
    25_000,
    50_000,
    100_000
]

REPEATS = 3
RANDOM_SEED = 42

MIB = 1024**2
GIB = 1024**3

FEATURES = [
    "X_scaled",
    "Y_scaled",
    "SOG_scaled_x_0.5",
    "COG_sin_scaled_x_0.5",
    "COG_cos_scaled_x_0.5"
]

HDBSCAN_PARAMETERS = {
    "min_cluster_size": 50,
    "min_samples": 5,
    "metric": "euclidean",
    "cluster_selection_method": "eom",
    "prediction_data": False
}


# ============================================================
# 2. COMMAND LINE CONFIGURATION
# ============================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Standalone CPU-GPU HDBSCAN Benchmark"
    )

    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=SAMPLE_SIZES
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=REPEATS
    )

    parser.add_argument(
        "--smoke",
        action="store_true"
    )

    parser.add_argument(
        "--gpu-only",
        action="store_true"
    )

    parser.add_argument(
        "--cpu-max-records",
        type=int,
        default=100_000
    )

    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=300
    )

    parser.add_argument(
        "--host-limit-gib",
        type=float,
        default=3.0
    )

    parser.add_argument(
        "--min-free-ram-gib",
        type=float,
        default=0.8
    )

    parser.add_argument(
        "--skip-dbcv",
        action="store_true"
    )

    args = parser.parse_args()

    if args.smoke:

        args.sizes = [10_000]
        args.repeats = 1

    args.sizes = sorted(set(args.sizes))

    if (
        min(args.sizes) < 10_000
        or max(args.sizes) > 1_000_000
    ):

        parser.error(
            "Sample sizes must be between "
            "10,000 and 1,000,000."
        )

    if args.repeats < 1:

        parser.error(
            "Repetitions must be positive."
        )

    if (
        args.timeout_seconds <= 0
        or args.host_limit_gib <= 0
        or args.min_free_ram_gib < 0
    ):

        parser.error(
            "Invalid timeout or memory limit."
        )

    if not args.smoke and args.repeats < 3:

        parser.error(
            "Use at least three repetitions "
            "for the formal benchmark."
        )

    return args


# ============================================================
# 3. INPUT DATA VERIFICATION
# ============================================================

def calculate_sha256(file_path):

    hash_object = hashlib.sha256()

    with file_path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            hash_object.update(block)

    return hash_object.hexdigest()


def verify_input():

    if not MATRIX_FILE.exists():

        raise FileNotFoundError(
            f"Feature matrix missing: {MATRIX_FILE}"
        )

    if not CONFIG_FILE.exists():

        raise FileNotFoundError(
            f"Configuration missing: {CONFIG_FILE}"
        )

    with open(
        CONFIG_FILE,
        encoding="utf-8-sig"
    ) as file:

        configuration = json.load(file)

    expected_configuration = {

        "Feature_Configuration": "W09",

        "Features": FEATURES,

        "Input_Dtype": "float32",

        "CPU_Threads": 1,

        "Random_Seed": RANDOM_SEED,

        "HDBSCAN_Min_Cluster_Size": 50,

        "HDBSCAN_Min_Samples": 5,

        "HDBSCAN_Selection_Method": "eom"
    }

    for key, expected in expected_configuration.items():

        actual = configuration.get(key)

        if actual != expected:

            raise ValueError(
                f"Configuration mismatch: {key}. "
                f"Expected {expected}, received {actual}"
            )

    X = np.load(
        MATRIX_FILE,
        mmap_mode="r",
        allow_pickle=False
    )

    if X.shape != (1_000_000, 5):

        raise ValueError(
            f"Invalid feature matrix shape: {X.shape}"
        )

    if X.dtype != np.float32:

        raise ValueError(
            f"Invalid data type: {X.dtype}"
        )

    if not np.isfinite(X).all():

        raise ValueError(
            "Feature matrix contains non-finite values."
        )

    print("Feature matrix:", X.shape)
    print("Data type:", X.dtype)
    print("Feature configuration: W09")
    print("Configuration verification: PASSED")

    del X

    matrix_hash = calculate_sha256(MATRIX_FILE)

    return configuration, matrix_hash


# ============================================================
# 4. HARDWARE INFORMATION
# ============================================================

def get_hardware_information():

    try:

        gpu_information = subprocess.check_output(

            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader"
            ],

            text=True,

            timeout=15

        ).strip()

    except Exception as error:

        gpu_information = (
            f"GPU information unavailable: {error}"
        )

    return {

        "Platform": platform.platform(),

        "Python": sys.version,

        "CPU": (
            platform.processor()
            or platform.machine()
        ),

        "Logical_CPU_Count": os.cpu_count(),

        "System_RAM_GiB": (
            psutil.virtual_memory().total / GIB
        ),

        "GPU_Information": gpu_information
    }


# ============================================================
# 5. CPU RAM AND GPU VRAM MONITORING
# ============================================================

class MemoryMonitor:

    def __init__(self, gpu=False):

        self.process = psutil.Process()

        self.nvml = None

        self.handle = None

        if gpu:

            try:

                import pynvml

                pynvml.nvmlInit()

                self.nvml = pynvml

                # Only attribute the device-wide memory
                # measurement when a single GPU is visible.
                if pynvml.nvmlDeviceGetCount() == 1:

                    self.handle = (
                        pynvml.nvmlDeviceGetHandleByIndex(0)
                    )

            except Exception:

                self.handle = None

        self.initial_rss = (
            self.process.memory_info().rss
        )

        self.peak_rss = self.initial_rss

        self.initial_vram = self.get_vram()

        self.peak_vram = self.initial_vram

        self.stop_event = threading.Event()

        self.thread = threading.Thread(

            target=self.monitor,

            daemon=True

        )

    def get_vram(self):

        if self.handle is None:

            return np.nan

        try:

            memory = (
                self.nvml.nvmlDeviceGetMemoryInfo(
                    self.handle
                )
            )

            return float(memory.used)

        except Exception:

            return np.nan

    def sample_memory(self):

        current_rss = (
            self.process.memory_info().rss
        )

        self.peak_rss = max(
            self.peak_rss,
            current_rss
        )

        current_vram = self.get_vram()

        if np.isfinite(current_vram):

            if np.isfinite(self.peak_vram):

                self.peak_vram = max(
                    self.peak_vram,
                    current_vram
                )

            else:

                self.peak_vram = current_vram

    def monitor(self):

        while not self.stop_event.wait(0.02):

            self.sample_memory()

    def start(self):

        self.thread.start()

    def finish(self):

        self.stop_event.set()

        self.thread.join()

        self.sample_memory()

        if self.nvml is not None:

            try:

                self.nvml.nvmlShutdown()

            except Exception:

                pass

    def results(self):

        if (
            np.isfinite(self.peak_vram)
            and np.isfinite(self.initial_vram)
        ):

            vram_increase = (
                self.peak_vram
                - self.initial_vram
            ) / MIB

        else:

            vram_increase = np.nan

        return {

            "Peak_Process_RSS_MiB": (
                self.peak_rss / MIB
            ),

            "Fit_RSS_Increase_MiB": (
                (self.peak_rss - self.initial_rss)
                / MIB
            ),

            "GPU_Device_Used_VRAM_Baseline_MiB": (
                self.initial_vram / MIB
            ),

            "GPU_Device_Used_VRAM_Peak_MiB": (
                self.peak_vram / MIB
            ),

            "GPU_Device_Used_VRAM_Increase_MiB": (
                vram_increase
            )
        }


# ============================================================
# 6. CLUSTER QUALITY EVALUATION
# ============================================================

def evaluate_quality(
    X,
    labels,
    skip_dbcv=False
):

    from sklearn.metrics import silhouette_score

    result = {

        "Silhouette": np.nan,

        "Sampled_DBCV": np.nan,

        "DBCV_Status": "Not evaluated",

        "Evaluation_NonNoise_Records": np.nan
    }

    # Same fixed evaluation rows as Stage 7A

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

    assigned_labels = labels_eval[mask]

    ids, counts = np.unique(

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

        try:

            result["Silhouette"] = float(

                silhouette_score(

                    X_eval[mask],

                    assigned_labels,

                    metric="euclidean"
                )
            )

        except Exception as error:

            result["Silhouette_Error"] = str(error)

    if skip_dbcv:

        result["DBCV_Status"] = "Skipped by option"

        return result

    if (
        len(ids) >= 2
        and counts.min() >= 3
    ):

        try:

            from hdbscan.validity import validity_index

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

                result["Sampled_DBCV"] = float(dbcv)

                result["DBCV_Status"] = "Completed"

            else:

                result["DBCV_Status"] = "Non-finite score"

        except Exception as error:

            result["DBCV_Status"] = str(error)

    else:

        result["DBCV_Status"] = (
            "Insufficient sampled cluster support"
        )

    return result


# ============================================================
# 7. CPU-GPU BENCHMARK WORKER
# ============================================================

def benchmark_worker(

    model_name,

    sample_size,

    repetition,

    output_dir,

    skip_dbcv,

    result_queue
):

    is_gpu = model_name == "GPU_HDBSCAN"

    result = {

        "Model": model_name,

        "Records": sample_size,

        "Repetition": repetition,

        "Status": "Error",

        "Silhouette": np.nan,

        "Sampled_DBCV": np.nan,

        "DBCV_Status": "Not evaluated",

        "Evaluation_NonNoise_Records": np.nan,

        "Host_to_Device_Seconds": np.nan,

        "Device_to_Host_Seconds": np.nan,

        "GPU_Device_Used_VRAM_Baseline_MiB": np.nan,

        "GPU_Device_Used_VRAM_Peak_MiB": np.nan,

        "GPU_Device_Used_VRAM_Increase_MiB": np.nan
    }

    try:

        X = np.array(

            np.load(

                MATRIX_FILE,

                mmap_mode="r",

                allow_pickle=False

            )[:sample_size],

            copy=True,

            order="C"
        )

        # ====================================================
        # GPU HDBSCAN
        # ====================================================

        if is_gpu:

            import cupy as cp

            import cuml

            from cuml.cluster import HDBSCAN

            gpu_count = (
                cp.cuda.runtime.getDeviceCount()
            )

            if gpu_count < 1:

                raise RuntimeError(
                    "CUDA GPU not detected."
                )

            cp.cuda.Device(0).use()

            result["Implementation_Version"] = (
                cuml.__version__
            )

            result["CuPy_Version"] = (
                cp.__version__
            )

            # Initialize GPU context before timing

            cp.cuda.runtime.deviceSynchronize()

            # Measure host-to-device transfer separately

            transfer_start = time.perf_counter()

            X_gpu = cp.asarray(X)

            cp.cuda.runtime.deviceSynchronize()

            result["Host_to_Device_Seconds"] = (

                time.perf_counter()

                - transfer_start
            )

            fit_X = X_gpu

            model = HDBSCAN(

                **HDBSCAN_PARAMETERS,

                build_algo="brute_force",

                output_type="cupy"
            )

        # ====================================================
        # CPU HDBSCAN REFERENCE
        # ====================================================

        else:

            import hdbscan

            from importlib.metadata import version

            result["Implementation_Version"] = (
                version("hdbscan")
            )

            fit_X = X

            model = hdbscan.HDBSCAN(

                **HDBSCAN_PARAMETERS,

                algorithm="best",

                approx_min_span_tree=True,

                core_dist_n_jobs=1
            )

        # ====================================================
        # MODEL TRAINING
        # ====================================================

        memory_monitor = MemoryMonitor(
            gpu=is_gpu
        )

        memory_monitor.start()

        try:

            if is_gpu:

                cp.cuda.runtime.deviceSynchronize()

            fit_start = time.perf_counter()

            model.fit(fit_X)

            if is_gpu:

                cp.cuda.runtime.deviceSynchronize()

            fit_seconds = (

                time.perf_counter()

                - fit_start
            )

        finally:

            memory_monitor.finish()

        # ====================================================
        # RETRIEVE CLUSTER LABELS
        # ====================================================

        if is_gpu:

            transfer_start = time.perf_counter()

            labels = cp.asnumpy(

                model.labels_

            ).astype(

                np.int32,

                copy=False
            )

            cp.cuda.runtime.deviceSynchronize()

            result["Device_to_Host_Seconds"] = (

                time.perf_counter()

                - transfer_start
            )

        else:

            labels = np.asarray(

                model.labels_,

                dtype=np.int32
            )

        if labels.shape != (sample_size,):

            raise RuntimeError(
                "Unexpected cluster label dimensions."
            )

        if fit_seconds <= 0:

            raise RuntimeError(
                "Invalid training time."
            )

        non_noise = labels != -1

        cluster_ids, counts = np.unique(

            labels[non_noise],

            return_counts=True
        )

        n_clusters = len(cluster_ids)

        if n_clusters > 0:

            largest_cluster = (

                counts.max()

                / sample_size

                * 100
            )

        else:

            largest_cluster = 0.0

        noise_percentage = float(

            (labels == -1).mean()

            * 100
        )

        cluster_coverage = float(

            non_noise.mean()

            * 100
        )

        if is_gpu:

            total_seconds = (

                fit_seconds

                + result["Host_to_Device_Seconds"]

                + result["Device_to_Host_Seconds"]
            )

        else:

            total_seconds = fit_seconds

        # ====================================================
        # SAVE BENCHMARK RESULTS
        # ====================================================

        result.update({

            "Status": "Completed",

            "Clusters": n_clusters,

            "Noise_Percentage": noise_percentage,

            "Cluster_Coverage_Percentage": cluster_coverage,

            "Largest_Cluster_Pct_All": float(
                largest_cluster
            ),

            "Training_Time_Seconds": fit_seconds,

            "Training_Throughput_Records_Per_Second": (

                sample_size / fit_seconds
            ),

            "Fit_And_Transfers_Seconds": total_seconds
        })

        result.update(
            memory_monitor.results()
        )

        # Evaluate clustering quality on first repetition

        if repetition == 1:

            np.save(

                Path(output_dir)

                / f"{model_name}_{sample_size}_Labels.npy",

                labels
            )

            try:

                result.update(

                    evaluate_quality(

                        X,

                        labels,

                        skip_dbcv
                    )
                )

            except Exception as error:

                result["DBCV_Status"] = (
                    f"Evaluation error: {error}"
                )

    except Exception as error:

        result["Status"] = (

            f"Error: {type(error).__name__}: "

            f"{error}"
        )

    result_queue.put(result)


# ============================================================
# 8. PROTECTED BENCHMARK EXECUTION
# ============================================================

def run_protected(

    context,

    model_name,

    sample_size,

    repetition,

    output_dir,

    args
):

    result_queue = context.Queue()

    worker = context.Process(

        target=benchmark_worker,

        args=(

            model_name,

            sample_size,

            repetition,

            str(output_dir),

            args.skip_dbcv,

            result_queue
        )
    )

    worker.start()

    start_time = time.monotonic()

    termination_reason = None

    result = None

    try:

        while True:

            try:

                result = result_queue.get(
                    timeout=0.05
                )

                break

            except queue.Empty:

                pass

            if not worker.is_alive():

                try:

                    result = result_queue.get(
                        timeout=2
                    )

                except queue.Empty:

                    termination_reason = (

                        "Worker exited without result. "

                        f"Exit code: {worker.exitcode}"
                    )

                break

            elapsed = (

                time.monotonic()

                - start_time
            )

            if elapsed > args.timeout_seconds:

                termination_reason = "Timeout"

                break

            try:

                worker_memory = (

                    psutil.Process(worker.pid)

                    .memory_info().rss
                )

                if (

                    worker_memory

                    > args.host_limit_gib * GIB
                ):

                    termination_reason = (
                        "Host process memory limit exceeded"
                    )

                    break

            except (

                psutil.NoSuchProcess,

                psutil.AccessDenied
            ):

                pass

            if (

                psutil.virtual_memory().available

                < args.min_free_ram_gib * GIB
            ):

                termination_reason = (
                    "Insufficient available system RAM"
                )

                break

        if result is None:

            result = {

                "Model": model_name,

                "Records": sample_size,

                "Repetition": repetition,

                "Status": (

                    termination_reason

                    or "Unknown worker error"
                )
            }

        return result

    finally:

        worker.join(

            timeout=5

            if result and not termination_reason

            else 0.1
        )

        if worker.is_alive():

            worker.terminate()

            worker.join(timeout=5)

        if worker.is_alive():

            worker.kill()

            worker.join()

        result_queue.close()

        result_queue.join_thread()


# ============================================================
# 9. AGGREGATE BENCHMARK RESULTS
# ============================================================

def aggregate_results(

    results,

    output_dir,

    args
):

    from sklearn.metrics import adjusted_rand_score

    results_df = pd.DataFrame(results)

    results_df.to_csv(

        output_dir
        / "38_GPU_HDBSCAN_All_Runs.csv",

        index=False
    )

    completed = results_df[

        results_df["Status"] == "Completed"

    ].copy()

    summary_fields = {

        "Median_Training_Time_Seconds": (
            "Training_Time_Seconds",
            "median"
        ),

        "Median_Peak_RSS_MiB": (
            "Peak_Process_RSS_MiB",
            "median"
        ),

        "Median_Training_Throughput": (
            "Training_Throughput_Records_Per_Second",
            "median"
        ),

        "Median_Fit_And_Transfers_Seconds": (
            "Fit_And_Transfers_Seconds",
            "median"
        ),

        "Median_Host_to_Device_Seconds": (
            "Host_to_Device_Seconds",
            "median"
        ),

        "Median_Device_to_Host_Seconds": (
            "Device_to_Host_Seconds",
            "median"
        ),

        "Median_GPU_Device_Used_VRAM_Peak_MiB": (
            "GPU_Device_Used_VRAM_Peak_MiB",
            "median"
        ),

        "Median_GPU_Device_Used_VRAM_Increase_MiB": (
            "GPU_Device_Used_VRAM_Increase_MiB",
            "median"
        ),

        "Clusters": (
            "Clusters",
            "median"
        ),

        "Noise_Percentage": (
            "Noise_Percentage",
            "median"
        ),

        "Silhouette": (
            "Silhouette",
            "first"
        ),

        "Sampled_DBCV": (
            "Sampled_DBCV",
            "first"
        )
    }

    if completed.empty:

        summary = pd.DataFrame(

            columns=[

                "Model",

                "Records",

                "Completed_Runs",

                *summary_fields
            ]
        )

    else:

        for source_column, _ in summary_fields.values():

            if source_column not in completed.columns:

                completed[source_column] = np.nan

        summary = (

            completed.groupby(

                ["Model", "Records"],

                as_index=False

            ).agg(

                Completed_Runs=(

                    "Repetition",

                    "count"
                ),

                **summary_fields
            )
        )

        summary = summary.sort_values(

            ["Records", "Model"]
        )

    summary.to_csv(

        output_dir
        / "39_GPU_HDBSCAN_Summary.csv",

        index=False
    )

    # ========================================================
    # CPU-GPU PERFORMANCE COMPARISON
    # ========================================================

    comparison_results = []

    for sample_size in args.sizes:

        cpu = summary[

            (summary["Model"] == "CPU_HDBSCAN")

            &

            (summary["Records"] == sample_size)
        ]

        gpu = summary[

            (summary["Model"] == "GPU_HDBSCAN")

            &

            (summary["Records"] == sample_size)
        ]

        cpu_runs = (

            int(cpu.iloc[0]["Completed_Runs"])

            if not cpu.empty

            else 0
        )

        gpu_runs = (

            int(gpu.iloc[0]["Completed_Runs"])

            if not gpu.empty

            else 0
        )

        comparison = {

            "Records": sample_size,

            "CPU_Completed_Runs": cpu_runs,

            "GPU_Completed_Runs": gpu_runs,

            "Comparison_Status": (
                "No complete matched CPU-GPU pair"
            )
        }

        if (

            not cpu.empty

            and not gpu.empty

            and cpu_runs == args.repeats

            and gpu_runs == args.repeats
        ):

            cpu_row = cpu.iloc[0]

            gpu_row = gpu.iloc[0]

            cpu_time = cpu_row[
                "Median_Training_Time_Seconds"
            ]

            gpu_time = gpu_row[
                "Median_Training_Time_Seconds"
            ]

            gpu_total_time = gpu_row[
                "Median_Fit_And_Transfers_Seconds"
            ]

            comparison.update({

                "Comparison_Status": (

                    "Smoke test only"

                    if args.smoke

                    else "Completed"
                ),

                "CPU_Median_Fit_Seconds": cpu_time,

                "GPU_Median_Fit_Seconds": gpu_time,

                "GPU_Median_Fit_And_Transfers_Seconds": (
                    gpu_total_time
                ),

                "Fit_Speedup_CPU_over_GPU": (

                    cpu_time / gpu_time

                    if not args.smoke

                    else np.nan
                ),

                "Fit_And_Transfers_Speedup": (

                    cpu_time / gpu_total_time

                    if not args.smoke

                    else np.nan
                ),

                "CPU_Noise_Percentage": cpu_row[
                    "Noise_Percentage"
                ],

                "GPU_Noise_Percentage": gpu_row[
                    "Noise_Percentage"
                ],

                "GPU_Minus_CPU_Noise_PP": (

                    gpu_row["Noise_Percentage"]

                    - cpu_row["Noise_Percentage"]
                )
            })

            # CPU-GPU clustering agreement

            cpu_labels_file = (

                output_dir

                / f"CPU_HDBSCAN_{sample_size}_Labels.npy"
            )

            gpu_labels_file = (

                output_dir

                / f"GPU_HDBSCAN_{sample_size}_Labels.npy"
            )

            if (

                cpu_labels_file.exists()

                and gpu_labels_file.exists()
            ):

                cpu_labels = np.load(
                    cpu_labels_file,
                    allow_pickle=False
                )

                gpu_labels = np.load(
                    gpu_labels_file,
                    allow_pickle=False
                )

                joint_clustered = (

                    (cpu_labels != -1)

                    &

                    (gpu_labels != -1)
                )

                union_clustered = (

                    (cpu_labels != -1)

                    |

                    (gpu_labels != -1)
                )

                ari_all = adjusted_rand_score(

                    cpu_labels,

                    gpu_labels
                )

                if (

                    joint_clustered.sum() >= 2

                    and len(
                        np.unique(
                            cpu_labels[joint_clustered]
                        )
                    ) >= 2

                    and len(
                        np.unique(
                            gpu_labels[joint_clustered]
                        )
                    ) >= 2
                ):

                    ari_joint = adjusted_rand_score(

                        cpu_labels[joint_clustered],

                        gpu_labels[joint_clustered]
                    )

                else:

                    ari_joint = np.nan

                if union_clustered.sum() > 0:

                    clustered_jaccard = (

                        joint_clustered.sum()

                        / union_clustered.sum()
                    )

                else:

                    clustered_jaccard = np.nan

                comparison.update({

                    "ARI_All": ari_all,

                    "ARI_Joint_Clustered": ari_joint,

                    "Clustered_Jaccard": clustered_jaccard,

                    "Joint_Clustered_Records": int(
                        joint_clustered.sum()
                    )
                })

        comparison_results.append(
            comparison
        )

    comparison_df = pd.DataFrame(
        comparison_results
    )

    comparison_df.to_csv(

        output_dir

        / "40_CPU_GPU_HDBSCAN_Comparison.csv",

        index=False
    )

    return summary, comparison_df


# ============================================================
# 10. MAIN BENCHMARK EXPERIMENT
# ============================================================

def main():

    args = parse_arguments()

    print("=" * 70)

    print("STAGE 7B: CPU-GPU HDBSCAN BENCHMARK")

    print("=" * 70)

    original_configuration, matrix_hash = (
        verify_input()
    )

    hardware = get_hardware_information()

    mode = (

        "SMOKE"

        if args.smoke

        else "BENCHMARK"
    )

    timestamp = datetime.now(

        timezone.utc

    ).strftime(

        "%Y%m%dT%H%M%S_%fZ"
    )

    output_dir = (

        OUTPUT_ROOT

        / f"{mode}_{timestamp}"
    )

    output_dir.mkdir(

        parents=True,

        exist_ok=False
    )

    print("\nHARDWARE INFORMATION")

    print("-" * 70)

    for key, value in hardware.items():

        print(f"{key}: {value}")

    print("\nEXPERIMENT CONFIGURATION")

    print("-" * 70)

    print("Mode:", mode)

    print("Feature configuration: W09")

    print("Minimum cluster size: 50")

    print("Minimum samples: 5")

    print("Cluster selection method: EOM")

    print("CPU Threads: 1")

    print("Sample sizes:", args.sizes)

    print("Repetitions:", args.repeats)

    print("GPU-only mode:", args.gpu_only)

    metadata = {

        "Mode": mode,

        "UTC_Start": timestamp,

        "Feature_Matrix_SHA256": matrix_hash,

        "Original_Stage_7A_Configuration": (
            original_configuration
        ),

        "HDBSCAN_Parameters": HDBSCAN_PARAMETERS,

        "CPU_Threads": 1,

        "GPU_Graph_Algorithm": "brute_force",

        "Sample_Sizes": args.sizes,

        "Repetitions": args.repeats,

        "GPU_Only": args.gpu_only,

        "CPU_Max_Records": args.cpu_max_records,

        "Worker_Timeout_Seconds": args.timeout_seconds,

        "Host_Memory_Limit_GiB": args.host_limit_gib,

        "Minimum_Free_RAM_GiB": args.min_free_ram_gib,

        "GPU_Timing": (
            "Synchronized device fit; "
            "host-device transfers measured separately"
        ),

        "VRAM_Metric": (
            "Sampled device-wide memory from NVML; "
            "not per-process VRAM"
        ),

        "Hardware": hardware
    }

    with open(

        output_dir
        / "GPU_Benchmark_Configuration.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            metadata,

            file,

            indent=4
        )

    context = mp.get_context("spawn")

    results = []

    failed_models = set()

    experiment_start = time.perf_counter()

    for sample_size in args.sizes:

        print("\n" + "=" * 70)

        print(
            f"BENCHMARK SIZE: {sample_size:,}"
        )

        print("=" * 70)

        for model_name in [

            "CPU_HDBSCAN",

            "GPU_HDBSCAN"
        ]:

            if model_name == "CPU_HDBSCAN":

                if args.gpu_only:

                    continue

                if sample_size > args.cpu_max_records:

                    continue

            if model_name in failed_models:

                results.append({

                    "Model": model_name,

                    "Records": sample_size,

                    "Repetition": 0,

                    "Status": (

                        "Skipped after previous failed run"
                    )
                })

                pd.DataFrame(results).to_csv(

                    output_dir

                    / "38_GPU_HDBSCAN_All_Runs.csv",

                    index=False
                )

                continue

            for repetition in range(

                1,

                args.repeats + 1
            ):

                print(

                    f"\n{model_name} | "

                    f"N={sample_size:,} | "

                    f"Run {repetition}/{args.repeats}",

                    flush=True
                )

                result = run_protected(

                    context,

                    model_name,

                    sample_size,

                    repetition,

                    output_dir,

                    args
                )

                results.append(result)

                print(

                    "Status:",

                    result["Status"],

                    flush=True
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

                    if model_name == "GPU_HDBSCAN":

                        print(

                            "Host-to-device seconds:",

                            round(

                                result[
                                    "Host_to_Device_Seconds"
                                ],

                                6
                            )
                        )

                        print(

                            "Peak device VRAM (MiB):",

                            result[
                                "GPU_Device_Used_VRAM_Peak_MiB"
                            ]
                        )

                pd.DataFrame(results).to_csv(

                    output_dir

                    / "38_GPU_HDBSCAN_All_Runs.csv",

                    index=False
                )

                if result["Status"] != "Completed":

                    failed_models.add(
                        model_name
                    )

                    print(

                        "Remaining runs for this model "

                        "cancelled for safety."
                    )

                    break

    # ========================================================
    # FINAL BENCHMARK SUMMARY
    # ========================================================

    summary, comparison = aggregate_results(

        results,

        output_dir,

        args
    )

    print("\n" + "=" * 70)

    print("FINAL CPU-GPU HDBSCAN SUMMARY")

    print("=" * 70)

    print(
        summary.to_string(index=False)
    )

    print("\n" + "=" * 70)

    print("CPU-GPU PERFORMANCE COMPARISON")

    print("=" * 70)

    print(
        comparison.to_string(index=False)
    )

    total_runtime = (

        time.perf_counter()

        - experiment_start
    )

    print(

        "\nTotal runtime:",

        round(total_runtime, 2),

        "seconds"
    )

    print("\nResults saved to:")

    print(output_dir)

    gpu_completed = any(

        row["Model"] == "GPU_HDBSCAN"

        and row["Status"] == "Completed"

        for row in results
    )

    if not gpu_completed:

        print(

            "\nGPU BENCHMARK FAILED. "

            "No GPU speedup established."
        )

        return 1

    if any(

        row["Status"] != "Completed"

        for row in results
    ):

        print(

            "\nPARTIAL COMPLETION. "

            "Review individual run statuses."
        )

        return 2

    if args.smoke:

        print(

            "\nSUCCESS: GPU SMOKE TEST COMPLETED."
        )

    else:

        print(

            "\nSUCCESS: STAGE 7B COMPLETED."
        )

    return 0


# ============================================================
# 11. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    mp.freeze_support()

    raise SystemExit(main())