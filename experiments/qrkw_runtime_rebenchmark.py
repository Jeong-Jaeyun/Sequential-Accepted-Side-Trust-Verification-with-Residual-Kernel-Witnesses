from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.classical_residual_kernel_ablation import (  # noqa: E402
    _mahalanobis_scores,
    _rbf_scores,
)
from experiments.qstw_native_witness_stack_eval import (  # noqa: E402
    _bool_col,
    _kernel_scores,
    _residual_matrix,
    _select_prototypes,
    _source_attack_mask,
)


VARIANTS = {
    "provenance_30s_full": Path("results/cicapt_iiot_provenance_30s/tables/sim_S3_A0_s3_qrkw_strongq.csv"),
    "provenance_60s_full": Path("results/cicapt_iiot_provenance_60s/tables/sim_S3_A0_s3_qrkw_strongq.csv"),
}

KERNEL_LABELS = {
    "qrkw_statevector": "QRKW exact statevector",
    "rbf": "Classical RBF",
    "mahalanobis": "Classical Mahalanobis",
}


def _load_variant(path: Path) -> dict[str, np.ndarray]:
    df = pd.read_csv(path)
    residual = _residual_matrix(df)
    compatibility = 1.0 - residual
    base_accept = _bool_col(df, "base_accept").to_numpy(dtype=bool)
    source_attack = _source_attack_mask(df).to_numpy(dtype=bool)
    accepted = base_accept
    accepted_benign = base_accept & ~source_attack
    benign_matrix = compatibility[accepted_benign]
    proto_idx = _select_prototypes(benign_matrix, 32)
    prototypes = benign_matrix[proto_idx]
    return {
        "accepted_matrix": compatibility[accepted],
        "benign_matrix": benign_matrix,
        "prototypes": prototypes,
    }


def _kernel_fn(kernel_id: str, matrix: np.ndarray, prototypes: np.ndarray, benign_matrix: np.ndarray) -> Callable[[], np.ndarray]:
    if kernel_id == "qrkw_statevector":
        return lambda: _kernel_scores(matrix, prototypes, top_k=5, power=1.0)
    if kernel_id == "rbf":
        return lambda: _rbf_scores(matrix, prototypes, top_k=5)
    if kernel_id == "mahalanobis":
        return lambda: _mahalanobis_scores(matrix, prototypes, benign_matrix, top_k=5)
    raise KeyError(kernel_id)


def _measure_once(fn: Callable[[], np.ndarray], windows: int) -> float:
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        start = time.perf_counter_ns()
        values = fn()
        elapsed_ns = time.perf_counter_ns() - start
    finally:
        if gc_was_enabled:
            gc.enable()
    if len(values) != windows:
        raise RuntimeError(f"kernel returned {len(values)} scores for {windows} windows")
    return elapsed_ns / max(1, windows) / 1000.0


def _summarize(samples: list[float]) -> dict[str, float]:
    arr = np.asarray(samples, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    ci95 = 1.959963984540054 * std / float(np.sqrt(max(1, arr.size)))
    return {
        "mean_us_per_window": mean,
        "median_us_per_window": float(np.median(arr)),
        "p95_us_per_window": float(np.percentile(arr, 95)),
        "std_us_per_window": std,
        "ci95_halfwidth_us_per_window": float(ci95),
        "repeats": int(arr.size),
    }


def _benchmark(
    *,
    variant_data: dict[str, dict[str, np.ndarray]],
    matrix_key: str,
    out_scope: str,
    warmups: int,
    repeats: int,
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    kernels = ["qrkw_statevector", "rbf", "mahalanobis"]
    variants = ["provenance_30s_full", "provenance_60s_full"]
    samples: list[dict[str, object]] = []

    # Warm up every kernel/variant pair through the same batch path.
    for _ in range(warmups):
        for kernel_id in kernels:
            for variant in variants:
                data = variant_data[variant]
                matrix = data[matrix_key]
                fn = _kernel_fn(kernel_id, matrix, data["prototypes"], data["benign_matrix"])
                _ = fn()

    for repeat in range(repeats):
        variant_order = variants if repeat % 2 == 0 else list(reversed(variants))
        kernel_order = kernels[repeat % len(kernels) :] + kernels[: repeat % len(kernels)]
        for kernel_id in kernel_order:
            for variant in variant_order:
                data = variant_data[variant]
                matrix = data[matrix_key]
                fn = _kernel_fn(kernel_id, matrix, data["prototypes"], data["benign_matrix"])
                us_per_window = _measure_once(fn, int(matrix.shape[0]))
                samples.append(
                    {
                        "scope": out_scope,
                        "variant": variant,
                        "kernel_id": kernel_id,
                        "kernel": KERNEL_LABELS[kernel_id],
                        "repeat": repeat,
                        "seed": seed,
                        "windows": int(matrix.shape[0]),
                        "residual_dim": int(matrix.shape[1]),
                        "prototypes": int(data["prototypes"].shape[0]),
                        "top_k": 5,
                        "backend": "exact_statevector",
                        "us_per_window": us_per_window,
                    }
                )

    summary: list[dict[str, object]] = []
    sample_df = pd.DataFrame(samples)
    for (variant, kernel_id, kernel), group in sample_df.groupby(["variant", "kernel_id", "kernel"], sort=False):
        values = group["us_per_window"].astype(float).tolist()
        row: dict[str, object] = {
            "scope": out_scope,
            "variant": variant,
            "kernel_id": kernel_id,
            "kernel": kernel,
            "windows": int(group["windows"].iloc[0]),
            "residual_dim": int(group["residual_dim"].iloc[0]),
            "prototypes": int(group["prototypes"].iloc[0]),
            "top_k": int(group["top_k"].iloc[0]),
            "backend": str(group["backend"].iloc[0]),
            "warmups": int(warmups),
        }
        row.update(_summarize(values))
        summary.append(row)
    return samples, summary


def _make_subsamples(
    variant_data: dict[str, dict[str, np.ndarray]],
    *,
    seed: int,
    subsample_n: int | None,
) -> int:
    rng = np.random.default_rng(seed)
    min_n = min(int(data["accepted_matrix"].shape[0]) for data in variant_data.values())
    n = min_n if subsample_n is None else min(int(subsample_n), min_n)
    for data in variant_data.values():
        total = int(data["accepted_matrix"].shape[0])
        idx = rng.choice(total, size=n, replace=False)
        data["subsample_matrix"] = data["accepted_matrix"][np.sort(idx)]
    return n


def run(out_dir: Path, *, warmups: int, repeats: int, seed: int, subsample_n: int | None) -> None:
    variant_data = {variant: _load_variant(path) for variant, path in VARIANTS.items()}
    equal_n = _make_subsamples(variant_data, seed=seed, subsample_n=subsample_n)

    all_samples: list[dict[str, object]] = []
    all_summary: list[dict[str, object]] = []
    samples, summary = _benchmark(
        variant_data=variant_data,
        matrix_key="accepted_matrix",
        out_scope="full_accepted_set",
        warmups=warmups,
        repeats=repeats,
        seed=seed,
    )
    all_samples.extend(samples)
    all_summary.extend(summary)
    samples, summary = _benchmark(
        variant_data=variant_data,
        matrix_key="subsample_matrix",
        out_scope="equal_size_subsample",
        warmups=warmups,
        repeats=repeats,
        seed=seed,
    )
    all_samples.extend(samples)
    all_summary.extend(summary)

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_samples).to_csv(out_dir / "qrkw_runtime_rebenchmark_samples.csv", index=False)
    pd.DataFrame(all_summary).to_csv(out_dir / "qrkw_runtime_rebenchmark_summary.csv", index=False)
    pd.DataFrame([row for row in all_summary if row["scope"] == "full_accepted_set"]).to_csv(
        out_dir / "qrkw_runtime_rebenchmark_full.csv",
        index=False,
    )
    pd.DataFrame([row for row in all_summary if row["scope"] == "equal_size_subsample"]).to_csv(
        out_dir / "qrkw_runtime_rebenchmark_equal_subsample.csv",
        index=False,
    )
    meta = {
        "backend": "exact_statevector",
        "residual_dimension": 8,
        "prototype_count": 32,
        "top_k": 5,
        "warmups": warmups,
        "repeats": repeats,
        "seed": seed,
        "subsample_n": equal_n,
        "batch_mode": "single batch per accepted set or equal-size subsample",
        "variant_order": "alternating by repeat",
        "kernel_order": "rotated by repeat",
        "gc_disabled_during_timed_call": True,
    }
    (out_dir / "qrkw_runtime_rebenchmark_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebenchmark QRKW/RBF/Mahalanobis runtime with fixed harness.")
    parser.add_argument("--out-dir", default="results/experiments/06_qrkw_runtime_rebenchmark")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260618)
    parser.add_argument("--subsample-n", type=int, default=None)
    args = parser.parse_args()
    run(Path(args.out_dir), warmups=args.warmups, repeats=args.repeats, seed=args.seed, subsample_n=args.subsample_n)


if __name__ == "__main__":
    main()
