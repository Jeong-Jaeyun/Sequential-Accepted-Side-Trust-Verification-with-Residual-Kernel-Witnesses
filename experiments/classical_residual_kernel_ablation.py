from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.qstw_native_witness_stack_eval import (
    RESIDUAL_COLUMNS,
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


def _topk_mean(kernel: np.ndarray, top_k: int) -> np.ndarray:
    if kernel.ndim != 2 or kernel.shape[1] == 0:
        return np.full(kernel.shape[0], np.nan, dtype=float)
    k = min(max(1, int(top_k)), int(kernel.shape[1]))
    top = np.partition(kernel, kth=kernel.shape[1] - k, axis=1)[:, -k:]
    return np.clip(top.mean(axis=1), 0.0, 1.0)


def _median_rbf_gamma(reference: np.ndarray) -> float:
    if reference.shape[0] < 2:
        return 1.0
    diffs = reference[:, None, :] - reference[None, :, :]
    dist2 = np.sum(diffs * diffs, axis=2)
    vals = dist2[np.triu_indices_from(dist2, k=1)]
    vals = vals[np.isfinite(vals) & (vals > 1.0e-12)]
    if vals.size == 0:
        return 1.0
    return float(math.log(2.0) / np.median(vals))


def _rbf_scores(matrix: np.ndarray, prototypes: np.ndarray, *, top_k: int) -> np.ndarray:
    gamma = _median_rbf_gamma(prototypes)
    dist2 = np.sum((matrix[:, None, :] - prototypes[None, :, :]) ** 2, axis=2)
    return _topk_mean(np.exp(-gamma * dist2), top_k)


def _mahalanobis_scores(
    matrix: np.ndarray,
    prototypes: np.ndarray,
    reference: np.ndarray,
    *,
    top_k: int,
    ridge: float = 1.0e-3,
) -> np.ndarray:
    cov = np.cov(reference, rowvar=False)
    if cov.ndim == 0:
        cov = np.asarray([[float(cov)]])
    cov = cov + np.eye(cov.shape[0]) * float(ridge)
    inv_cov = np.linalg.pinv(cov)
    diff = matrix[:, None, :] - prototypes[None, :, :]
    dist2 = np.einsum("nkd,df,nkf->nk", diff, inv_cov, diff)
    dist2 = np.clip(dist2 / max(1, matrix.shape[1]), 0.0, 700.0)
    return _topk_mean(np.exp(-0.5 * dist2), top_k)


def _wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return (float("nan"), float("nan"))
    p = successes / total
    denom = 1.0 + (z * z / total)
    center = (p + z * z / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z * z / (4.0 * total * total)))
    return (max(0.0, center - half), min(1.0, center + half))


def _evaluate_scores(
    *,
    variant: str,
    method: str,
    score: np.ndarray,
    df: pd.DataFrame,
    q_values: Iterable[float],
) -> list[dict[str, object]]:
    base_accept = _bool_col(df, "base_accept").to_numpy(dtype=bool)
    source_attack = _source_attack_mask(df).to_numpy(dtype=bool)
    accepted_attack = base_accept & source_attack & np.isfinite(score)
    accepted_benign = base_accept & ~source_attack & np.isfinite(score)
    rows: list[dict[str, object]] = []
    benign_scores = score[accepted_benign]
    for q in q_values:
        threshold = float(np.quantile(benign_scores, float(q)))
        veto = np.isfinite(score) & (score <= threshold)
        attack_before = int(accepted_attack.sum())
        benign_before = int(accepted_benign.sum())
        attack_veto = int((veto & accepted_attack).sum())
        benign_veto = int((veto & accepted_benign).sum())
        atk_ci = _wilson_interval(attack_veto, attack_before)
        ben_ci = _wilson_interval(benign_veto, benign_before)
        rows.append(
            {
                "variant": variant,
                "method": method,
                "q": float(q),
                "threshold": threshold,
                "attack_before": attack_before,
                "attack_veto": attack_veto,
                "attack_veto_rate": attack_veto / attack_before if attack_before else float("nan"),
                "attack_veto_ci95_low": atk_ci[0],
                "attack_veto_ci95_high": atk_ci[1],
                "remaining_false_trust": attack_before - attack_veto,
                "benign_before": benign_before,
                "benign_veto": benign_veto,
                "benign_cost": benign_veto / benign_before if benign_before else float("nan"),
                "benign_cost_ci95_low": ben_ci[0],
                "benign_cost_ci95_high": ben_ci[1],
            }
        )
    return rows


def _exact_mcnemar_p(n01: int, n10: int) -> float:
    n = int(n01) + int(n10)
    if n <= 0:
        return 1.0
    lo = min(int(n01), int(n10))
    prob = sum(math.comb(n, k) for k in range(0, lo + 1)) / (2.0**n)
    return min(1.0, 2.0 * prob)


def _paired_rows(variant: str, df: pd.DataFrame, q_values: Iterable[float]) -> list[dict[str, object]]:
    scores_path = Path("results/qstw_native/qstw_native_witness_stack_scores.csv")
    eval_path = Path("results/qstw_native/qstw_native_witness_stack_eval.csv")
    scores = pd.read_csv(scores_path)
    evals = pd.read_csv(eval_path)
    scores = scores[scores["variant"] == variant].copy()
    base_accept = _bool_col(df, "base_accept").to_numpy(dtype=bool)
    source_attack = _source_attack_mask(df).to_numpy(dtype=bool)
    accepted_attack = base_accept & source_attack
    rows: list[dict[str, object]] = []
    for q in q_values:
        thresh_row = evals[
            (evals["variant"] == variant)
            & (evals["component"] == "static_qrkw")
            & (pd.to_numeric(evals["q"], errors="coerce") == float(q))
        ]
        if thresh_row.empty:
            continue
        static_threshold = float(thresh_row.iloc[0]["risk_threshold"])
        static_veto = pd.to_numeric(scores["static_qrkw_risk"], errors="coerce").to_numpy(float) >= static_threshold
        q_col = f"budgeted_qstw_gate_q{str(q).replace('.', '_')}_veto"
        qstw_veto = pd.to_numeric(scores[q_col], errors="coerce").fillna(0).to_numpy(float) > 0
        if len(static_veto) != len(accepted_attack):
            continue
        static_attack = static_veto & accepted_attack
        qstw_attack = qstw_veto & accepted_attack
        n01 = int((~static_attack & qstw_attack & accepted_attack).sum())
        n10 = int((static_attack & ~qstw_attack & accepted_attack).sum())
        rows.append(
            {
                "variant": variant,
                "q": float(q),
                "comparison": "static_qrkw_vs_budgeted_qstw_on_accepted_attack",
                "qrkw_only_attack_veto": n10,
                "qstw_only_attack_veto": n01,
                "discordant_pairs": n01 + n10,
                "exact_mcnemar_p": _exact_mcnemar_p(n01, n10),
            }
        )
    return rows


def _benchmark_rows(variant: str, matrix: np.ndarray, prototypes: np.ndarray, *, repeats: int = 5) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for method, func in [
        ("QRKW exact statevector kernel", lambda: _kernel_scores(matrix, prototypes, top_k=5, power=1.0)),
        ("Classical RBF top-k kernel", lambda: _rbf_scores(matrix, prototypes, top_k=5)),
        ("Classical Mahalanobis top-k kernel", lambda: _mahalanobis_scores(matrix, prototypes, prototypes, top_k=5)),
    ]:
        timings = []
        for _ in range(max(1, int(repeats))):
            start = time.perf_counter()
            values = func()
            elapsed = time.perf_counter() - start
            timings.append(elapsed / max(1, len(values)))
        rows.append(
            {
                "variant": variant,
                "method": method,
                "windows": int(matrix.shape[0]),
                "residual_dim": int(matrix.shape[1]),
                "prototypes": int(prototypes.shape[0]),
                "mean_ms_per_window": float(np.mean(timings) * 1000.0),
                "std_ms_per_window": float(np.std(timings) * 1000.0),
            }
        )
    return rows


def run(out_dir: Path) -> None:
    q_values = [0.03, 0.05]
    ablation_rows: list[dict[str, object]] = []
    paired: list[dict[str, object]] = []
    benchmark: list[dict[str, object]] = []

    for variant, path in VARIANTS.items():
        df = pd.read_csv(path)
        residual = _residual_matrix(df)
        compatibility = 1.0 - residual
        base_accept = _bool_col(df, "base_accept").to_numpy(dtype=bool)
        source_attack = _source_attack_mask(df).to_numpy(dtype=bool)
        accepted_benign = base_accept & ~source_attack
        benign_matrix = compatibility[accepted_benign]
        proto_idx = _select_prototypes(benign_matrix, 32)
        prototypes = benign_matrix[proto_idx]

        score_map = {
            "QRKW": pd.to_numeric(df["qrkw_score"], errors="coerce").to_numpy(float),
            "Classical RBF": _rbf_scores(compatibility, prototypes, top_k=5),
            "Classical Mahalanobis": _mahalanobis_scores(compatibility, prototypes, benign_matrix, top_k=5),
        }
        for method, score in score_map.items():
            ablation_rows.extend(_evaluate_scores(variant=variant, method=method, score=score, df=df, q_values=q_values))
        paired.extend(_paired_rows(variant, df, q_values))
        benchmark.extend(_benchmark_rows(variant, compatibility[base_accept], prototypes))

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ablation_rows).to_csv(out_dir / "cicapt_classical_kernel_ablation.csv", index=False)
    pd.DataFrame(paired).to_csv(out_dir / "cicapt_qrkw_qstw_mcnemar.csv", index=False)
    pd.DataFrame(benchmark).to_csv(out_dir / "cicapt_kernel_runtime_microbenchmark.csv", index=False)
    print(f"saved: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Classical residual kernel ablations for accepted-side QRKW/QSTW.")
    parser.add_argument("--out-dir", default="results/experiments/05_classical_residual_kernel_ablation")
    args = parser.parse_args()
    run(Path(args.out_dir))


if __name__ == "__main__":
    main()
