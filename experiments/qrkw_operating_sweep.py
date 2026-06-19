from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd

from qbm.backend.qrkw import QuantumResidualKernelWitnessScorer
from qbm.train import load_config


ATTACKS = ("A0", "A4P", "A5")


def _parse_float_list(value: str) -> List[float]:
    return [float(item.strip()) for item in str(value).split(",") if item.strip()]


def _parse_int_list(value: str) -> List[int]:
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def _bool_series(df: pd.DataFrame, column: str, *, default: float = 0.0) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=float) > 0.5
    return pd.to_numeric(df[column], errors="coerce").fillna(default) > 0.5


def _numeric_series(df: pd.DataFrame, column: str, *, default: float = 0.0) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce").fillna(default)


def _prepare_for_scoring(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["base_accept"] = _bool_series(out, "final_decision").astype(float)
    return out


def _score_rows(scorer: QuantumResidualKernelWitnessScorer, df: pd.DataFrame) -> np.ndarray:
    if df.empty:
        return np.asarray([], dtype=float)
    scores = scorer.score_many([dict(row) for _, row in df.iterrows()])
    return np.asarray([float(item.get("q_score", np.nan)) for item in scores], dtype=float)


def _render_markdown_table(headers: List[str], rows: Iterable[List[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def _build_scorer(base_cfg: Dict[str, Any], *, num_prototypes: int, top_k: int, kernel_power: float) -> QuantumResidualKernelWitnessScorer:
    qcfg = dict(base_cfg.get("qbm", {}))
    qcfg.update(dict(base_cfg.get("qrkw", {})))
    qcfg["qrkw_num_prototypes"] = int(num_prototypes)
    qcfg["qrkw_top_k"] = int(top_k)
    qcfg["qrkw_kernel_power"] = float(kernel_power)
    qcfg["qrkw_backend_mode"] = "exact_state"
    return QuantumResidualKernelWitnessScorer(qcfg, shots=int(qcfg.get("shots", 2048)))


def _metrics_for_attack(
    *,
    attack_id: str,
    df: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    pre_accept = _bool_series(df, "final_decision")
    malicious = _bool_series(df, "malicious_visible")
    benign = ~malicious
    qrkw_veto = pd.Series(scores < threshold, index=df.index)

    accepted_attack_before = int((pre_accept & malicious).sum())
    attack_vetoed = int((pre_accept & malicious & qrkw_veto).sum())
    remaining_false_trust = int((pre_accept & malicious & ~qrkw_veto).sum())
    accepted_benign_before = int((pre_accept & benign).sum())
    benign_vetoed = int((pre_accept & benign & qrkw_veto).sum())
    benign_remaining = int((pre_accept & benign & ~qrkw_veto).sum())

    candidate_attack = int((_numeric_series(df, "false_trust_candidate") > 0.0).sum())
    if candidate_attack <= 0:
        candidate_attack = int(malicious.sum())

    return {
        "attack_id": attack_id,
        "threshold": float(threshold),
        "accepted_attack_before_qrkw": accepted_attack_before,
        "attack_vetoed_by_qrkw": attack_vetoed,
        "remaining_false_trust": remaining_false_trust,
        "attack_veto_rate_given_accepted": float(attack_vetoed / accepted_attack_before) if accepted_attack_before else float("nan"),
        "remaining_false_trust_rate_given_candidates": float(remaining_false_trust / candidate_attack) if candidate_attack else 0.0,
        "accepted_benign_before_qrkw": accepted_benign_before,
        "benign_vetoed_by_qrkw": benign_vetoed,
        "benign_remaining_after_qrkw": benign_remaining,
        "benign_acceptance_cost": float(benign_vetoed / accepted_benign_before) if accepted_benign_before else float("nan"),
        "score_mean_accepted": float(np.nanmean(scores[pre_accept.to_numpy()])) if pre_accept.any() else float("nan"),
        "score_min_accepted": float(np.nanmin(scores[pre_accept.to_numpy()])) if pre_accept.any() else float("nan"),
    }


def run_sweep(
    *,
    config_path: str,
    paths: Dict[str, Path],
    quantiles: List[float],
    prototype_counts: List[int],
    top_ks: List[int],
    kernel_powers: List[float],
    output_dir: Path,
    label: str,
) -> pd.DataFrame:
    cfg = load_config(config_path)
    frames = {attack_id: _prepare_for_scoring(pd.read_csv(path)) for attack_id, path in paths.items()}
    a0 = frames["A0"]
    a0_accept_benign = a0[_bool_series(a0, "final_decision") & (~_bool_series(a0, "malicious_visible"))].copy()
    if a0_accept_benign.empty:
        raise ValueError("No accepted benign A0 rows were available for QRKW calibration.")
    a0_accept_benign["base_accept"] = 1.0

    rows: List[Dict[str, Any]] = []
    for num_prototypes in prototype_counts:
        for top_k in top_ks:
            for kernel_power in kernel_powers:
                scorer = _build_scorer(
                    cfg,
                    num_prototypes=num_prototypes,
                    top_k=top_k,
                    kernel_power=kernel_power,
                )
                artifact = scorer.fit_prototypes_from_records(a0_accept_benign, stage="accepted_only")
                scorer.apply_calibration(artifact)

                scored = {
                    attack_id: _score_rows(scorer, df)
                    for attack_id, df in frames.items()
                }
                a0_scores = scored["A0"][_bool_series(frames["A0"], "final_decision").to_numpy()]
                a0_scores = a0_scores[np.isfinite(a0_scores)]
                if a0_scores.size == 0:
                    continue

                for quantile in quantiles:
                    threshold = float(np.quantile(a0_scores, float(quantile)))
                    combo_metrics = []
                    for attack_id in ATTACKS:
                        metrics = _metrics_for_attack(
                            attack_id=attack_id,
                            df=frames[attack_id],
                            scores=scored[attack_id],
                            threshold=threshold,
                        )
                        metrics.update(
                            {
                                "quantile": float(quantile),
                                "num_prototypes": int(num_prototypes),
                                "top_k": int(top_k),
                                "kernel_power": float(kernel_power),
                                "prototype_count_fitted": int(len(artifact.get("qrkw_prototypes", []))),
                            }
                        )
                        rows.append(metrics)
                        combo_metrics.append(metrics)

                    a0_metric = next(item for item in combo_metrics if item["attack_id"] == "A0")
                    attack_metrics = [item for item in combo_metrics if item["attack_id"] in {"A4P", "A5"}]
                    for metrics in combo_metrics:
                        metrics["a0_benign_acceptance_cost"] = float(a0_metric["benign_acceptance_cost"])
                        metrics["target_cost_ok_2_to_5pct"] = bool(0.02 <= float(a0_metric["benign_acceptance_cost"]) <= 0.05)
                        metrics["attack_remaining_false_trust_total"] = int(
                            sum(int(item["remaining_false_trust"]) for item in attack_metrics)
                        )
                        metrics["attack_vetoed_total"] = int(sum(int(item["attack_vetoed_by_qrkw"]) for item in attack_metrics))

    out = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{label}" if label else ""
    sweep_csv = output_dir / f"qrkw_operating_sweep{suffix}.csv"
    out.to_csv(sweep_csv, index=False)

    combo = (
        out[out["attack_id"].isin(["A4P", "A5"])]
        .groupby(["quantile", "num_prototypes", "top_k", "kernel_power"], as_index=False)
        .agg(
            remaining_false_trust_total=("remaining_false_trust", "sum"),
            attack_vetoed_total=("attack_vetoed_by_qrkw", "sum"),
            accepted_attack_before_total=("accepted_attack_before_qrkw", "sum"),
            a0_benign_acceptance_cost=("a0_benign_acceptance_cost", "first"),
            target_cost_ok_2_to_5pct=("target_cost_ok_2_to_5pct", "first"),
        )
    )
    combo["attack_veto_rate_given_accepted"] = combo["attack_vetoed_total"] / combo["accepted_attack_before_total"].replace(0, np.nan)
    combo = combo.sort_values(
        ["target_cost_ok_2_to_5pct", "remaining_false_trust_total", "a0_benign_acceptance_cost", "attack_vetoed_total"],
        ascending=[False, True, True, False],
    ).reset_index(drop=True)
    combo_csv = output_dir / f"qrkw_operating_sweep_ranked{suffix}.csv"
    combo.to_csv(combo_csv, index=False)

    md_path = output_dir / f"qrkw_operating_sweep_top{suffix}.md"
    top = combo.head(15).copy()
    md_path.write_text(
        _render_markdown_table(
            [
                "q",
                "prototypes",
                "top-k",
                "power",
                "A0 cost",
                "Attack veto",
                "Remaining FT",
                "Cost OK",
            ],
            [
                [
                    f"{float(row['quantile']):.3f}",
                    str(int(row["num_prototypes"])),
                    str(int(row["top_k"])),
                    f"{float(row['kernel_power']):.1f}",
                    f"{float(row['a0_benign_acceptance_cost']):.4f}",
                    f"{float(row['attack_veto_rate_given_accepted']):.4f}",
                    str(int(row["remaining_false_trust_total"])),
                    str(bool(row["target_cost_ok_2_to_5pct"])),
                ]
                for _, row in top.iterrows()
            ],
        ),
        encoding="utf-8",
    )
    print(f"saved: {sweep_csv}")
    print(f"saved: {combo_csv}")
    print(f"saved: {md_path}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline QRKW operating-point sweep over accepted S3+StrongQ rows.")
    parser.add_argument("--config", default="configs/experiments/qrkw_remake.yaml", help="Configuration YAML.")
    parser.add_argument("--a0", default="results/tables/sim_S3_A0_s3_strongq.csv", help="S3+StrongQ A0 CSV.")
    parser.add_argument("--a4p", default="results/tables/sim_S3_A4P_s3_strongq.csv", help="S3+StrongQ A4P CSV.")
    parser.add_argument("--a5", default="results/tables/sim_S3_A5_s3_strongq.csv", help="S3+StrongQ A5 CSV.")
    parser.add_argument("--quantiles", default="0.001,0.005,0.01,0.02,0.05", help="Comma-separated benign quantiles.")
    parser.add_argument("--num-prototypes", default="16,32,64", help="Comma-separated prototype counts.")
    parser.add_argument("--top-k", default="3,5,8", help="Comma-separated top-k values.")
    parser.add_argument("--kernel-power", default="1,2", help="Comma-separated kernel powers.")
    parser.add_argument("--output-dir", default="results/tables", help="Output directory.")
    parser.add_argument("--label", default="ais_300w", help="Output suffix label.")
    args = parser.parse_args()

    run_sweep(
        config_path=str(args.config),
        paths={"A0": Path(args.a0), "A4P": Path(args.a4p), "A5": Path(args.a5)},
        quantiles=_parse_float_list(args.quantiles),
        prototype_counts=_parse_int_list(args.num_prototypes),
        top_ks=_parse_int_list(args.top_k),
        kernel_powers=_parse_float_list(args.kernel_power),
        output_dir=Path(args.output_dir),
        label=str(args.label).strip(),
    )


if __name__ == "__main__":
    main()
