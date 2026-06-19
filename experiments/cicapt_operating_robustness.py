from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import qstw_native_witness_stack_eval as qstw
from experiments.classical_residual_kernel_ablation import (
    _mahalanobis_scores,
    _rbf_scores,
    _topk_mean,
)


MAIN_VARIANTS = {
    "provenance_30s_full": Path("results/cicapt_iiot_provenance_30s/tables/sim_S3_A0_s3_qrkw_strongq.csv"),
    "provenance_60s_full": Path("results/cicapt_iiot_provenance_60s/tables/sim_S3_A0_s3_qrkw_strongq.csv"),
}

COMPONENTS = (
    "static_qrkw",
    "temporal_qrkw",
    "accumulation",
    "contrastive_self_witness",
    "multiscale_fusion",
)


def _source_attack(df: pd.DataFrame) -> np.ndarray:
    return qstw._source_attack_mask(df).to_numpy(dtype=bool)


def _base_accept(df: pd.DataFrame) -> np.ndarray:
    return qstw._bool_col(df, "base_accept").to_numpy(dtype=bool)


def _format_q(q_value: float) -> str:
    return f"{float(q_value):.3f}".rstrip("0").rstrip(".").replace(".", "_")


def _qrkw_scores_from_states(
    states: np.ndarray,
    prototypes: np.ndarray,
    *,
    top_k: int = 5,
    power: float = 1.0,
) -> np.ndarray:
    if prototypes.size == 0:
        return np.full((states.shape[0],), np.nan, dtype=float)
    proto_states = qstw._quantum_states(prototypes)
    overlaps = states @ proto_states.conj().T
    kernels = np.clip(np.abs(overlaps) ** 2, 0.0, 1.0)
    if power != 1.0:
        kernels = np.power(kernels, float(power))
    return _topk_mean(kernels, top_k)


def _evaluate_lower_score(
    *,
    variant: str,
    method: str,
    score: np.ndarray,
    base_accept: np.ndarray,
    source_attack: np.ndarray,
    q_values: Iterable[float],
) -> list[dict[str, object]]:
    accepted_attack = base_accept & source_attack & np.isfinite(score)
    accepted_benign = base_accept & ~source_attack & np.isfinite(score)
    benign_scores = score[accepted_benign]
    rows: list[dict[str, object]] = []
    for q_value in q_values:
        if float(q_value) <= 0.0:
            veto = np.zeros_like(base_accept, dtype=bool)
            threshold = float("nan")
        else:
            threshold = float(np.quantile(benign_scores, float(q_value)))
            veto = np.isfinite(score) & (score <= threshold)
        rows.append(_summary_row(variant, method, q_value, threshold, veto, base_accept, source_attack))
    return rows


def _evaluate_upper_risk(
    *,
    variant: str,
    method: str,
    risk: np.ndarray,
    base_accept: np.ndarray,
    source_attack: np.ndarray,
    q_values: Iterable[float],
) -> list[dict[str, object]]:
    accepted_benign = base_accept & ~source_attack & np.isfinite(risk)
    benign_risk = risk[accepted_benign]
    rows: list[dict[str, object]] = []
    for q_value in q_values:
        if float(q_value) <= 0.0:
            veto = np.zeros_like(base_accept, dtype=bool)
            threshold = float("nan")
        else:
            threshold = float(np.quantile(benign_risk, 1.0 - float(q_value)))
            veto = np.isfinite(risk) & (risk >= threshold)
        rows.append(_summary_row(variant, method, q_value, threshold, veto, base_accept, source_attack))
    return rows


def _summary_row(
    variant: str,
    method: str,
    q_value: float,
    threshold: float | str,
    veto: np.ndarray,
    base_accept: np.ndarray,
    source_attack: np.ndarray,
) -> dict[str, object]:
    accepted_attack = base_accept & source_attack
    accepted_benign = base_accept & ~source_attack
    attack_before = int(accepted_attack.sum())
    benign_before = int(accepted_benign.sum())
    attack_veto = int((accepted_attack & veto).sum())
    benign_veto = int((accepted_benign & veto).sum())
    return {
        "variant": variant,
        "method": method,
        "q": float(q_value),
        "threshold": threshold,
        "attack_before": attack_before,
        "attack_veto": attack_veto,
        "attack_veto_rate": attack_veto / attack_before if attack_before else float("nan"),
        "remaining_false_trust": attack_before - attack_veto,
        "benign_before": benign_before,
        "benign_veto": benign_veto,
        "benign_cost": benign_veto / benign_before if benign_before else float("nan"),
    }


def _budgeted_gate_veto(
    risk_map: Mapping[str, np.ndarray],
    base_accept: np.ndarray,
    source_attack: np.ndarray,
    q_value: float,
) -> tuple[np.ndarray, str]:
    accepted_benign = base_accept & ~source_attack
    veto = np.zeros_like(base_accept, dtype=bool)
    thresholds: dict[str, float] = {}
    for component, budget in qstw._budget_for_q(float(q_value)).items():
        if budget <= 0.0 or component not in risk_map:
            continue
        risk = np.asarray(risk_map[component], dtype=float)
        benign_values = risk[accepted_benign & np.isfinite(risk)]
        if benign_values.size == 0:
            continue
        threshold = float(np.quantile(benign_values, 1.0 - float(budget)))
        veto |= np.isfinite(risk) & (risk >= threshold)
        thresholds[component] = threshold
    return veto, ";".join(f"{key}:{value:.6g}" for key, value in thresholds.items())


def _evaluate_budgeted_gate(
    *,
    variant: str,
    method: str,
    risk_map: Mapping[str, np.ndarray],
    base_accept: np.ndarray,
    source_attack: np.ndarray,
    q_values: Iterable[float],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for q_value in q_values:
        if float(q_value) <= 0.0:
            veto = np.zeros_like(base_accept, dtype=bool)
            threshold = ""
        else:
            veto, threshold = _budgeted_gate_veto(risk_map, base_accept, source_attack, float(q_value))
        rows.append(_summary_row(variant, method, q_value, threshold, veto, base_accept, source_attack))
    return rows


def _curve_summary(points: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (variant, method), sub in points.groupby(["variant", "method"], sort=False):
        sub = sub[np.isfinite(sub["benign_cost"]) & np.isfinite(sub["attack_veto_rate"])].copy()
        if sub.empty:
            continue
        q03 = sub.iloc[(sub["q"] - 0.03).abs().argsort()[:1]]
        q05 = sub.iloc[(sub["q"] - 0.05).abs().argsort()[:1]]
        under = sub[sub["benign_cost"] <= 0.0500001]
        x = sub["benign_cost"].to_numpy(dtype=float)
        y = sub["attack_veto_rate"].to_numpy(dtype=float)
        order = np.argsort(x)
        x = x[order]
        y = y[order]
        x = np.concatenate([[0.0], x])
        y = np.concatenate([[0.0], y])
        y = np.maximum.accumulate(y)
        keep = x <= 0.05
        x_clip = x[keep]
        y_clip = y[keep]
        if x_clip.size == 0 or x_clip[-1] < 0.05:
            y_at_005 = float(np.interp(0.05, x, y, left=0.0, right=y[-1]))
            x_clip = np.concatenate([x_clip, [0.05]])
            y_clip = np.concatenate([y_clip, [y_at_005]])
        pauc = float(np.trapezoid(y_clip, x_clip) / 0.05) if x_clip.size >= 2 else float("nan")
        best = under.sort_values(["attack_veto_rate", "benign_cost"], ascending=[False, True]).head(1)
        rows.append(
            {
                "variant": variant,
                "method": method,
                "pauc_avr_0_5_bcc": pauc,
                "mean_avr_qgrid_under_5_bcc": float(under["attack_veto_rate"].mean()) if not under.empty else float("nan"),
                "best_avr_under_5_bcc": float(best["attack_veto_rate"].iloc[0]) if not best.empty else float("nan"),
                "best_q_under_5_bcc": float(best["q"].iloc[0]) if not best.empty else float("nan"),
                "best_bcc_under_5": float(best["benign_cost"].iloc[0]) if not best.empty else float("nan"),
                "q03_avr": float(q03["attack_veto_rate"].iloc[0]) if not q03.empty else float("nan"),
                "q03_bcc": float(q03["benign_cost"].iloc[0]) if not q03.empty else float("nan"),
                "q05_avr": float(q05["attack_veto_rate"].iloc[0]) if not q05.empty else float("nan"),
                "q05_bcc": float(q05["benign_cost"].iloc[0]) if not q05.empty else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def build_operating_curve_summary(out_dir: Path, q_grid: Sequence[float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    score_rows: list[dict[str, object]] = []
    qstw_scores = pd.read_csv("results/qstw_native/qstw_native_witness_stack_scores.csv", low_memory=False)
    for variant, path in MAIN_VARIANTS.items():
        df = pd.read_csv(path, low_memory=False)
        base_accept = _base_accept(df)
        source_attack = _source_attack(df)
        matrix = qstw._residual_matrix(df)
        compatibility = 1.0 - matrix
        accepted_benign = base_accept & ~source_attack
        benign_matrix = compatibility[accepted_benign]
        prototypes = benign_matrix[qstw._select_prototypes(benign_matrix, 32), :]

        score_rows.extend(
            _evaluate_lower_score(
                variant=variant,
                method="QRKW",
                score=pd.to_numeric(df["qrkw_score"], errors="coerce").to_numpy(dtype=float),
                base_accept=base_accept,
                source_attack=source_attack,
                q_values=q_grid,
            )
        )
        score_rows.extend(
            _evaluate_lower_score(
                variant=variant,
                method="Classical RBF",
                score=_rbf_scores(compatibility, prototypes, top_k=5),
                base_accept=base_accept,
                source_attack=source_attack,
                q_values=q_grid,
            )
        )
        score_rows.extend(
            _evaluate_lower_score(
                variant=variant,
                method="Classical Mahalanobis",
                score=_mahalanobis_scores(compatibility, prototypes, benign_matrix, top_k=5),
                base_accept=base_accept,
                source_attack=source_attack,
                q_values=q_grid,
            )
        )

        sub = qstw_scores[qstw_scores["variant"].eq(variant)].copy()
        sub_base = sub["base_accept"].astype(bool).to_numpy()
        sub_attack = sub["source_attack"].astype(bool).to_numpy()
        risk_map = {
            component: pd.to_numeric(sub[f"{component}_risk"], errors="coerce").to_numpy(dtype=float)
            for component in COMPONENTS
            if f"{component}_risk" in sub.columns
        }
        qstw_stack = pd.to_numeric(sub["qstw_stack_risk"], errors="coerce").to_numpy(dtype=float)
        score_rows.extend(
            _evaluate_upper_risk(
                variant=variant,
                method="QSTW stack score",
                risk=qstw_stack,
                base_accept=sub_base,
                source_attack=sub_attack,
                q_values=q_grid,
            )
        )
        score_rows.extend(
            _evaluate_budgeted_gate(
                variant=variant,
                method="Budgeted QSTW",
                risk_map=risk_map,
                base_accept=sub_base,
                source_attack=sub_attack,
                q_values=q_grid,
            )
        )

    points = pd.DataFrame(score_rows)
    summary = _curve_summary(points)
    out_dir.mkdir(parents=True, exist_ok=True)
    points.to_csv(out_dir / "operating_curve_points.csv", index=False)
    summary.to_csv(out_dir / "operating_curve_summary.csv", index=False)
    return points, summary


def build_calibration_split_stress(
    out_dir: Path,
    *,
    seeds: Sequence[int],
    q_values: Sequence[float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for variant, path in MAIN_VARIANTS.items():
        df = pd.read_csv(path, low_memory=False)
        base_accept = _base_accept(df)
        source_attack = _source_attack(df)
        matrix = 1.0 - qstw._residual_matrix(df)
        accepted_idx = np.flatnonzero(base_accept)
        accepted_matrix = matrix[accepted_idx, :]
        accepted_states = qstw._quantum_states(accepted_matrix)
        accepted_source_attack = source_attack[accepted_idx]
        accepted_benign_pos = np.flatnonzero(~accepted_source_attack)
        accepted_attack_pos = np.flatnonzero(accepted_source_attack)

        for seed in seeds:
            rng = np.random.default_rng(int(seed))
            shuffled = rng.permutation(accepted_benign_pos)
            split = int(math.floor(0.5 * len(shuffled)))
            calibration_pos = np.sort(shuffled[:split])
            evaluation_pos = np.sort(shuffled[split:])
            calibration_matrix = accepted_matrix[calibration_pos, :]
            prototypes = calibration_matrix[qstw._select_prototypes(calibration_matrix, 32), :]
            score_map = {
                "QRKW": _qrkw_scores_from_states(accepted_states, prototypes, top_k=5),
                "Classical RBF": _rbf_scores(accepted_matrix, prototypes, top_k=5),
                "Classical Mahalanobis": _mahalanobis_scores(accepted_matrix, prototypes, calibration_matrix, top_k=5),
            }
            for method, scores in score_map.items():
                calibration_scores = scores[calibration_pos]
                for q_value in q_values:
                    threshold = float(np.quantile(calibration_scores[np.isfinite(calibration_scores)], float(q_value)))
                    veto = np.isfinite(scores) & (scores <= threshold)
                    attack_veto = int((veto[accepted_attack_pos]).sum())
                    eval_benign_veto = int((veto[evaluation_pos]).sum())
                    cal_benign_veto = int((veto[calibration_pos]).sum())
                    rows.append(
                        {
                            "variant": variant,
                            "method": method,
                            "seed": int(seed),
                            "q": float(q_value),
                            "calibration_benign_n": int(len(calibration_pos)),
                            "evaluation_benign_n": int(len(evaluation_pos)),
                            "attack_before": int(len(accepted_attack_pos)),
                            "attack_veto": attack_veto,
                            "attack_veto_rate": attack_veto / len(accepted_attack_pos) if len(accepted_attack_pos) else float("nan"),
                            "calibration_benign_veto": cal_benign_veto,
                            "calibration_benign_cost": cal_benign_veto / len(calibration_pos) if len(calibration_pos) else float("nan"),
                            "evaluation_benign_veto": eval_benign_veto,
                            "evaluation_benign_cost": eval_benign_veto / len(evaluation_pos) if len(evaluation_pos) else float("nan"),
                            "threshold": threshold,
                        }
                    )

    runs = pd.DataFrame(rows)
    summary = (
        runs.groupby(["variant", "method", "q"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            attack_before=("attack_before", "first"),
            attack_veto_mean=("attack_veto", "mean"),
            attack_veto_std=("attack_veto", "std"),
            attack_veto_min=("attack_veto", "min"),
            attack_veto_max=("attack_veto", "max"),
            attack_veto_rate_mean=("attack_veto_rate", "mean"),
            attack_veto_rate_std=("attack_veto_rate", "std"),
            eval_benign_cost_mean=("evaluation_benign_cost", "mean"),
            eval_benign_cost_std=("evaluation_benign_cost", "std"),
            eval_benign_cost_p025=("evaluation_benign_cost", lambda s: float(np.quantile(s, 0.025))),
            eval_benign_cost_p975=("evaluation_benign_cost", lambda s: float(np.quantile(s, 0.975))),
        )
        .reset_index(drop=True)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out_dir / "calibration_split_static_kernel_runs.csv", index=False)
    summary.to_csv(out_dir / "calibration_split_static_kernel_summary.csv", index=False)
    return runs, summary


def _multiscale_risks_from_scores(
    score30: pd.DataFrame,
    score60: pd.DataFrame,
    *,
    mode: str,
    seed: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    q30 = 1.0 - pd.to_numeric(score30["static_qrkw_risk"], errors="coerce").to_numpy(dtype=float)
    q60 = 1.0 - pd.to_numeric(score60["static_qrkw_risk"], errors="coerce").to_numpy(dtype=float)
    wid30 = pd.to_numeric(score30["window_id"], errors="coerce").fillna(-1).to_numpy(dtype=int)
    wid60 = pd.to_numeric(score60["window_id"], errors="coerce").fillna(-1).to_numpy(dtype=int)

    q60_map = dict(zip(wid60, q60))
    child = pd.DataFrame({"parent_60": wid30 // 2, "score": q30}).groupby("parent_60")["score"].agg(["min", "mean"]).reset_index()
    child_min_map = dict(zip(child["parent_60"].astype(int), pd.to_numeric(child["min"], errors="coerce")))
    child_mean_map = dict(zip(child["parent_60"].astype(int), pd.to_numeric(child["mean"], errors="coerce")))

    if mode == "random_parent_shuffle":
        parent_keys_60 = np.asarray(list(q60_map.keys()), dtype=int)
        parent_values_60 = np.asarray([q60_map[key] for key in parent_keys_60], dtype=float)
        q60_map = dict(zip(parent_keys_60, rng.permutation(parent_values_60)))

        child_keys = np.asarray(list(child_min_map.keys()), dtype=int)
        child_min_values = np.asarray([child_min_map[key] for key in child_keys], dtype=float)
        child_mean_values = np.asarray([child_mean_map[key] for key in child_keys], dtype=float)
        child_min_map = dict(zip(child_keys, rng.permutation(child_min_values)))
        child_mean_map = dict(zip(child_keys, rng.permutation(child_mean_values)))
    elif mode != "true_alignment":
        raise ValueError(f"Unknown alignment mode: {mode}")

    mapped60 = np.asarray([q60_map.get(int(w // 2), np.nan) for w in wid30], dtype=float)
    risk30 = np.nanmax(np.vstack([1.0 - q30, 1.0 - mapped60, np.abs(q30 - mapped60)]), axis=0)

    child_min = np.asarray([child_min_map.get(int(w), np.nan) for w in wid60], dtype=float)
    child_mean = np.asarray([child_mean_map.get(int(w), np.nan) for w in wid60], dtype=float)
    risk60 = np.nanmax(np.vstack([1.0 - q60, 1.0 - child_min, np.abs(q60 - child_mean)]), axis=0)
    return {"provenance_30s_full": risk30, "provenance_60s_full": risk60}


def build_multiscale_alignment_shuffle(
    out_dir: Path,
    *,
    seeds: Sequence[int],
    q_values: Sequence[float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores = pd.read_csv("results/qstw_native/qstw_native_witness_stack_scores.csv", low_memory=False)
    score30 = scores[scores["variant"].eq("provenance_30s_full")].reset_index(drop=True)
    score60 = scores[scores["variant"].eq("provenance_60s_full")].reset_index(drop=True)
    variant_scores = {
        "provenance_30s_full": score30,
        "provenance_60s_full": score60,
    }
    run_rows: list[dict[str, object]] = []

    mode_seed_pairs = [("true_alignment", -1)] + [("random_parent_shuffle", int(seed)) for seed in seeds]
    for mode, seed in mode_seed_pairs:
        risks = _multiscale_risks_from_scores(score30, score60, mode=mode, seed=max(seed, 0))
        for variant, sub in variant_scores.items():
            base_accept = sub["base_accept"].astype(bool).to_numpy()
            source_attack = sub["source_attack"].astype(bool).to_numpy()
            risk_map = {
                component: pd.to_numeric(sub[f"{component}_risk"], errors="coerce").to_numpy(dtype=float)
                for component in COMPONENTS
                if f"{component}_risk" in sub.columns
            }
            risk_map["multiscale_fusion"] = risks[variant]
            for q_value in q_values:
                component_veto, component_threshold = _component_veto(risks[variant], base_accept, source_attack, q_value)
                row = _summary_row(
                    variant,
                    "multiscale_full_budget",
                    q_value,
                    component_threshold,
                    component_veto,
                    base_accept,
                    source_attack,
                )
                row["alignment_mode"] = mode
                row["seed"] = seed
                run_rows.append(row)

                budget_veto, thresholds = _budgeted_gate_veto(risk_map, base_accept, source_attack, q_value)
                row = _summary_row(
                    variant,
                    "budgeted_qstw_with_multiscale",
                    q_value,
                    thresholds,
                    budget_veto,
                    base_accept,
                    source_attack,
                )
                row["alignment_mode"] = mode
                row["seed"] = seed
                run_rows.append(row)

    runs = pd.DataFrame(run_rows)
    summary = (
        runs.groupby(["variant", "method", "alignment_mode", "q"], as_index=False)
        .agg(
            runs=("seed", "count"),
            attack_before=("attack_before", "first"),
            attack_veto_mean=("attack_veto", "mean"),
            attack_veto_std=("attack_veto", "std"),
            attack_veto_min=("attack_veto", "min"),
            attack_veto_max=("attack_veto", "max"),
            attack_veto_rate_mean=("attack_veto_rate", "mean"),
            benign_cost_mean=("benign_cost", "mean"),
            benign_cost_std=("benign_cost", "std"),
            benign_cost_min=("benign_cost", "min"),
            benign_cost_max=("benign_cost", "max"),
        )
        .reset_index(drop=True)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out_dir / "multiscale_alignment_shuffle_runs.csv", index=False)
    summary.to_csv(out_dir / "multiscale_alignment_shuffle_summary.csv", index=False)
    return runs, summary


def _component_veto(
    risk: np.ndarray,
    base_accept: np.ndarray,
    source_attack: np.ndarray,
    q_value: float,
) -> tuple[np.ndarray, float]:
    accepted_benign = base_accept & ~source_attack & np.isfinite(risk)
    if float(q_value) <= 0.0 or not accepted_benign.any():
        return np.zeros_like(base_accept, dtype=bool), float("nan")
    threshold = float(np.quantile(risk[accepted_benign], 1.0 - float(q_value)))
    return np.isfinite(risk) & (risk >= threshold), threshold


def write_readme(
    out_dir: Path,
    operating_summary: pd.DataFrame,
    calibration_summary: pd.DataFrame,
    alignment_summary: pd.DataFrame,
) -> None:
    lines = [
        "# CICAPT Operating Robustness Experiments",
        "",
        "This folder contains the experiments added to reduce limitations in the manuscript.",
        "",
        "## Files",
        "",
        "| File | Meaning |",
        "| --- | --- |",
        "| `operating_curve_points.csv` | Full q-grid operating points for QRKW, classical kernel controls, QSTW stack, and budgeted QSTW. |",
        "| `operating_curve_summary.csv` | Normalized pAUC and mean attack-veto rate under 0--5% BCC. |",
        "| `calibration_split_static_kernel_runs.csv` | Per-seed 50/50 accepted-benign calibration/evaluation split with recomputed prototypes. |",
        "| `calibration_split_static_kernel_summary.csv` | Split-calibration mean/std summary. |",
        "| `multiscale_alignment_shuffle_runs.csv` | True alignment and random parent-shuffle runs for the multi-scale witness. |",
        "| `multiscale_alignment_shuffle_summary.csv` | Alignment-shuffle mean/std summary. |",
        "",
        "## Snapshot",
        "",
    ]
    if not operating_summary.empty:
        main = operating_summary[operating_summary["method"].isin(["QRKW", "Budgeted QSTW"])].copy()
        for _, row in main.iterrows():
            lines.append(
                f"- {row['variant']} / {row['method']}: pAUC(0--5% BCC)="
                f"{100.0 * row['pauc_avr_0_5_bcc']:.2f}% AVR, "
                f"mean q-grid AVR={100.0 * row['mean_avr_qgrid_under_5_bcc']:.2f}%."
            )
    if not calibration_summary.empty:
        lines.append("")
        lines.append("- Calibration split uses accepted benign windows only for prototype selection and threshold calibration; realized BCC is measured on held-out accepted benign windows.")
    if not alignment_summary.empty:
        lines.append("")
        lines.append("- Alignment shuffle preserves the marginal static QRKW score distribution but breaks 30s/60s parent-child pairing.")
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def run(out_dir: Path, *, seeds: Sequence[int], q_values: Sequence[float]) -> None:
    q_grid = [round(x, 3) for x in np.linspace(0.0, 0.05, 51)]
    operating_points, operating_summary = build_operating_curve_summary(out_dir, q_grid)
    calibration_runs, calibration_summary = build_calibration_split_stress(out_dir, seeds=seeds, q_values=q_values)
    alignment_runs, alignment_summary = build_multiscale_alignment_shuffle(out_dir, seeds=seeds, q_values=q_values)
    write_readme(out_dir, operating_summary, calibration_summary, alignment_summary)
    print(f"saved: {out_dir}")
    print(f"operating points: {len(operating_points)} rows")
    print(f"calibration split runs: {len(calibration_runs)} rows")
    print(f"alignment shuffle runs: {len(alignment_runs)} rows")


def main() -> None:
    parser = argparse.ArgumentParser(description="CICAPT accepted-side operating-curve and robustness stress tests.")
    parser.add_argument("--out-dir", default="results/experiments/08_cicapt_operating_robustness")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29")
    parser.add_argument("--q-values", default="0.03,0.05")
    args = parser.parse_args()
    seeds = [int(item.strip()) for item in str(args.seeds).split(",") if item.strip()]
    q_values = [float(item.strip()) for item in str(args.q_values).split(",") if item.strip()]
    run(Path(args.out_dir), seeds=seeds, q_values=q_values)


if __name__ == "__main__":
    main()
