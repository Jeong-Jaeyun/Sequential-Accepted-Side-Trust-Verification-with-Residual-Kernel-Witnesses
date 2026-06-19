from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np
import pandas as pd


RESIDUAL_COLUMNS = [
    "qbm_feat_r_trust_sim_gap",
    "qbm_feat_r_overlap_spread",
    "qbm_feat_r_context_dev",
    "qbm_feat_r_policy_gray_contra",
    "qbm_feat_r_trust_sim_prod",
    "qbm_feat_r_benign_delta",
    "qbm_feat_r_temporal_inconsistency",
    "qbm_feat_r_witness_disagree",
]

VARIANT_PATHS = {
    "provenance_30s_full": "results/cicapt_iiot_provenance_30s/tables/sim_S3_A0_s3_qrkw_strongq.csv",
    "provenance_60s_full": "results/cicapt_iiot_provenance_60s/tables/sim_S3_A0_s3_qrkw_strongq.csv",
    "flow_10s_focus": "results/cicapt_native_focus_flow_10s/tables/sim_S3_A0_s3_qrkw_strongq.csv",
    "event_50_focus": "results/cicapt_native_focus_event_50/tables/sim_S3_A0_s3_qrkw_strongq.csv",
}


def _clip01(values: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), 0.0, 1.0)


def _bool_col(df: pd.DataFrame, column: str, default: bool = False) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=bool)
    series = df[column]
    if series.dtype == bool:
        return series.fillna(default)
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().any():
        return numeric.fillna(1.0 if default else 0.0) > 0.0
    return series.astype(str).str.lower().isin({"true", "1", "yes", "y"})


def _source_attack_mask(df: pd.DataFrame) -> pd.Series:
    label = pd.to_numeric(df.get("source_label", 0.0), errors="coerce").fillna(0.0) > 0.0
    ratio = pd.to_numeric(df.get("source_attack_ratio", 0.0), errors="coerce").fillna(0.0) > 0.0
    return label | ratio


def _score_col(df: pd.DataFrame) -> pd.Series:
    if "qrkw_score" in df.columns:
        return pd.to_numeric(df["qrkw_score"], errors="coerce")
    return pd.to_numeric(df["q_score"], errors="coerce")


def _residual_matrix(df: pd.DataFrame) -> np.ndarray:
    missing = [col for col in RESIDUAL_COLUMNS if col not in df.columns]
    if missing:
        raise KeyError(f"Missing residual columns: {missing}")
    return _clip01(df[RESIDUAL_COLUMNS].apply(pd.to_numeric, errors="coerce").fillna(0.5).to_numpy(dtype=float))


def _quantum_states(matrix: np.ndarray, *, phase_scale: float = 0.28, layers: int = 2) -> np.ndarray:
    matrix = _clip01(matrix)
    if matrix.ndim != 2:
        raise ValueError("matrix must be 2D")
    n, d = matrix.shape
    dim = 1 << d
    bits = ((np.arange(dim)[:, None] >> np.arange(d)[None, :]) & 1).astype(bool)
    z_basis = np.where(bits, -1.0, 1.0)
    states = np.empty((n, dim), dtype=np.complex128)
    theta = 2.0 * np.arcsin(np.sqrt(matrix))
    center = (2.0 * matrix) - 1.0
    phase = float(phase_scale) * math.pi * center
    pair_terms = [(0, 1, 0.18), (0, 4, 0.14), (2, 3, 0.18), (2, 5, 0.20), (6, 7, 0.20), (3, 6, 0.16)]
    pair_terms = [(a, b, c) for a, b, c in pair_terms if a < d and b < d]
    cos_half = np.cos(theta / 2.0)
    sin_half = np.sin(theta / 2.0)
    exp_zero = np.exp(-0.5j * phase)
    exp_one = np.exp(0.5j * phase)
    chunk_size = 2048
    layer_count = max(1, int(layers))
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sl = slice(start, end)
        state = np.ones((end - start, dim), dtype=np.complex128)
        for idx in range(d):
            zero_value = cos_half[sl, idx][:, None] * exp_zero[sl, idx][:, None]
            one_value = sin_half[sl, idx][:, None] * exp_one[sl, idx][:, None]
            state *= np.where(bits[None, :, idx], one_value, zero_value)
        diag_phase = np.zeros((end - start, dim), dtype=float)
        for left, right, coupling in pair_terms:
            angle = float(coupling) * 0.5 * (center[sl, left] + center[sl, right])
            basis_term = z_basis[:, left] * z_basis[:, right]
            diag_phase += -0.5 * angle[:, None] * basis_term[None, :]
        state *= np.exp(1.0j * diag_phase * layer_count)
        norm = np.linalg.norm(state, axis=1)
        bad = norm <= 0.0
        norm[bad] = 1.0
        state = state / norm[:, None]
        if np.any(bad):
            state[bad, :] = 0.0
            state[bad, 0] = 1.0
        states[sl, :] = state
    return states


def _select_prototypes(matrix: np.ndarray, max_count: int) -> np.ndarray:
    n = int(matrix.shape[0])
    if n <= max_count:
        return np.arange(n, dtype=int)
    center = np.median(matrix, axis=0)
    first = int(np.argmin(np.linalg.norm(matrix - center, axis=1)))
    selected = [first]
    min_dist = np.linalg.norm(matrix - matrix[first], axis=1)
    while len(selected) < max_count:
        next_idx = int(np.argmax(min_dist))
        if next_idx in selected:
            break
        selected.append(next_idx)
        min_dist = np.minimum(min_dist, np.linalg.norm(matrix - matrix[next_idx], axis=1))
    return np.asarray(selected, dtype=int)


def _kernel_scores(matrix: np.ndarray, prototypes: np.ndarray, *, top_k: int = 5, power: float = 1.0) -> np.ndarray:
    if prototypes.size == 0:
        return np.full((matrix.shape[0],), np.nan, dtype=float)
    states = _quantum_states(matrix)
    proto_states = _quantum_states(prototypes)
    overlaps = states @ proto_states.conj().T
    kernels = np.clip(np.abs(overlaps) ** 2, 0.0, 1.0)
    if power != 1.0:
        kernels = np.power(kernels, float(power))
    k = min(max(1, int(top_k)), int(kernels.shape[1]))
    top = np.partition(kernels, kth=kernels.shape[1] - k, axis=1)[:, -k:]
    return np.clip(top.mean(axis=1), 0.0, 1.0)


def _temporal_matrix(df: pd.DataFrame) -> np.ndarray:
    x = _residual_matrix(df)
    score = _score_col(df).fillna(1.0).to_numpy(dtype=float)
    prev_x = np.vstack([x[0:1], x[:-1]])
    d1 = np.abs(x - prev_x)
    prev_d1 = np.vstack([d1[0:1], d1[:-1]])
    d2 = np.abs(d1 - prev_d1)
    score_prev = np.concatenate([[score[0]], score[:-1]])
    score_delta = np.abs(score - score_prev)
    score_series = pd.Series(score)
    rolling_std = score_series.rolling(5, min_periods=1).std(ddof=0).fillna(0.0).to_numpy(dtype=float)
    rolling_drop = np.maximum(0.0, score_series.rolling(5, min_periods=1).max().to_numpy(dtype=float) - score)
    temporal = np.column_stack(
        [
            1.0 - score,
            d1.mean(axis=1),
            d1.max(axis=1),
            d2.mean(axis=1),
            score_delta,
            rolling_std,
            rolling_drop,
            x[:, RESIDUAL_COLUMNS.index("qbm_feat_r_temporal_inconsistency")],
        ]
    )
    hi = np.nanquantile(temporal, 0.99, axis=0)
    hi = np.where(hi <= 1.0e-12, 1.0, hi)
    return _clip01(temporal / hi)


def _contrastive_risk(matrix: np.ndarray, prototypes: np.ndarray, benign_reference: np.ndarray) -> np.ndarray:
    base_score = _kernel_scores(matrix, prototypes)
    groups = [
        [0, 4, 5],
        [1, 2, 7],
        [3, 6],
    ]
    deltas = []
    for group in groups:
        masked = matrix.copy()
        for idx in group:
            if idx < masked.shape[1]:
                masked[:, idx] = float(benign_reference[idx])
        masked_score = _kernel_scores(masked, prototypes)
        deltas.append(np.abs(base_score - masked_score))
    if not deltas:
        return np.zeros((matrix.shape[0],), dtype=float)
    return np.nanmax(np.vstack(deltas), axis=0)


def _accumulation_risk(score: np.ndarray, base_accept: np.ndarray, *, ref: float, scale: float, decay: float = 0.96) -> np.ndarray:
    risk = np.zeros_like(score, dtype=float)
    value = 0.0
    for idx, item in enumerate(score):
        if not base_accept[idx] or not np.isfinite(item):
            value = value * decay
        else:
            evidence = max(0.0, float(ref) - float(item)) / max(float(scale), 1.0e-6)
            value = (value * decay) + evidence
        risk[idx] = value
    return risk


def _risk_percentile(risk: np.ndarray, benign_mask: np.ndarray) -> np.ndarray:
    benign_values = np.asarray(risk[benign_mask & np.isfinite(risk)], dtype=float)
    if benign_values.size == 0:
        return np.zeros_like(risk, dtype=float)
    sorted_values = np.sort(benign_values)
    return np.searchsorted(sorted_values, risk, side="right") / float(sorted_values.size)


def _add_multiscale_risk(
    scores: Dict[str, pd.DataFrame],
    risk_maps: Dict[str, Dict[str, np.ndarray]],
) -> None:
    if "provenance_30s_full" in scores and "provenance_60s_full" in scores:
        df30 = scores["provenance_30s_full"]
        df60 = scores["provenance_60s_full"][["window_id", "qrkw_score"]].copy()
        df60["window_id"] = pd.to_numeric(df60["window_id"], errors="coerce").astype("Int64")
        score60 = dict(zip(df60["window_id"].astype(int), pd.to_numeric(df60["qrkw_score"], errors="coerce")))
        q30 = _score_col(df30).to_numpy(dtype=float)
        mapped = np.asarray([score60.get(int(w // 2), np.nan) for w in pd.to_numeric(df30["window_id"], errors="coerce").fillna(-1).to_numpy(dtype=int)])
        risk_maps["provenance_30s_full"]["multiscale_fusion"] = np.nanmax(
            np.vstack([1.0 - q30, 1.0 - mapped, np.abs(q30 - mapped)]),
            axis=0,
        )

    if "provenance_60s_full" in scores and "provenance_30s_full" in scores:
        df30 = scores["provenance_30s_full"][["window_id", "qrkw_score"]].copy()
        df30["parent_60"] = (pd.to_numeric(df30["window_id"], errors="coerce") // 2).astype("Int64")
        child = df30.groupby("parent_60")["qrkw_score"].agg(["min", "mean"]).reset_index()
        child_min = dict(zip(child["parent_60"].astype(int), pd.to_numeric(child["min"], errors="coerce")))
        child_mean = dict(zip(child["parent_60"].astype(int), pd.to_numeric(child["mean"], errors="coerce")))
        df60 = scores["provenance_60s_full"]
        q60 = _score_col(df60).to_numpy(dtype=float)
        wids = pd.to_numeric(df60["window_id"], errors="coerce").fillna(-1).to_numpy(dtype=int)
        cmin = np.asarray([child_min.get(int(w), np.nan) for w in wids], dtype=float)
        cmean = np.asarray([child_mean.get(int(w), np.nan) for w in wids], dtype=float)
        risk_maps["provenance_60s_full"]["multiscale_fusion"] = np.nanmax(
            np.vstack([1.0 - q60, 1.0 - cmin, np.abs(q60 - cmean)]),
            axis=0,
        )


def _evaluate_component(
    *,
    variant: str,
    component: str,
    risk: np.ndarray,
    df: pd.DataFrame,
    q_values: Sequence[float],
) -> List[dict[str, object]]:
    source_attack = _source_attack_mask(df).to_numpy(dtype=bool)
    base_accept = _bool_col(df, "base_accept").to_numpy(dtype=bool)
    accepted_attack = base_accept & source_attack & np.isfinite(risk)
    accepted_benign = base_accept & ~source_attack & np.isfinite(risk)
    rows = []
    benign_values = risk[accepted_benign]
    if benign_values.size == 0:
        return rows
    for q in q_values:
        threshold = float(np.quantile(benign_values, 1.0 - float(q)))
        veto = risk >= threshold
        attack_before = int(accepted_attack.sum())
        benign_before = int(accepted_benign.sum())
        attack_veto = int((accepted_attack & veto).sum())
        benign_veto = int((accepted_benign & veto).sum())
        rows.append(
            {
                "variant": variant,
                "component": component,
                "q": float(q),
                "risk_threshold": threshold,
                "attack_before": attack_before,
                "attack_veto": attack_veto,
                "remaining_false_trust": int(attack_before - attack_veto),
                "attack_veto_rate": attack_veto / attack_before if attack_before else float("nan"),
                "benign_before": benign_before,
                "benign_veto": benign_veto,
                "benign_cost": benign_veto / benign_before if benign_before else float("nan"),
            }
        )
    return rows


def _budget_for_q(q: float) -> Dict[str, float]:
    q = float(q)
    if q <= 0.03:
        static_budget = q
        multiscale_budget = min(0.002, 0.067 * q)
    else:
        static_budget = 0.80 * q
        multiscale_budget = min(0.010, 0.20 * q)
    return {
        "static_qrkw": static_budget,
        "multiscale_fusion": multiscale_budget,
        "contrastive_self_witness": min(0.001, 0.033 * q),
        "accumulation": min(0.0005, 0.017 * q),
        "temporal_qrkw": min(0.0005, 0.017 * q),
    }


def _evaluate_budgeted_gate(
    *,
    variant: str,
    df: pd.DataFrame,
    risk_map: Mapping[str, np.ndarray],
    q_values: Sequence[float],
) -> tuple[List[dict[str, object]], Dict[float, np.ndarray]]:
    source_attack = _source_attack_mask(df).to_numpy(dtype=bool)
    base_accept = _bool_col(df, "base_accept").to_numpy(dtype=bool)
    accepted_attack = base_accept & source_attack
    accepted_benign = base_accept & ~source_attack
    rows: List[dict[str, object]] = []
    veto_by_q: Dict[float, np.ndarray] = {}
    for q in q_values:
        veto = np.zeros((len(df),), dtype=bool)
        used_budget = {}
        for component, budget in _budget_for_q(float(q)).items():
            if component not in risk_map or budget <= 0.0:
                continue
            risk = np.asarray(risk_map[component], dtype=float)
            benign_values = risk[accepted_benign & np.isfinite(risk)]
            if benign_values.size == 0:
                continue
            threshold = float(np.quantile(benign_values, 1.0 - float(budget)))
            veto |= np.isfinite(risk) & (risk >= threshold)
            used_budget[component] = budget
        attack_before = int(accepted_attack.sum())
        benign_before = int(accepted_benign.sum())
        attack_veto = int((accepted_attack & veto).sum())
        benign_veto = int((accepted_benign & veto).sum())
        rows.append(
            {
                "variant": variant,
                "component": "budgeted_qstw_gate",
                "q": float(q),
                "risk_threshold": ";".join(f"{key}:{value:.6g}" for key, value in used_budget.items()),
                "attack_before": attack_before,
                "attack_veto": attack_veto,
                "remaining_false_trust": int(attack_before - attack_veto),
                "attack_veto_rate": attack_veto / attack_before if attack_before else float("nan"),
                "benign_before": benign_before,
                "benign_veto": benign_veto,
                "benign_cost": benign_veto / benign_before if benign_before else float("nan"),
            }
        )
        veto_by_q[float(q)] = veto
    return rows, veto_by_q


def evaluate(variant_paths: Mapping[str, str], *, output_dir: Path, q_values: Sequence[float]) -> pd.DataFrame:
    scores: Dict[str, pd.DataFrame] = {name: pd.read_csv(path, low_memory=False) for name, path in variant_paths.items() if Path(path).exists()}
    risk_maps: Dict[str, Dict[str, np.ndarray]] = {}

    for variant, df in scores.items():
        source_attack = _source_attack_mask(df).to_numpy(dtype=bool)
        base_accept = _bool_col(df, "base_accept").to_numpy(dtype=bool)
        calibration_mask = base_accept & ~source_attack
        if source_attack.any():
            first_attack_idx = int(np.argmax(source_attack))
            calibration_mask = calibration_mask & (np.arange(len(df)) < first_attack_idx)
        matrix = _residual_matrix(df)
        cal_matrix = matrix[calibration_mask]
        if cal_matrix.shape[0] < 16:
            cal_matrix = matrix[base_accept & ~source_attack]
        proto_idx = _select_prototypes(cal_matrix, max_count=32)
        prototypes = cal_matrix[proto_idx, :]
        benign_reference = np.median(cal_matrix, axis=0)

        static_score = _score_col(df).fillna(1.0).to_numpy(dtype=float)
        static_risk = 1.0 - static_score

        temporal = _temporal_matrix(df)
        cal_temporal = temporal[calibration_mask]
        if cal_temporal.shape[0] < 16:
            cal_temporal = temporal[base_accept & ~source_attack]
        temp_proto = cal_temporal[_select_prototypes(cal_temporal, max_count=32), :]
        temporal_score = _kernel_scores(temporal, temp_proto)
        temporal_risk = 1.0 - temporal_score

        benign_scores = static_score[calibration_mask & np.isfinite(static_score)]
        if benign_scores.size < 16:
            benign_scores = static_score[base_accept & ~source_attack & np.isfinite(static_score)]
        ref = float(np.quantile(benign_scores, 0.03)) if benign_scores.size else 0.95
        scale = float(np.quantile(benign_scores, 0.75) - np.quantile(benign_scores, 0.25)) if benign_scores.size else 0.01
        accumulation = _accumulation_risk(static_score, base_accept, ref=ref, scale=max(scale, 0.002), decay=0.96)

        contrastive = _contrastive_risk(matrix, prototypes, benign_reference)

        risk_maps[variant] = {
            "static_qrkw": static_risk,
            "temporal_qrkw": temporal_risk,
            "accumulation": accumulation,
            "contrastive_self_witness": contrastive,
        }

    _add_multiscale_risk(scores, risk_maps)

    for variant, df in scores.items():
        source_attack = _source_attack_mask(df).to_numpy(dtype=bool)
        base_accept = _bool_col(df, "base_accept").to_numpy(dtype=bool)
        benign = base_accept & ~source_attack
        percentile_components = []
        for key in ("temporal_qrkw", "accumulation", "contrastive_self_witness", "multiscale_fusion"):
            if key in risk_maps[variant]:
                percentile_components.append(_risk_percentile(risk_maps[variant][key], benign))
        if percentile_components:
            risk_maps[variant]["qstw_stack"] = np.nanmax(np.vstack(percentile_components), axis=0)

    rows: List[dict[str, object]] = []
    score_rows: List[pd.DataFrame] = []
    for variant, df in scores.items():
        out = pd.DataFrame(
            {
                "variant": variant,
                "window_id": df["window_id"],
                "source_attack": _source_attack_mask(df).astype(int),
                "base_accept": _bool_col(df, "base_accept").astype(int),
            }
        )
        for component, risk in risk_maps[variant].items():
            out[f"{component}_risk"] = risk
            rows.extend(_evaluate_component(variant=variant, component=component, risk=risk, df=df, q_values=q_values))
        budget_rows, budget_veto = _evaluate_budgeted_gate(
            variant=variant,
            df=df,
            risk_map=risk_maps[variant],
            q_values=q_values,
        )
        rows.extend(budget_rows)
        for q, veto in budget_veto.items():
            q_key = str(q).replace(".", "_")
            out[f"budgeted_qstw_gate_q{q_key}_veto"] = veto.astype(int)
        score_rows.append(out)

    result = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "qstw_native_witness_stack_eval.csv", index=False)
    pd.concat(score_rows, ignore_index=True).to_csv(output_dir / "qstw_native_witness_stack_scores.csv", index=False)
    best = (
        result[result["q"].isin([0.03, 0.05])]
        .sort_values(["variant", "q", "attack_veto_rate", "benign_cost"], ascending=[True, True, False, True])
        .groupby(["variant", "q"], as_index=False)
        .head(3)
    )
    best.to_csv(output_dir / "qstw_native_witness_stack_top.csv", index=False)
    print(f"saved: {output_dir / 'qstw_native_witness_stack_eval.csv'}")
    print(f"saved: {output_dir / 'qstw_native_witness_stack_scores.csv'}")
    print(f"saved: {output_dir / 'qstw_native_witness_stack_top.csv'}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate QSTW/T-QRKW witness stack on CICAPT native QRKW outputs.")
    parser.add_argument("--output-dir", default="results/qstw_native", help="Output directory.")
    parser.add_argument("--q-values", default="0.01,0.02,0.03,0.05,0.08,0.10", help="Comma-separated benign-cost targets.")
    args = parser.parse_args()
    q_values = [float(item.strip()) for item in str(args.q_values).split(",") if item.strip()]
    result = evaluate(VARIANT_PATHS, output_dir=Path(args.output_dir), q_values=q_values)
    cols = ["variant", "component", "q", "attack_veto", "attack_before", "attack_veto_rate", "benign_cost", "remaining_false_trust"]
    print(result[result["q"].isin([0.03, 0.05])][cols].to_string(index=False))


if __name__ == "__main__":
    main()
