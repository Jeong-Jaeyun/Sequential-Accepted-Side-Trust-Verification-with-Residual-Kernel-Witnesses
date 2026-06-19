from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments import qstw_native_witness_stack_eval as qstw


MAIN_VARIANTS = ("provenance_30s_full", "provenance_60s_full")
VARIANT_ORDER = (
    "provenance_30s_full",
    "provenance_60s_full",
    "flow_10s_focus",
    "event_50_focus",
)
COMPONENTS = (
    "static_qrkw",
    "temporal_qrkw",
    "accumulation",
    "contrastive_self_witness",
    "multiscale_fusion",
)


def q_key(q: float) -> str:
    return str(float(q)).replace(".", "_")


def variant_rank(variant: str) -> int:
    try:
        return VARIANT_ORDER.index(variant)
    except ValueError:
        return len(VARIANT_ORDER)


def source_attack_mask(df: pd.DataFrame) -> np.ndarray:
    return qstw._source_attack_mask(df).to_numpy(dtype=bool)


def bool_col(df: pd.DataFrame, column: str, default: bool = False) -> np.ndarray:
    return qstw._bool_col(df, column, default=default).to_numpy(dtype=bool)


def finite_quantile(values: np.ndarray, q: float) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    return float(np.quantile(values, q))


def select_seeded_prototypes(matrix: np.ndarray, max_count: int, seed: int) -> np.ndarray:
    n = int(matrix.shape[0])
    if n <= max_count:
        return np.arange(n, dtype=int)
    rng = np.random.default_rng(seed)
    center = np.median(matrix, axis=0)
    distances = np.linalg.norm(matrix - center, axis=1)
    central_pool_size = max(1, min(n, max_count * 4))
    central_pool = np.argpartition(distances, central_pool_size - 1)[:central_pool_size]
    first = int(rng.choice(central_pool))
    selected = [first]
    min_dist = np.linalg.norm(matrix - matrix[first], axis=1)
    while len(selected) < max_count:
        next_idx = int(np.argmax(min_dist))
        if next_idx in selected:
            break
        selected.append(next_idx)
        min_dist = np.minimum(min_dist, np.linalg.norm(matrix - matrix[next_idx], axis=1))
    return np.asarray(selected, dtype=int)


def load_scores(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df["variant"] = df["variant"].astype(str)
    return df


def load_raw_variant_frames() -> Dict[str, pd.DataFrame]:
    frames: Dict[str, pd.DataFrame] = {}
    for variant, path in qstw.VARIANT_PATHS.items():
        source = Path(path)
        if source.exists():
            frames[variant] = pd.read_csv(source, low_memory=False)
    return frames


def merge_source_metadata(scores: pd.DataFrame, raw_frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    meta_cols = [
        "window_id",
        "source_phase",
        "source_row_count",
        "source_label",
        "source_attack_ratio",
        "source_malicious_row_count",
        "source_subLabel_mode",
        "source_subLabelCat_mode",
        "qrkw_score",
        "qrkw_threshold",
        "qbm_stage2_veto",
        "qrkw_stage2_veto",
        "base_decision_path",
        "decision_path",
        "verify_reason",
    ]
    pieces = []
    for variant, raw in raw_frames.items():
        available = [col for col in meta_cols if col in raw.columns]
        meta = raw[available].copy()
        meta["variant"] = variant
        pieces.append(meta)
    if not pieces:
        return scores.copy()
    meta_all = pd.concat(pieces, ignore_index=True)
    return scores.merge(meta_all, on=["variant", "window_id"], how="left")


def component_veto(risk: np.ndarray, accepted_benign: np.ndarray, budget: float) -> tuple[np.ndarray, float]:
    threshold = finite_quantile(risk[accepted_benign], 1.0 - float(budget))
    if not np.isfinite(threshold):
        return np.zeros_like(accepted_benign, dtype=bool), threshold
    return np.isfinite(risk) & (risk >= threshold), threshold


def budgeted_veto(
    df: pd.DataFrame,
    risk_map: Mapping[str, np.ndarray],
    q_value: float,
    components: Iterable[str] = COMPONENTS,
) -> tuple[np.ndarray, dict[str, float]]:
    source_attack = source_attack_mask(df)
    base_accept = bool_col(df, "base_accept")
    accepted_benign = base_accept & ~source_attack
    budgets = qstw._budget_for_q(q_value)
    veto = np.zeros(len(df), dtype=bool)
    thresholds: dict[str, float] = {}
    for component in components:
        if component not in risk_map:
            continue
        budget = budgets.get(component, 0.0)
        if budget <= 0.0:
            continue
        component_veto_mask, threshold = component_veto(risk_map[component], accepted_benign, budget)
        veto |= component_veto_mask
        thresholds[component] = threshold
    return veto, thresholds


def evaluate_single_risk(
    *,
    variant: str,
    method: str,
    risk: np.ndarray,
    source_attack: np.ndarray,
    base_accept: np.ndarray,
    q_value: float,
) -> dict[str, object]:
    accepted_attack = base_accept & source_attack & np.isfinite(risk)
    accepted_benign = base_accept & ~source_attack & np.isfinite(risk)
    veto, threshold = component_veto(risk, accepted_benign, q_value)
    return summarize_veto(
        variant=variant,
        method=method,
        q_value=q_value,
        source_attack=source_attack,
        base_accept=base_accept,
        veto=veto,
        threshold=str(threshold),
    )


def summarize_veto(
    *,
    variant: str,
    method: str,
    q_value: float,
    source_attack: np.ndarray,
    base_accept: np.ndarray,
    veto: np.ndarray,
    threshold: str,
    seed: int | None = None,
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
        "seed": seed,
        "threshold": threshold,
        "attack_before": attack_before,
        "attack_veto": attack_veto,
        "attack_veto_rate": attack_veto / attack_before if attack_before else float("nan"),
        "remaining_false_trust": int(attack_before - attack_veto),
        "benign_before": benign_before,
        "benign_veto": benign_veto,
        "benign_cost": benign_veto / benign_before if benign_before else float("nan"),
    }


def build_budgeted_ablation(scores: pd.DataFrame, output_dir: Path, q_values: Sequence[float]) -> pd.DataFrame:
    rows = []
    ablations: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("static_qrkw", ("static_qrkw",)),
        ("static_plus_temporal", ("static_qrkw", "temporal_qrkw")),
        ("static_plus_accumulation", ("static_qrkw", "accumulation")),
        ("static_plus_contrastive", ("static_qrkw", "contrastive_self_witness")),
        ("static_plus_multiscale", ("static_qrkw", "multiscale_fusion")),
        ("budgeted_qstw_full", COMPONENTS),
    )
    for variant, sub in scores.groupby("variant", sort=False):
        source_attack = sub["source_attack"].astype(bool).to_numpy()
        base_accept = sub["base_accept"].astype(bool).to_numpy()
        risk_map = {
            component: pd.to_numeric(sub[f"{component}_risk"], errors="coerce").to_numpy(dtype=float)
            for component in COMPONENTS
            if f"{component}_risk" in sub.columns
        }
        for q_value in q_values:
            static_risk = risk_map["static_qrkw"]
            rows.append(
                evaluate_single_risk(
                    variant=variant,
                    method="static_qrkw",
                    risk=static_risk,
                    source_attack=source_attack,
                    base_accept=base_accept,
                    q_value=q_value,
                )
            )
            budgets = qstw._budget_for_q(q_value)
            for method, components in ablations[1:]:
                veto = np.zeros(len(sub), dtype=bool)
                thresholds: dict[str, float] = {}
                missing: list[str] = []
                accepted_benign = base_accept & ~source_attack
                for component in components:
                    if component not in risk_map:
                        missing.append(component)
                        continue
                    budget = budgets.get(component, 0.0)
                    if component == "static_qrkw" and budget <= 0.0:
                        budget = q_value
                    if budget <= 0.0:
                        continue
                    component_veto_mask, threshold = component_veto(risk_map[component], accepted_benign, budget)
                    veto |= component_veto_mask
                    thresholds[component] = threshold
                row = summarize_veto(
                    variant=variant,
                    method=method,
                    q_value=q_value,
                    source_attack=source_attack,
                    base_accept=base_accept,
                    veto=veto,
                    threshold=";".join(f"{key}:{value:.6g}" for key, value in thresholds.items()),
                )
                row["missing_components"] = "|".join(missing)
                rows.append(row)
    out = pd.DataFrame(rows)
    out["variant_order"] = out["variant"].map(variant_rank)
    out = out.sort_values(["variant_order", "q", "method"]).drop(columns=["variant_order"]).reset_index(drop=True)
    out.to_csv(output_dir / "qstw_budgeted_gate_ablation.csv", index=False)
    return out


def build_partitions_and_cases(
    scores: pd.DataFrame,
    raw_frames: Mapping[str, pd.DataFrame],
    output_dir: Path,
    q_values: Sequence[float],
    trajectory_radius: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    merged = merge_source_metadata(scores, raw_frames)
    partition_rows = []
    qstw_only_rows = []
    trajectory_rows = []
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    for q_value in q_values:
        q_col = f"budgeted_qstw_gate_q{q_key(q_value)}_veto"
        if q_col not in merged.columns:
            continue
        q_case_rows = []
        for variant, sub in merged.groupby("variant", sort=False):
            sub = sub.sort_values("window_id").reset_index(drop=True)
            source_attack = sub["source_attack"].astype(bool).to_numpy()
            base_accept = sub["base_accept"].astype(bool).to_numpy()
            static_risk = pd.to_numeric(sub["static_qrkw_risk"], errors="coerce").to_numpy(dtype=float)
            accepted_benign = base_accept & ~source_attack
            static_veto, static_threshold = component_veto(static_risk, accepted_benign, q_value)
            qstw_veto = sub[q_col].astype(bool).to_numpy()
            static_only = base_accept & static_veto & ~qstw_veto
            qstw_only = base_accept & ~static_veto & qstw_veto
            both = base_accept & static_veto & qstw_veto
            neither = base_accept & ~static_veto & ~qstw_veto
            partitions = {
                "both_static_and_qstw_veto": both,
                "static_only_veto": static_only,
                "qstw_only_veto": qstw_only,
                "neither_veto": neither,
            }
            for partition, mask in partitions.items():
                partition_rows.append(
                    {
                        "variant": variant,
                        "q": q_value,
                        "partition": partition,
                        "windows": int(mask.sum()),
                        "source_attack_windows": int((mask & source_attack).sum()),
                        "benign_windows": int((mask & ~source_attack).sum()),
                        "static_threshold": static_threshold,
                    }
                )
            qstw_only_attack = qstw_only & source_attack
            if qstw_only_attack.any():
                selected = sub.loc[qstw_only_attack].copy()
                selected["q"] = q_value
                selected["static_threshold"] = static_threshold
                selected["qstw_only_reason"] = "accepted_source_attack_vetoed_only_by_budgeted_qstw"
                qstw_only_rows.append(selected)
                q_case_rows.append(selected)

                for _, case in selected.iterrows():
                    center_window = int(case["window_id"])
                    lo = center_window - trajectory_radius
                    hi = center_window + trajectory_radius
                    traj = sub[(sub["window_id"] >= lo) & (sub["window_id"] <= hi)].copy()
                    traj["q"] = q_value
                    traj["center_window_id"] = center_window
                    traj["relative_window"] = pd.to_numeric(traj["window_id"], errors="coerce") - center_window
                    traj["static_veto"] = static_veto[traj.index].astype(int)
                    traj["qstw_veto"] = qstw_veto[traj.index].astype(int)
                    traj["qstw_only_veto"] = (qstw_only[traj.index]).astype(int)
                    trajectory_rows.append(traj)

        for selected in q_case_rows:
            for _, case in selected.head(1).iterrows():
                plot_case_trajectory(
                    merged=merged,
                    variant=str(case["variant"]),
                    center_window=int(case["window_id"]),
                    q_value=q_value,
                    q_col=q_col,
                    output_dir=figure_dir,
                    radius=trajectory_radius,
                )

    partition_df = pd.DataFrame(partition_rows)
    qstw_only_df = pd.concat(qstw_only_rows, ignore_index=True) if qstw_only_rows else pd.DataFrame()
    trajectory_df = pd.concat(trajectory_rows, ignore_index=True) if trajectory_rows else pd.DataFrame()

    partition_df.to_csv(output_dir / "qstw_static_vs_budgeted_partitions.csv", index=False)
    if not qstw_only_df.empty:
        keep_cols = [
            "variant",
            "q",
            "window_id",
            "source_phase",
            "source_row_count",
            "source_label",
            "source_attack_ratio",
            "source_malicious_row_count",
            "source_subLabel_mode",
            "source_subLabelCat_mode",
            "static_qrkw_risk",
            "temporal_qrkw_risk",
            "accumulation_risk",
            "contrastive_self_witness_risk",
            "multiscale_fusion_risk",
            "qstw_stack_risk",
            "static_threshold",
            "qrkw_score",
            "qrkw_threshold",
            "base_decision_path",
            "decision_path",
            "verify_reason",
        ]
        keep_cols = [col for col in keep_cols if col in qstw_only_df.columns]
        qstw_only_df[keep_cols].to_csv(output_dir / "qstw_only_source_attack_windows.csv", index=False)
    else:
        qstw_only_df.to_csv(output_dir / "qstw_only_source_attack_windows.csv", index=False)

    if not trajectory_df.empty:
        keep_cols = [
            "variant",
            "q",
            "center_window_id",
            "window_id",
            "relative_window",
            "source_attack",
            "base_accept",
            "source_phase",
            "source_attack_ratio",
            "source_subLabel_mode",
            "source_subLabelCat_mode",
            "static_qrkw_risk",
            "temporal_qrkw_risk",
            "accumulation_risk",
            "contrastive_self_witness_risk",
            "multiscale_fusion_risk",
            "qstw_stack_risk",
            "static_veto",
            "qstw_veto",
            "qstw_only_veto",
        ]
        keep_cols = [col for col in keep_cols if col in trajectory_df.columns]
        trajectory_df[keep_cols].to_csv(output_dir / "qstw_only_case_trajectories.csv", index=False)
    else:
        trajectory_df.to_csv(output_dir / "qstw_only_case_trajectories.csv", index=False)

    return partition_df, qstw_only_df


def plot_case_trajectory(
    *,
    merged: pd.DataFrame,
    variant: str,
    center_window: int,
    q_value: float,
    q_col: str,
    output_dir: Path,
    radius: int,
) -> None:
    sub = merged[merged["variant"].eq(variant)].sort_values("window_id").reset_index(drop=True)
    window_id = pd.to_numeric(sub["window_id"], errors="coerce").to_numpy(dtype=int)
    mask = (window_id >= center_window - radius) & (window_id <= center_window + radius)
    traj = sub.loc[mask].copy()
    if traj.empty:
        return
    x = pd.to_numeric(traj["window_id"], errors="coerce").to_numpy(dtype=float) - float(center_window)
    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=180)
    lines = [
        ("static_qrkw_risk", "Static QRKW risk", "#2f6f73"),
        ("temporal_qrkw_risk", "Temporal QRKW risk", "#8a4f8f"),
        ("accumulation_risk", "Accumulation risk", "#9b6a2f"),
        ("contrastive_self_witness_risk", "Contrastive risk", "#3f7fbf"),
        ("multiscale_fusion_risk", "Multiscale risk", "#b03a2e"),
    ]
    for col, label, color in lines:
        if col in traj.columns:
            y = pd.to_numeric(traj[col], errors="coerce").to_numpy(dtype=float)
            ax.plot(x, y, marker="o", linewidth=1.8, markersize=3.5, color=color, label=label)
    if q_col in traj.columns:
        decision = traj[q_col].astype(int).to_numpy(dtype=float)
        ax.fill_between(x, 0.0, decision, color="#d9d2c3", alpha=0.20, step="mid", label="Budgeted QSTW veto")
    ax.axvline(0, color="#202020", linestyle="--", linewidth=1.0)
    ax.set_title(f"QSTW-only source-attack veto: {variant}, q={q_value:.2f}, window={center_window}")
    ax.set_xlabel("Relative window")
    ax.set_ylabel("Witness risk")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    stem = f"qstw_only_case_{variant}_q{q_key(q_value)}_w{center_window}"
    fig.savefig(output_dir / f"{stem}.png", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def seeded_risk_maps_for_variants(
    raw_frames: Mapping[str, pd.DataFrame],
    seed: int,
    variants: Sequence[str],
) -> Dict[str, Dict[str, np.ndarray]]:
    risk_maps: Dict[str, Dict[str, np.ndarray]] = {}
    static_scores: Dict[str, np.ndarray] = {}
    for variant in variants:
        df = raw_frames[variant]
        source_attack = source_attack_mask(df)
        base_accept = bool_col(df, "base_accept")
        calibration_mask = base_accept & ~source_attack
        if source_attack.any():
            first_attack_idx = int(np.argmax(source_attack))
            calibration_mask = calibration_mask & (np.arange(len(df)) < first_attack_idx)
        matrix = qstw._residual_matrix(df)
        cal_matrix = matrix[calibration_mask]
        if cal_matrix.shape[0] < 16:
            cal_matrix = matrix[base_accept & ~source_attack]
        proto_idx = select_seeded_prototypes(cal_matrix, max_count=32, seed=seed)
        prototypes = cal_matrix[proto_idx, :]
        benign_reference = np.median(cal_matrix, axis=0)

        static_score = qstw._kernel_scores(matrix, prototypes)
        static_scores[variant] = static_score
        static_risk = 1.0 - static_score

        temporal = qstw._temporal_matrix(df)
        cal_temporal = temporal[calibration_mask]
        if cal_temporal.shape[0] < 16:
            cal_temporal = temporal[base_accept & ~source_attack]
        temp_proto_idx = select_seeded_prototypes(cal_temporal, max_count=32, seed=seed + 1009)
        temporal_score = qstw._kernel_scores(temporal, cal_temporal[temp_proto_idx, :])
        temporal_risk = 1.0 - temporal_score

        benign_scores = static_score[calibration_mask & np.isfinite(static_score)]
        if benign_scores.size < 16:
            benign_scores = static_score[base_accept & ~source_attack & np.isfinite(static_score)]
        ref = float(np.quantile(benign_scores, 0.03)) if benign_scores.size else 0.95
        scale = float(np.quantile(benign_scores, 0.75) - np.quantile(benign_scores, 0.25)) if benign_scores.size else 0.01
        accumulation = qstw._accumulation_risk(static_score, base_accept, ref=ref, scale=max(scale, 0.002), decay=0.96)

        risk_maps[variant] = {
            "static_qrkw": static_risk,
            "temporal_qrkw": temporal_risk,
            "accumulation": accumulation,
            "contrastive_self_witness": qstw._contrastive_risk(matrix, prototypes, benign_reference),
        }

    add_seeded_multiscale(raw_frames, risk_maps, static_scores)
    return risk_maps


def add_seeded_multiscale(
    raw_frames: Mapping[str, pd.DataFrame],
    risk_maps: Dict[str, Dict[str, np.ndarray]],
    static_scores: Mapping[str, np.ndarray],
) -> None:
    if "provenance_30s_full" in raw_frames and "provenance_60s_full" in raw_frames:
        df30 = raw_frames["provenance_30s_full"]
        df60 = raw_frames["provenance_60s_full"]
        q30 = static_scores["provenance_30s_full"]
        q60 = static_scores["provenance_60s_full"]

        score60 = dict(zip(pd.to_numeric(df60["window_id"], errors="coerce").astype(int), q60))
        mapped = np.asarray(
            [score60.get(int(w // 2), np.nan) for w in pd.to_numeric(df30["window_id"], errors="coerce").fillna(-1).to_numpy(dtype=int)],
            dtype=float,
        )
        risk_maps["provenance_30s_full"]["multiscale_fusion"] = np.nanmax(
            np.vstack([1.0 - q30, 1.0 - mapped, np.abs(q30 - mapped)]),
            axis=0,
        )

        df30_child = pd.DataFrame(
            {
                "parent_60": (pd.to_numeric(df30["window_id"], errors="coerce") // 2).astype("Int64"),
                "score": q30,
            }
        )
        child = df30_child.groupby("parent_60")["score"].agg(["min", "mean"]).reset_index()
        child_min = dict(zip(child["parent_60"].astype(int), pd.to_numeric(child["min"], errors="coerce")))
        child_mean = dict(zip(child["parent_60"].astype(int), pd.to_numeric(child["mean"], errors="coerce")))
        wids = pd.to_numeric(df60["window_id"], errors="coerce").fillna(-1).to_numpy(dtype=int)
        cmin = np.asarray([child_min.get(int(w), np.nan) for w in wids], dtype=float)
        cmean = np.asarray([child_mean.get(int(w), np.nan) for w in wids], dtype=float)
        risk_maps["provenance_60s_full"]["multiscale_fusion"] = np.nanmax(
            np.vstack([1.0 - q60, 1.0 - cmin, np.abs(q60 - cmean)]),
            axis=0,
        )


def build_seed_stability(
    scores: pd.DataFrame,
    raw_frames: Mapping[str, pd.DataFrame],
    output_dir: Path,
    seeds: Sequence[int],
    q_value: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = {variant: raw_frames[variant] for variant in MAIN_VARIANTS if variant in raw_frames}
    run_rows = []
    for variant, sub in scores[scores["variant"].isin(MAIN_VARIANTS)].groupby("variant", sort=False):
        source_attack = sub["source_attack"].astype(bool).to_numpy()
        base_accept = sub["base_accept"].astype(bool).to_numpy()
        static_risk = pd.to_numeric(sub["static_qrkw_risk"], errors="coerce").to_numpy(dtype=float)
        reference_static = evaluate_single_risk(
            variant=variant,
            method="reference_static_qrkw",
            risk=static_risk,
            source_attack=source_attack,
            base_accept=base_accept,
            q_value=q_value,
        )
        reference_static["seed"] = -1
        reference_static["stability_mode"] = "fixed_pipeline_reference"
        run_rows.append(reference_static)
        q_col = f"budgeted_qstw_gate_q{q_key(q_value)}_veto"
        if q_col in sub.columns:
            reference_qstw = summarize_veto(
                variant=variant,
                method="reference_budgeted_qstw",
                q_value=q_value,
                source_attack=source_attack,
                base_accept=base_accept,
                veto=sub[q_col].astype(bool).to_numpy(),
                threshold="from_existing_qstw_scores",
                seed=-1,
            )
            reference_qstw["stability_mode"] = "fixed_pipeline_reference"
            run_rows.append(reference_qstw)
    for seed in seeds:
        risk_maps = seeded_risk_maps_for_variants(frames, seed=seed, variants=tuple(frames.keys()))
        for variant, df in frames.items():
            source_attack = source_attack_mask(df)
            base_accept = bool_col(df, "base_accept")
            static_row = evaluate_single_risk(
                variant=variant,
                method="seeded_static_qrkw",
                risk=risk_maps[variant]["static_qrkw"],
                source_attack=source_attack,
                base_accept=base_accept,
                q_value=q_value,
            )
            static_row["seed"] = seed
            static_row["method"] = "seeded_recomputed_static_qrkw"
            static_row["stability_mode"] = "seeded_recomputed_prototypes"
            run_rows.append(static_row)
            veto, thresholds = budgeted_veto(df, risk_maps[variant], q_value, COMPONENTS)
            qstw_row = summarize_veto(
                variant=variant,
                method="seeded_recomputed_budgeted_qstw",
                q_value=q_value,
                source_attack=source_attack,
                base_accept=base_accept,
                veto=veto,
                threshold=";".join(f"{key}:{value:.6g}" for key, value in thresholds.items()),
                seed=seed,
            )
            qstw_row["stability_mode"] = "seeded_recomputed_prototypes"
            run_rows.append(qstw_row)
    runs = pd.DataFrame(run_rows)
    summary = (
        runs.groupby(["variant", "method", "stability_mode", "q"], as_index=False)
        .agg(
            seeds=("seed", lambda x: int((pd.Series(x) >= 0).sum())),
            attack_before=("attack_before", "first"),
            attack_veto_mean=("attack_veto", "mean"),
            attack_veto_std=("attack_veto", "std"),
            attack_veto_min=("attack_veto", "min"),
            attack_veto_max=("attack_veto", "max"),
            attack_veto_rate_mean=("attack_veto_rate", "mean"),
            attack_veto_rate_std=("attack_veto_rate", "std"),
            benign_cost_mean=("benign_cost", "mean"),
            benign_cost_std=("benign_cost", "std"),
            benign_cost_min=("benign_cost", "min"),
            benign_cost_max=("benign_cost", "max"),
        )
        .reset_index(drop=True)
    )
    runs.to_csv(output_dir / "qstw_seed_stability_runs.csv", index=False)
    summary.to_csv(output_dir / "qstw_seed_stability_summary.csv", index=False)
    return runs, summary


def write_readme(
    output_dir: Path,
    *,
    ablation: pd.DataFrame,
    partitions: pd.DataFrame,
    qstw_only: pd.DataFrame,
    stability: pd.DataFrame,
) -> None:
    lines = [
        "# QSTW Next-Level Analysis",
        "",
        "This folder contains the follow-up analyses requested after the first QSTW result:",
        "",
        "- prototype seed stability",
        "- static QRKW vs budgeted QSTW veto partitions",
        "- QSTW-only source-attack case windows and trajectories",
        "- budgeted witness-gate ablation",
        "",
        "## Files",
        "",
        "| File | Meaning |",
        "| --- | --- |",
        "| `qstw_seed_stability_runs.csv` | Per-seed seeded prototype results for provenance 30s/60s at q=0.05. |",
        "| `qstw_seed_stability_summary.csv` | Mean/std seed-stability summary. |",
        "| `qstw_budgeted_gate_ablation.csv` | Static, static+single-witness, and full budgeted QSTW ablation. |",
        "| `qstw_static_vs_budgeted_partitions.csv` | Both/static-only/QSTW-only/neither veto partitions. |",
        "| `qstw_only_source_attack_windows.csv` | Accepted source-attack windows vetoed only by budgeted QSTW. |",
        "| `qstw_only_case_trajectories.csv` | Local trajectories around QSTW-only source-attack windows. |",
        "| `figures/` | Trajectory figures for representative QSTW-only cases. |",
        "",
        "## Key Read",
        "",
    ]
    if not stability.empty:
        main = stability[stability["variant"].isin(MAIN_VARIANTS)].copy()
        for _, row in main.iterrows():
            attack_std = row["attack_veto_std"]
            cost_std = row["benign_cost_std"]
            attack_std_text = "fixed" if pd.isna(attack_std) else f"{attack_std:.2f}"
            cost_std_text = "fixed" if pd.isna(cost_std) else f"{cost_std * 100.0:.2f}%"
            lines.append(
                f"- {row['variant']} / {row['method']}: "
                f"attack veto {row['attack_veto_mean']:.2f} +/- {attack_std_text}, "
                f"benign cost {row['benign_cost_mean'] * 100.0:.2f}% +/- {cost_std_text}."
            )
    if not qstw_only.empty:
        unique_cases = qstw_only[["variant", "window_id"]].drop_duplicates().shape[0]
        lines.append("")
        lines.append(f"- QSTW-only source-attack rows found: {len(qstw_only)} across {unique_cases} unique variant/window cases.")
    if not partitions.empty:
        lines.append("")
        lines.append("- The partition table should be used to separate true QSTW-only contribution from static-only and shared vetoes.")
    lines.append("")
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build next-level QSTW analysis artifacts.")
    parser.add_argument("--scores", default="results/qstw_native/qstw_native_witness_stack_scores.csv")
    parser.add_argument("--output-dir", default="results/qstw_native/next_level")
    parser.add_argument("--q-values", default="0.03,0.05")
    parser.add_argument("--seed-q", type=float, default=0.05)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--trajectory-radius", type=int, default=12)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    q_values = [float(item.strip()) for item in str(args.q_values).split(",") if item.strip()]
    seeds = [int(item.strip()) for item in str(args.seeds).split(",") if item.strip()]

    scores = load_scores(Path(args.scores))
    raw_frames = load_raw_variant_frames()
    ablation = build_budgeted_ablation(scores, output_dir, q_values=q_values)
    partitions, qstw_only = build_partitions_and_cases(
        scores,
        raw_frames,
        output_dir,
        q_values=q_values,
        trajectory_radius=args.trajectory_radius,
    )
    _, stability = build_seed_stability(scores, raw_frames, output_dir, seeds=seeds, q_value=args.seed_q)
    write_readme(output_dir, ablation=ablation, partitions=partitions, qstw_only=qstw_only, stability=stability)

    print(f"saved: {output_dir}")
    for name in [
        "qstw_seed_stability_summary.csv",
        "qstw_budgeted_gate_ablation.csv",
        "qstw_static_vs_budgeted_partitions.csv",
        "qstw_only_source_attack_windows.csv",
        "qstw_only_case_trajectories.csv",
    ]:
        print(f"saved: {output_dir / name}")


if __name__ == "__main__":
    main()
