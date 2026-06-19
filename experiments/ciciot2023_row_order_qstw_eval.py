from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from experiments.qstw_native_witness_stack_eval import (
    _bool_col,
    _budget_for_q,
    _contrastive_risk,
    _evaluate_budgeted_gate,
    _evaluate_component,
    _kernel_scores,
    _accumulation_risk,
    _residual_matrix,
    _risk_percentile,
    _score_col,
    _select_prototypes,
    _source_attack_mask,
    _temporal_matrix,
)


DATASET = "CICIoT2023"
SCOPE = "stage2_pilot_network_only_row_order_stress_test"
ORDER_MODE = "source_split_then_source_row_number"
VARIANT = "ciciot2023_stage2_pilot"


def ratio(num: int, den: int) -> float:
    return float(num) / float(den) if den else float("nan")


def _load_ordered_frame(sim_csv: Path, features_csv: Path) -> pd.DataFrame:
    sim = pd.read_csv(sim_csv, low_memory=False)
    features = pd.read_csv(features_csv, low_memory=False)
    meta_cols = [
        "window_id",
        "source_category",
        "source_label_text",
        "source_subcategory",
        "source_split",
        "source_row_number",
    ]
    available = [col for col in meta_cols if col in features.columns]
    df = sim.merge(features[available], on="window_id", how="left").copy()

    split_rank = {"train": 0, "validation": 1, "test": 2}
    df["_split_rank"] = df.get("source_split", "unknown").map(split_rank).fillna(99).astype(int)
    df["_source_row_number_sort"] = pd.to_numeric(df.get("source_row_number", np.nan), errors="coerce")
    df["_window_id_sort"] = pd.to_numeric(df.get("window_id", np.nan), errors="coerce")
    df = df.sort_values(
        ["_split_rank", "_source_row_number_sort", "_window_id_sort"],
        kind="mergesort",
    ).reset_index(drop=True)
    df["qstw_row_order_index"] = np.arange(len(df), dtype=int)
    return df.drop(columns=["_split_rank", "_source_row_number_sort", "_window_id_sort"])


def _calibration_mask(df: pd.DataFrame) -> np.ndarray:
    source_attack = _source_attack_mask(df).to_numpy(dtype=bool)
    base_accept = _bool_col(df, "base_accept").to_numpy(dtype=bool)
    score = _score_col(df).to_numpy(dtype=float)
    mask = base_accept & ~source_attack & np.isfinite(score)
    if int(mask.sum()) < 16:
        mask = ~source_attack & np.isfinite(score)
    if int(mask.sum()) < 16:
        mask = np.isfinite(score)
    return mask


def _build_risk_map(df: pd.DataFrame) -> dict[str, np.ndarray]:
    source_attack = _source_attack_mask(df).to_numpy(dtype=bool)
    base_accept = _bool_col(df, "base_accept").to_numpy(dtype=bool)
    calibration = _calibration_mask(df)

    matrix = _residual_matrix(df)
    cal_matrix = matrix[calibration]
    proto_idx = _select_prototypes(cal_matrix, max_count=32)
    prototypes = cal_matrix[proto_idx, :]
    benign_reference = np.median(cal_matrix, axis=0)

    static_score = _score_col(df).fillna(1.0).to_numpy(dtype=float)
    static_risk = 1.0 - static_score

    temporal = _temporal_matrix(df)
    cal_temporal = temporal[calibration]
    temp_proto = cal_temporal[_select_prototypes(cal_temporal, max_count=32), :]
    temporal_score = _kernel_scores(temporal, temp_proto)
    temporal_risk = 1.0 - temporal_score

    benign_scores = static_score[calibration & np.isfinite(static_score)]
    ref = float(np.quantile(benign_scores, 0.03)) if benign_scores.size else 0.95
    scale = float(np.quantile(benign_scores, 0.75) - np.quantile(benign_scores, 0.25)) if benign_scores.size else 0.01
    accumulation = _accumulation_risk(static_score, base_accept, ref=ref, scale=max(scale, 0.002), decay=0.96)

    contrastive = _contrastive_risk(matrix, prototypes, benign_reference)
    risk_map = {
        "static_qrkw": static_risk,
        "temporal_qrkw": temporal_risk,
        "accumulation": accumulation,
        "contrastive_self_witness": contrastive,
    }

    benign = base_accept & ~source_attack
    percentile_components = [
        _risk_percentile(risk_map["temporal_qrkw"], benign),
        _risk_percentile(risk_map["accumulation"], benign),
        _risk_percentile(risk_map["contrastive_self_witness"], benign),
    ]
    risk_map["qstw_stack"] = np.nanmax(np.vstack(percentile_components), axis=0)
    return risk_map


def _component_veto(
    *,
    risk: np.ndarray,
    base_accept: np.ndarray,
    source_attack: np.ndarray,
    q_value: float,
) -> tuple[np.ndarray, float]:
    accepted_benign = base_accept & ~source_attack & np.isfinite(risk)
    benign_values = risk[accepted_benign]
    if benign_values.size == 0:
        return np.zeros((risk.shape[0],), dtype=bool), float("nan")
    threshold = float(np.quantile(benign_values, 1.0 - float(q_value)))
    return np.isfinite(risk) & (risk >= threshold), threshold


def _summarize_veto_by_category(
    *,
    df: pd.DataFrame,
    component: str,
    q_value: float,
    veto: np.ndarray,
    threshold: Any,
) -> list[dict[str, Any]]:
    source_attack = _source_attack_mask(df).to_numpy(dtype=bool)
    base_accept = _bool_col(df, "base_accept").to_numpy(dtype=bool)
    category = df.get("source_category", pd.Series("unknown", index=df.index)).fillna("unknown").astype(str)
    rows: list[dict[str, Any]] = []
    for cat in sorted(category.unique()):
        mask = category.eq(cat).to_numpy(dtype=bool)
        attack_before = int((base_accept & source_attack & mask).sum())
        benign_before = int((base_accept & ~source_attack & mask).sum())
        attack_veto = int((base_accept & source_attack & mask & veto).sum())
        benign_veto = int((base_accept & ~source_attack & mask & veto).sum())
        rows.append(
            {
                "dataset": DATASET,
                "evaluation_scope": SCOPE,
                "order_mode": ORDER_MODE,
                "temporal_claim_allowed": False,
                "variant": VARIANT,
                "component": component,
                "q": float(q_value),
                "risk_threshold": threshold,
                "category": cat,
                "windows": int(mask.sum()),
                "source_attack_windows": int((source_attack & mask).sum()),
                "source_benign_windows": int((~source_attack & mask).sum()),
                "accepted_attack_before_stage3": attack_before,
                "attack_vetoed_by_stage3": attack_veto,
                "remaining_false_trust": int(attack_before - attack_veto),
                "attack_veto_rate": ratio(attack_veto, attack_before),
                "accepted_benign_before_stage3": benign_before,
                "benign_vetoed_by_stage3": benign_veto,
                "benign_veto_cost": ratio(benign_veto, benign_before),
            }
        )
    return rows


def _write_report(overall: pd.DataFrame, by_category: pd.DataFrame, output_dir: Path) -> None:
    lines = [
        "# CICIoT2023 Row-Order QSTW Stress-Test",
        "",
        "Scope: external network-only CICIoT2023 stage2 pilot.",
        "CICIoT2023 has no explicit timestamp/order column, so this is a supplementary row-order stress-test, not a temporal QSTW claim.",
        "",
        "## Overall q=0.03/0.05",
        "",
        "| Component | q | Attack vetoed | Attack before | Attack veto (%) | Benign cost (%) | Remaining false trust |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    view = overall[overall["q"].isin([0.03, 0.05])].copy()
    order = {
        "static_qrkw": 0,
        "temporal_qrkw": 1,
        "accumulation": 2,
        "contrastive_self_witness": 3,
        "qstw_stack": 4,
        "budgeted_qstw_gate": 5,
    }
    view["_order"] = view["component"].map(order).fillna(99).astype(int)
    view = view.sort_values(["q", "_order", "component"])
    for _, row in view.iterrows():
        lines.append(
            f"| {row['component']} | {float(row['q']):.2f} | {int(row['attack_veto'])} | "
            f"{int(row['attack_before'])} | {float(row['attack_veto_rate']) * 100.0:.2f} | "
            f"{float(row['benign_cost']) * 100.0:.2f} | {int(row['remaining_false_trust'])} |"
        )

    lines.extend(
        [
            "",
            "## Category q=0.05 Budgeted Gate",
            "",
            "| Category | Attack before | Attack vetoed | Attack veto (%) | Remaining false trust |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    cat_view = by_category[
        by_category["component"].eq("budgeted_qstw_gate") & by_category["q"].eq(0.05)
    ].copy()
    cat_view = cat_view[cat_view["source_attack_windows"] > 0]
    cat_view = cat_view.sort_values("attack_veto_rate", ascending=False, na_position="last")
    for _, row in cat_view.iterrows():
        lines.append(
            f"| {row['category']} | {int(row['accepted_attack_before_stage3'])} | "
            f"{int(row['attack_vetoed_by_stage3'])} | {float(row['attack_veto_rate']) * 100.0:.2f} | "
            f"{int(row['remaining_false_trust'])} |"
        )

    lines.extend(
        [
            "",
            "## Limitation",
            "",
            "Use these rows to inspect robustness and trade-off only. The main QSTW evidence remains CICAPT provenance-native, where temporal/provenance order is semantically available.",
            "",
        ]
    )
    output_dir.joinpath("README.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate(
    *,
    sim_csv: Path,
    features_csv: Path,
    output_dir: Path,
    q_values: Sequence[float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = _load_ordered_frame(sim_csv, features_csv)
    risk_map = _build_risk_map(df)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    score_frame = pd.DataFrame(
        {
            "dataset": DATASET,
            "evaluation_scope": SCOPE,
            "order_mode": ORDER_MODE,
            "temporal_claim_allowed": False,
            "variant": VARIANT,
            "window_id": df["window_id"],
            "source_split": df.get("source_split", pd.Series("", index=df.index)),
            "source_row_number": df.get("source_row_number", pd.Series(np.nan, index=df.index)),
            "source_category": df.get("source_category", pd.Series("unknown", index=df.index)),
            "source_label_text": df.get("source_label_text", pd.Series("unknown", index=df.index)),
            "source_attack": _source_attack_mask(df).astype(int),
            "base_accept": _bool_col(df, "base_accept").astype(int),
            "qstw_row_order_index": df["qstw_row_order_index"],
        }
    )
    for component, risk in risk_map.items():
        score_frame[f"{component}_risk"] = risk
        rows.extend(_evaluate_component(variant=VARIANT, component=component, risk=risk, df=df, q_values=q_values))

    budget_rows, budget_veto = _evaluate_budgeted_gate(
        variant=VARIANT,
        df=df,
        risk_map=risk_map,
        q_values=q_values,
    )
    rows.extend(budget_rows)
    for q_value, veto in budget_veto.items():
        q_key = str(q_value).replace(".", "_")
        score_frame[f"budgeted_qstw_gate_q{q_key}_veto"] = veto.astype(int)

    overall = pd.DataFrame(rows)
    overall.insert(0, "dataset", DATASET)
    overall.insert(1, "evaluation_scope", SCOPE)
    overall.insert(2, "order_mode", ORDER_MODE)
    overall.insert(3, "temporal_claim_allowed", False)

    source_attack = _source_attack_mask(df).to_numpy(dtype=bool)
    base_accept = _bool_col(df, "base_accept").to_numpy(dtype=bool)
    category_rows: list[dict[str, Any]] = []
    for q_value in q_values:
        for component, risk in risk_map.items():
            veto, threshold = _component_veto(
                risk=risk,
                base_accept=base_accept,
                source_attack=source_attack,
                q_value=float(q_value),
            )
            category_rows.extend(
                _summarize_veto_by_category(
                    df=df,
                    component=component,
                    q_value=float(q_value),
                    veto=veto,
                    threshold=threshold,
                )
            )
        budget_v = budget_veto[float(q_value)]
        category_rows.extend(
            _summarize_veto_by_category(
                df=df,
                component="budgeted_qstw_gate",
                q_value=float(q_value),
                veto=budget_v,
                threshold=";".join(f"{key}:{value:.6g}" for key, value in _budget_for_q(float(q_value)).items()),
            )
        )

    by_category = pd.DataFrame(category_rows)
    overall.to_csv(output_dir / "ciciot2023_row_order_qstw_eval.csv", index=False)
    by_category.to_csv(output_dir / "ciciot2023_row_order_qstw_by_category.csv", index=False)
    score_frame.to_csv(output_dir / "ciciot2023_row_order_qstw_scores.csv", index=False)
    _write_report(overall, by_category, output_dir)
    return overall, by_category


def main() -> None:
    parser = argparse.ArgumentParser(description="CICIoT2023 supplementary row-order QSTW stress-test.")
    parser.add_argument(
        "--sim-csv",
        default="results/ciciot2023/stage2_static_qrkw/tables/sim_S3_A0_s3_qrkw_strongq.csv",
    )
    parser.add_argument("--features-csv", default="data/processed/ciciot2023_stage2_pilot/features.csv")
    parser.add_argument("--output-dir", default="results/ciciot2023/stage3_row_order_qstw")
    parser.add_argument("--q-values", default="0.01,0.02,0.03,0.05,0.08,0.10")
    args = parser.parse_args()

    q_values = [float(item.strip()) for item in str(args.q_values).split(",") if item.strip()]
    overall, by_category = evaluate(
        sim_csv=Path(args.sim_csv),
        features_csv=Path(args.features_csv),
        output_dir=Path(args.output_dir),
        q_values=q_values,
    )
    print(f"saved: {Path(args.output_dir) / 'ciciot2023_row_order_qstw_eval.csv'}")
    print(f"saved: {Path(args.output_dir) / 'ciciot2023_row_order_qstw_by_category.csv'}")
    view = overall[overall["q"].isin([0.03, 0.05])][
        ["component", "q", "attack_veto", "attack_before", "attack_veto_rate", "benign_cost", "remaining_false_trust"]
    ]
    print(view.to_string(index=False))
    cat = by_category[
        by_category["component"].eq("budgeted_qstw_gate")
        & by_category["q"].eq(0.05)
        & (by_category["source_attack_windows"] > 0)
    ][["category", "accepted_attack_before_stage3", "attack_vetoed_by_stage3", "attack_veto_rate"]]
    print(cat.sort_values("attack_veto_rate", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
