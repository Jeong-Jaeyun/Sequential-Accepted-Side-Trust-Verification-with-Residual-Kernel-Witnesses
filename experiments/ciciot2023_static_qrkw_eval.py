from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


METHOD_LABELS = {
    "s3_only": "S3/MEV only",
    "s3_strongq": "S3 + StrongQ",
    "s3_qbm_strongq": "S3 + StrongQ + old QBM-style gate",
    "s3_qrkw_strongq": "S3 + StrongQ + QRKW",
}


def bool_col(df: pd.DataFrame, column: str, default: bool = False) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=bool)
    series = df[column]
    if series.dtype == bool:
        return series.fillna(default)
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().any():
        return numeric.fillna(1.0 if default else 0.0) > 0.0
    return series.astype(str).str.lower().isin({"true", "1", "yes", "y"})


def num_col(df: pd.DataFrame, column: str, default: float = np.nan) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce")


def ratio(num: int, den: int) -> float:
    return float(num) / float(den) if den else float("nan")


def method_from_path(path: Path) -> str:
    stem = path.stem
    prefix = "sim_S3_A0_"
    if stem.startswith(prefix):
        return stem[len(prefix) :]
    return stem


def load_with_metadata(sim_path: Path, features: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    method = method_from_path(sim_path)
    df = pd.read_csv(sim_path, low_memory=False)
    meta_cols = [
        "window_id",
        "source_category",
        "source_label_text",
        "source_subcategory",
        "source_split",
        "source_row_number",
    ]
    available = [col for col in meta_cols if col in features.columns]
    df = df.merge(features[available], on="window_id", how="left")
    return method, df


def stage2_fields(method: str, df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    if "qrkw" in method:
        veto = bool_col(df, "qrkw_stage2_veto") | bool_col(df, "qbm_stage2_veto")
        score = num_col(df, "qrkw_score").combine_first(num_col(df, "q_score"))
        threshold = num_col(df, "qrkw_threshold").combine_first(num_col(df, "qbm_threshold"))
    elif "qbm" in method:
        veto = bool_col(df, "qbm_stage2_veto")
        score = num_col(df, "q_score")
        threshold = num_col(df, "qbm_threshold")
    else:
        veto = pd.Series(False, index=df.index, dtype=bool)
        score = pd.Series(np.nan, index=df.index, dtype=float)
        threshold = pd.Series(np.nan, index=df.index, dtype=float)
    return veto, score, threshold


def base_accept_mask(method: str, df: pd.DataFrame) -> pd.Series:
    if "qbm" in method or "qrkw" in method:
        return bool_col(df, "base_accept")
    return bool_col(df, "commit")


def summarize(method: str, df: pd.DataFrame) -> dict[str, Any]:
    source_attack = bool_col(df, "source_label") | (num_col(df, "source_attack_ratio", 0.0).fillna(0.0) > 0.0)
    source_benign = ~source_attack
    base_accept = base_accept_mask(method, df)
    commit = bool_col(df, "commit")
    veto, score, threshold = stage2_fields(method, df)

    accepted_attack_before = int((base_accept & source_attack).sum())
    accepted_benign_before = int((base_accept & source_benign).sum())
    attack_vetoed = int((veto & source_attack).sum())
    benign_vetoed = int((veto & source_benign).sum())
    remaining_false_trust = int((commit & source_attack).sum())
    return {
        "dataset": "CICIoT2023",
        "evaluation_scope": "category_balanced_stage2_pilot_network_only",
        "pipeline_mode": method,
        "method": METHOD_LABELS.get(method, method),
        "windows": int(len(df)),
        "source_attack_windows": int(source_attack.sum()),
        "source_benign_windows": int(source_benign.sum()),
        "base_accept_windows": int(base_accept.sum()),
        "base_accept_rate": ratio(int(base_accept.sum()), int(len(df))),
        "accepted_attack_before_stage2": accepted_attack_before,
        "attack_vetoed_by_stage2": attack_vetoed,
        "remaining_false_trust": remaining_false_trust,
        "attack_veto_rate": ratio(attack_vetoed, accepted_attack_before),
        "remaining_false_trust_rate": ratio(remaining_false_trust, accepted_attack_before),
        "accepted_benign_before_stage2": accepted_benign_before,
        "benign_vetoed_by_stage2": benign_vetoed,
        "benign_veto_cost": ratio(benign_vetoed, accepted_benign_before),
        "benign_remaining_accept": int((commit & source_benign).sum()),
        "stage2_score_attack_mean": float(score[source_attack & base_accept].mean()),
        "stage2_score_benign_mean": float(score[source_benign & base_accept].mean()),
        "stage2_threshold_final": float(threshold.dropna().iloc[-1]) if threshold.dropna().size else float("nan"),
        "soft_score_attack_mean": float(num_col(df.loc[source_attack], "soft_score").mean()),
        "soft_score_benign_mean": float(num_col(df.loc[source_benign], "soft_score").mean()),
        "strongq_called_rate": float(num_col(df, "strongq_called", 0.0).fillna(0.0).mean()),
        "gray_rate": float(num_col(df, "gray_zone_flag", 0.0).fillna(0.0).mean()),
    }


def summarize_by_category(method: str, df: pd.DataFrame) -> list[dict[str, Any]]:
    category = df.get("source_category", pd.Series("unknown", index=df.index)).fillna("unknown").astype(str)
    label = df.get("source_label_text", pd.Series("unknown", index=df.index)).fillna("unknown").astype(str)
    source_attack = bool_col(df, "source_label") | (num_col(df, "source_attack_ratio", 0.0).fillna(0.0) > 0.0)
    source_benign = ~source_attack
    base_accept = base_accept_mask(method, df)
    commit = bool_col(df, "commit")
    veto, score, threshold = stage2_fields(method, df)

    rows = []
    for cat in sorted(category.unique()):
        mask = category.eq(cat)
        accepted = base_accept & mask
        cat_attack = source_attack & mask
        accepted_attack_before = int((accepted & source_attack).sum())
        accepted_benign_before = int((accepted & source_benign).sum())
        attack_vetoed = int((veto & cat_attack).sum())
        benign_vetoed = int((veto & mask & source_benign).sum())
        rows.append(
            {
                "dataset": "CICIoT2023",
                "pipeline_mode": method,
                "method": METHOD_LABELS.get(method, method),
                "category": cat,
                "top_label": label.loc[mask].value_counts().idxmax() if int(mask.sum()) else "",
                "windows": int(mask.sum()),
                "source_attack_windows": int(cat_attack.sum()),
                "source_benign_windows": int((source_benign & mask).sum()),
                "base_accept_windows": int(accepted.sum()),
                "base_accept_rate": ratio(int(accepted.sum()), int(mask.sum())),
                "accepted_attack_before_stage2": accepted_attack_before,
                "attack_vetoed_by_stage2": attack_vetoed,
                "remaining_false_trust": int((commit & cat_attack).sum()),
                "attack_veto_rate": ratio(attack_vetoed, accepted_attack_before),
                "accepted_benign_before_stage2": accepted_benign_before,
                "benign_vetoed_by_stage2": benign_vetoed,
                "benign_veto_cost": ratio(benign_vetoed, accepted_benign_before),
                "stage2_score_mean": float(score[accepted].mean()),
                "stage2_threshold_final": float(threshold.dropna().iloc[-1]) if threshold.dropna().size else float("nan"),
                "soft_score_mean": float(num_col(df.loc[mask], "soft_score").mean()),
            }
        )
    return rows


def write_markdown(df: pd.DataFrame, path: Path) -> None:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in cols) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(overall: pd.DataFrame, by_category: pd.DataFrame, output_dir: Path) -> None:
    lines = [
        "# CICIoT2023 Static QRKW Accepted-Side Evaluation",
        "",
        "Scope: category-balanced external network-only stage2 pilot. CICIoT2023 has no explicit timestamp/order column, so this report supports static QRKW external stress-test claims only.",
        "",
        "## Overall",
        "",
        "| Method | Accepted attack before | Attack vetoed | Remaining false trust | Attack veto (%) | Benign cost (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in overall.iterrows():
        attack_veto = "" if pd.isna(row["attack_veto_rate"]) else f"{float(row['attack_veto_rate']) * 100.0:.2f}"
        benign_cost = "" if pd.isna(row["benign_veto_cost"]) else f"{float(row['benign_veto_cost']) * 100.0:.2f}"
        lines.append(
            f"| {row['method']} | {int(row['accepted_attack_before_stage2'])} | {int(row['attack_vetoed_by_stage2'])} | "
            f"{int(row['remaining_false_trust'])} | {attack_veto} | {benign_cost} |"
        )
    lines.extend(
        [
            "",
            "## Category-Wise QRKW",
            "",
            "| Category | Accepted attack before | QRKW vetoed | Remaining false trust | Attack veto (%) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    qrkw = by_category[by_category["pipeline_mode"].eq("s3_qrkw_strongq")].copy()
    for _, row in qrkw.sort_values("attack_veto_rate", ascending=False, na_position="last").iterrows():
        if int(row["source_attack_windows"]) == 0:
            continue
        veto = "" if pd.isna(row["attack_veto_rate"]) else f"{float(row['attack_veto_rate']) * 100.0:.2f}"
        lines.append(
            f"| {row['category']} | {int(row['accepted_attack_before_stage2'])} | {int(row['attack_vetoed_by_stage2'])} | "
            f"{int(row['remaining_false_trust'])} | {veto} |"
        )
    sweep_path = output_dir / "ciciot2023_qrkw_threshold_sweep.csv"
    sweep = pd.read_csv(sweep_path) if sweep_path.exists() else pd.DataFrame()
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Use this as external stress-test evidence only. If QRKW helps, the claim is network-only accepted-side residual compatibility; it is not a temporal QSTW claim.",
            "",
        ]
    )
    if not sweep.empty:
        lines.extend(
            [
                "## QRKW Threshold Sweep",
                "",
                "| q | Attack veto (%) | Benign cost (%) | Attack vetoed | Remaining false trust |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for _, row in sweep.iterrows():
            lines.append(
                f"| {float(row['q']):.2f} | {float(row['attack_veto_rate']) * 100.0:.2f} | "
                f"{float(row['benign_cost']) * 100.0:.2f} | {int(row['attack_veto'])} | {int(row['remaining_false_trust'])} |"
            )
        lines.append("")
    output_dir.joinpath("README.md").write_text("\n".join(lines), encoding="utf-8")


def build_qrkw_threshold_sweep(
    *,
    method_frames: dict[str, pd.DataFrame],
    output_dir: Path,
    q_values: tuple[float, ...] = (0.01, 0.02, 0.03, 0.05, 0.08, 0.10),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = method_frames.get("s3_qrkw_strongq")
    if df is None:
        return pd.DataFrame(), pd.DataFrame()
    source_attack = bool_col(df, "source_label") | (num_col(df, "source_attack_ratio", 0.0).fillna(0.0) > 0.0)
    source_benign = ~source_attack
    base_accept = base_accept_mask("s3_qrkw_strongq", df)
    score = num_col(df, "qrkw_score").combine_first(num_col(df, "q_score"))
    category = df.get("source_category", pd.Series("unknown", index=df.index)).fillna("unknown").astype(str)

    accepted_benign = base_accept & source_benign & score.notna()
    accepted_attack = base_accept & source_attack & score.notna()
    benign_scores = score[accepted_benign].to_numpy(dtype=float)
    rows = []
    cat_rows = []
    for q_value in q_values:
        if benign_scores.size == 0:
            threshold = float("nan")
            veto = pd.Series(False, index=df.index)
        else:
            threshold = float(np.quantile(benign_scores, q_value))
            veto = score < threshold
        attack_veto = int((accepted_attack & veto).sum())
        benign_veto = int((accepted_benign & veto).sum())
        attack_before = int(accepted_attack.sum())
        benign_before = int(accepted_benign.sum())
        rows.append(
            {
                "dataset": "CICIoT2023",
                "q": float(q_value),
                "threshold": threshold,
                "attack_before": attack_before,
                "attack_veto": attack_veto,
                "attack_veto_rate": ratio(attack_veto, attack_before),
                "remaining_false_trust": int(attack_before - attack_veto),
                "benign_before": benign_before,
                "benign_veto": benign_veto,
                "benign_cost": ratio(benign_veto, benign_before),
            }
        )
        for cat in sorted(category.unique()):
            mask = category.eq(cat)
            cat_attack = accepted_attack & mask
            cat_benign = accepted_benign & mask
            cat_attack_before = int(cat_attack.sum())
            cat_benign_before = int(cat_benign.sum())
            cat_attack_veto = int((cat_attack & veto).sum())
            cat_benign_veto = int((cat_benign & veto).sum())
            cat_rows.append(
                {
                    "dataset": "CICIoT2023",
                    "q": float(q_value),
                    "category": cat,
                    "threshold": threshold,
                    "attack_before": cat_attack_before,
                    "attack_veto": cat_attack_veto,
                    "attack_veto_rate": ratio(cat_attack_veto, cat_attack_before),
                    "remaining_false_trust": int(cat_attack_before - cat_attack_veto),
                    "benign_before": cat_benign_before,
                    "benign_veto": cat_benign_veto,
                    "benign_cost": ratio(cat_benign_veto, cat_benign_before),
                }
            )
    sweep = pd.DataFrame(rows)
    cat_sweep = pd.DataFrame(cat_rows)
    sweep.to_csv(output_dir / "ciciot2023_qrkw_threshold_sweep.csv", index=False)
    cat_sweep.to_csv(output_dir / "ciciot2023_qrkw_threshold_sweep_by_category.csv", index=False)
    return sweep, cat_sweep


def evaluate(results_tables_dir: Path, features_csv: Path, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = pd.read_csv(features_csv, low_memory=False)
    paths = sorted(results_tables_dir.glob("sim_S3_A0_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No sim files under {results_tables_dir}")

    overall_rows = []
    category_rows = []
    method_frames: dict[str, pd.DataFrame] = {}
    for path in paths:
        method, df = load_with_metadata(path, features)
        method_frames[method] = df
        overall_rows.append({**summarize(method, df), "sim_csv": str(path)})
        category_rows.extend({**row, "sim_csv": str(path)} for row in summarize_by_category(method, df))

    order = {mode: idx for idx, mode in enumerate(METHOD_LABELS)}
    overall = pd.DataFrame(overall_rows)
    overall["_order"] = overall["pipeline_mode"].map(order).fillna(999).astype(int)
    overall = overall.sort_values(["_order", "pipeline_mode"]).drop(columns=["_order"]).reset_index(drop=True)

    by_category = pd.DataFrame(category_rows)
    by_category["_order"] = by_category["pipeline_mode"].map(order).fillna(999).astype(int)
    by_category = by_category.sort_values(["category", "_order", "pipeline_mode"]).drop(columns=["_order"]).reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    overall.to_csv(output_dir / "ciciot2023_static_qrkw_accepted_side.csv", index=False)
    by_category.to_csv(output_dir / "ciciot2023_static_qrkw_accepted_side_by_category.csv", index=False)
    build_qrkw_threshold_sweep(method_frames=method_frames, output_dir=output_dir)
    write_markdown(overall, output_dir / "ciciot2023_static_qrkw_accepted_side.md")
    write_markdown(by_category, output_dir / "ciciot2023_static_qrkw_accepted_side_by_category.md")
    write_report(overall, by_category, output_dir)
    return overall, by_category


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CICIoT2023 static QRKW accepted-side external stress-test.")
    parser.add_argument("--results-tables-dir", default="results/ciciot2023/stage2_static_qrkw/tables")
    parser.add_argument("--features-csv", default="data/processed/ciciot2023_stage2_pilot/features.csv")
    parser.add_argument("--output-dir", default="results/ciciot2023/stage2_static_qrkw/eval")
    args = parser.parse_args()

    overall, by_category = evaluate(Path(args.results_tables_dir), Path(args.features_csv), Path(args.output_dir))
    print(f"saved: {Path(args.output_dir) / 'ciciot2023_static_qrkw_accepted_side.csv'}")
    print(f"saved: {Path(args.output_dir) / 'ciciot2023_static_qrkw_accepted_side_by_category.csv'}")
    print(
        overall[
            [
                "pipeline_mode",
                "accepted_attack_before_stage2",
                "attack_vetoed_by_stage2",
                "remaining_false_trust",
                "attack_veto_rate",
                "benign_veto_cost",
            ]
        ].to_string(index=False)
    )
    qrkw = by_category[by_category["pipeline_mode"].eq("s3_qrkw_strongq")]
    print(qrkw[["category", "accepted_attack_before_stage2", "attack_vetoed_by_stage2", "attack_veto_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
