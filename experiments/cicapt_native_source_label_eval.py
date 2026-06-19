from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd


METHOD_LABELS = {
    "s3_only": "S3/MEV only",
    "s3_strongq": "S3 + StrongQ",
    "s3_qbm_strongq": "S3 + StrongQ + old QBM-style gate",
    "s3_qrkw_strongq": "S3 + StrongQ + QRKW",
}


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().any():
        return numeric.fillna(0.0) > 0.0
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def _bool_col(df: pd.DataFrame, column: str, default: bool = False) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=bool)
    return _as_bool(df[column])


def _num_col(df: pd.DataFrame, column: str, default: float = np.nan) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce")


def _mean(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return float("nan")
    return float(values.mean())


def _ratio(num: int, den: int) -> float:
    if den <= 0:
        return float("nan")
    return float(num) / float(den)


def _method_from_path(path: Path) -> str:
    stem = path.stem
    prefix = "sim_S3_A0_"
    if not stem.startswith(prefix):
        raise ValueError(f"Unexpected simulation file name: {path.name}")
    return stem[len(prefix) :]


def evaluate_file(path: Path) -> Dict[str, Any]:
    df = pd.read_csv(path)
    method = _method_from_path(path)
    is_stage2_method = "qbm" in method or "qrkw" in method
    source_attack = _bool_col(df, "source_label") | (_num_col(df, "source_attack_ratio", 0.0).fillna(0.0) > 0.0)
    source_benign = ~source_attack
    commit = _bool_col(df, "commit")
    base_accept = _bool_col(df, "base_accept", default=False)
    if not is_stage2_method:
        base_accept = commit.copy()

    if "qrkw" in method:
        stage2_veto = _bool_col(df, "qrkw_stage2_veto") | _bool_col(df, "qbm_stage2_veto")
        stage2_score = _num_col(df, "qrkw_score").combine_first(_num_col(df, "q_score"))
        stage2_threshold = _num_col(df, "qrkw_threshold").combine_first(_num_col(df, "qbm_threshold"))
    elif "qbm" in method:
        stage2_veto = _bool_col(df, "qbm_stage2_veto")
        stage2_score = _num_col(df, "q_score")
        stage2_threshold = _num_col(df, "qbm_threshold")
    else:
        stage2_veto = pd.Series(False, index=df.index, dtype=bool)
        stage2_score = pd.Series(np.nan, index=df.index, dtype=float)
        stage2_threshold = pd.Series(np.nan, index=df.index, dtype=float)

    accepted_attack_before = int((base_accept & source_attack).sum())
    vetoed_attack = int((stage2_veto & source_attack).sum())
    remaining_false_trust = int((commit & source_attack).sum())
    accepted_benign_before = int((base_accept & source_benign).sum())
    vetoed_benign = int((stage2_veto & source_benign).sum())
    remaining_benign_accept = int((commit & source_benign).sum())

    accepted_source_attack = df.loc[source_attack & base_accept, stage2_score.name] if stage2_score.name else stage2_score[source_attack & base_accept]
    accepted_source_benign = df.loc[source_benign & base_accept, stage2_score.name] if stage2_score.name else stage2_score[source_benign & base_accept]
    # Rebuild these explicitly because combine_first can drop the name used above.
    accepted_source_attack = stage2_score[source_attack & base_accept]
    accepted_source_benign = stage2_score[source_benign & base_accept]

    return {
        "dataset": "CICAPT-IIOT",
        "native_label": "source_label_or_attack_ratio",
        "scenario": "S3",
        "attack_id": "A0_native_source",
        "pipeline_mode": method,
        "method": METHOD_LABELS.get(method, method),
        "windows": int(len(df)),
        "source_attack_windows": int(source_attack.sum()),
        "source_benign_windows": int(source_benign.sum()),
        "source_attack_accept_before_stage2": accepted_attack_before,
        "source_attack_vetoed_by_stage2": vetoed_attack,
        "source_attack_remaining_false_trust": remaining_false_trust,
        "source_attack_veto_rate": _ratio(vetoed_attack, accepted_attack_before),
        "source_attack_remaining_rate": _ratio(remaining_false_trust, accepted_attack_before),
        "source_benign_accept_before_stage2": accepted_benign_before,
        "source_benign_vetoed_by_stage2": vetoed_benign,
        "source_benign_acceptance_cost": _ratio(vetoed_benign, accepted_benign_before),
        "source_benign_remaining_accept": remaining_benign_accept,
        "source_benign_remaining_accept_rate": _ratio(remaining_benign_accept, int(source_benign.sum())),
        "source_attack_stage2_score_mean": _mean(accepted_source_attack),
        "source_benign_stage2_score_mean": _mean(accepted_source_benign),
        "stage2_threshold_final": float(stage2_threshold.dropna().iloc[-1]) if stage2_threshold.dropna().size else float("nan"),
        "soft_score_attack_mean": _mean(_num_col(df.loc[source_attack], "soft_score")),
        "soft_score_benign_mean": _mean(_num_col(df.loc[source_benign], "soft_score")),
        "strongq_called_rate": _mean(_num_col(df, "strongq_called", 0.0)),
        "gray_rate": _mean(_num_col(df, "gray_zone_flag", 0.0)),
        "sim_csv": str(path),
    }


def evaluate_bins(path: Path) -> List[Dict[str, Any]]:
    df = pd.read_csv(path)
    method = _method_from_path(path)
    is_stage2_method = "qbm" in method or "qrkw" in method
    source_ratio = _num_col(df, "source_attack_ratio", 0.0).fillna(0.0)
    source_attack = _bool_col(df, "source_label") | (source_ratio > 0.0)
    commit = _bool_col(df, "commit")
    base_accept = _bool_col(df, "base_accept", default=False)
    if not is_stage2_method:
        base_accept = commit.copy()
    if "qrkw" in method:
        stage2_veto = _bool_col(df, "qrkw_stage2_veto") | _bool_col(df, "qbm_stage2_veto")
        stage2_score = _num_col(df, "qrkw_score").combine_first(_num_col(df, "q_score"))
    elif "qbm" in method:
        stage2_veto = _bool_col(df, "qbm_stage2_veto")
        stage2_score = _num_col(df, "q_score")
    else:
        stage2_veto = pd.Series(False, index=df.index, dtype=bool)
        stage2_score = pd.Series(np.nan, index=df.index, dtype=float)

    bins = [
        ("low", 0.0, 0.001),
        ("mid", 0.001, 0.005),
        ("high", 0.005, float("inf")),
    ]
    rows: List[Dict[str, Any]] = []
    for bin_name, lower, upper in bins:
        if np.isinf(upper):
            mask = source_attack & (source_ratio >= lower)
        else:
            mask = source_attack & (source_ratio >= lower) & (source_ratio < upper)
        accepted_before = int((mask & base_accept).sum())
        vetoed = int((mask & stage2_veto).sum())
        remaining = int((mask & commit).sum())
        rows.append(
            {
                "dataset": "CICAPT-IIOT",
                "scenario": "S3",
                "attack_id": "A0_native_source",
                "pipeline_mode": method,
                "method": METHOD_LABELS.get(method, method),
                "contamination_bin": bin_name,
                "ratio_lower_inclusive": float(lower),
                "ratio_upper_exclusive": float(upper),
                "source_attack_windows": int(mask.sum()),
                "source_attack_accept_before_stage2": accepted_before,
                "source_attack_vetoed_by_stage2": vetoed,
                "source_attack_remaining_false_trust": remaining,
                "source_attack_veto_rate": _ratio(vetoed, accepted_before),
                "source_attack_remaining_rate": _ratio(remaining, accepted_before),
                "stage2_score_mean": _mean(stage2_score[mask & base_accept]),
                "attack_ratio_mean": _mean(source_ratio[mask]),
            }
        )
    return rows


def evaluate(results_dir: Path, output_dir: Path) -> pd.DataFrame:
    paths = sorted(results_dir.glob("sim_S3_A0_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No native A0 simulation files found under {results_dir}")
    rows: List[Dict[str, Any]] = [evaluate_file(path) for path in paths]
    order = {name: idx for idx, name in enumerate(METHOD_LABELS)}
    out = pd.DataFrame(rows)
    out["_order"] = out["pipeline_mode"].map(order).fillna(999).astype(int)
    out = out.sort_values(["_order", "pipeline_mode"]).drop(columns=["_order"]).reset_index(drop=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "cicapt_native_source_label_accepted_side.csv"
    md_path = output_dir / "cicapt_native_source_label_accepted_side.md"
    bin_csv_path = output_dir / "cicapt_native_source_label_bins.csv"
    bin_md_path = output_dir / "cicapt_native_source_label_bins.md"
    out.to_csv(csv_path, index=False)
    _write_markdown_table(out, md_path)
    bin_rows: List[Dict[str, Any]] = []
    for path in paths:
        bin_rows.extend(evaluate_bins(path))
    bin_out = pd.DataFrame(bin_rows)
    bin_out["_order"] = bin_out["pipeline_mode"].map(order).fillna(999).astype(int)
    bin_order = {"low": 0, "mid": 1, "high": 2}
    bin_out["_bin_order"] = bin_out["contamination_bin"].map(bin_order).fillna(999).astype(int)
    bin_out = (
        bin_out.sort_values(["_order", "pipeline_mode", "_bin_order"])
        .drop(columns=["_order", "_bin_order"])
        .reset_index(drop=True)
    )
    bin_out.to_csv(bin_csv_path, index=False)
    _write_markdown_table(bin_out, bin_md_path)
    print(f"saved: {csv_path}")
    print(f"saved: {md_path}")
    print(f"saved: {bin_csv_path}")
    print(f"saved: {bin_md_path}")
    return out


def _write_markdown_table(df: pd.DataFrame, path: Path) -> None:
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in df.iterrows():
        values = [str(row[col]) for col in columns]
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CICAPT-IIOT native source-label accepted-side accounting.")
    parser.add_argument("--results-dir", default="results/cicapt_iiot/tables", help="Directory containing sim_S3_A0_*.csv files.")
    parser.add_argument("--output-dir", default="results/cicapt_iiot/tables", help="Directory for native evaluation tables.")
    args = parser.parse_args()
    out = evaluate(Path(args.results_dir), Path(args.output_dir))
    cols = [
        "pipeline_mode",
        "source_attack_accept_before_stage2",
        "source_attack_vetoed_by_stage2",
        "source_attack_remaining_false_trust",
        "source_benign_acceptance_cost",
        "source_attack_stage2_score_mean",
        "source_benign_stage2_score_mean",
    ]
    print(out[cols].to_string(index=False))


if __name__ == "__main__":
    main()
