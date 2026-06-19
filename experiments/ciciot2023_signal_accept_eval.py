from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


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


def evaluate(sim_path: Path, output_dir: Path, features_path: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(sim_path, low_memory=False)
    if features_path is not None and features_path.exists():
        features = pd.read_csv(
            features_path,
            usecols=[
                "window_id",
                "source_category",
                "source_label_text",
                "source_subcategory",
            ],
            low_memory=False,
        )
        df = df.merge(features, on="window_id", how="left")
    category = (
        df.get("source_category", df.get("source_subLabelCat_mode", pd.Series("unknown", index=df.index)))
        .fillna("unknown")
        .astype(str)
    )
    label = (
        df.get("source_label_text", df.get("source_subLabel_mode", pd.Series("unknown", index=df.index)))
        .fillna("unknown")
        .astype(str)
    )
    source_attack = bool_col(df, "source_label") | (num_col(df, "source_attack_ratio", 0.0).fillna(0.0) > 0.0)
    source_benign = ~source_attack
    base_accept_numeric = pd.to_numeric(df.get("base_accept", pd.Series(np.nan, index=df.index)), errors="coerce")
    base_accept = bool_col(df, "base_accept", default=False)
    if "base_accept" not in df.columns or base_accept_numeric.notna().sum() == 0:
        base_accept = bool_col(df, "commit", default=False)
    commit = bool_col(df, "commit", default=False)

    accepted_total = int(base_accept.sum())
    accepted_attack = int((base_accept & source_attack).sum())
    accepted_benign = int((base_accept & source_benign).sum())
    overall = pd.DataFrame(
        [
            {
                "sim_csv": str(sim_path),
                "windows": int(len(df)),
                "source_attack_windows": int(source_attack.sum()),
                "source_benign_windows": int(source_benign.sum()),
                "base_accept_windows": accepted_total,
                "base_accept_rate": ratio(accepted_total, len(df)),
                "accepted_attack_before_stage2": accepted_attack,
                "accepted_benign_before_stage2": accepted_benign,
                "accepted_side_attack_contamination": ratio(accepted_attack, accepted_total),
                "attack_base_accept_rate": ratio(accepted_attack, int(source_attack.sum())),
                "benign_base_accept_rate": ratio(accepted_benign, int(source_benign.sum())),
                "final_commit_rate": ratio(int(commit.sum()), len(df)),
                "soft_score_mean": float(num_col(df, "soft_score").mean()),
                "gray_rate": float(num_col(df, "gray_zone_flag", 0.0).fillna(0.0).mean()),
            }
        ]
    )

    rows = []
    for cat in sorted(category.unique()):
        mask = category.eq(cat)
        cat_accept = base_accept & mask
        cat_attack = source_attack & mask
        rows.append(
            {
                "category": cat,
                "windows": int(mask.sum()),
                "source_attack_windows": int(cat_attack.sum()),
                "source_benign_windows": int((source_benign & mask).sum()),
                "base_accept_windows": int(cat_accept.sum()),
                "base_accept_rate": ratio(int(cat_accept.sum()), int(mask.sum())),
                "accepted_side_share": ratio(int(cat_accept.sum()), accepted_total),
                "accepted_attack_before_stage2": int((cat_accept & source_attack).sum()),
                "accepted_side_attack_contamination": ratio(int((cat_accept & source_attack).sum()), int(cat_accept.sum())),
                "soft_score_mean": float(num_col(df.loc[mask], "soft_score").mean()),
                "soft_score_base_accept_mean": float(num_col(df.loc[cat_accept], "soft_score").mean()) if int(cat_accept.sum()) else float("nan"),
                "gray_rate": float(num_col(df.loc[mask], "gray_zone_flag", 0.0).fillna(0.0).mean()),
                "top_label": label.loc[mask].value_counts().idxmax() if int(mask.sum()) else "",
            }
        )
    by_category = pd.DataFrame(rows).sort_values(["category"]).reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    overall.to_csv(output_dir / "ciciot2023_signal_s3_base_accept_overall.csv", index=False)
    by_category.to_csv(output_dir / "ciciot2023_signal_s3_base_accept_by_category.csv", index=False)
    write_report(output_dir, overall, by_category)
    return overall, by_category


def write_report(output_dir: Path, overall: pd.DataFrame, by_category: pd.DataFrame) -> None:
    signal_path = output_dir / "ciciot2023_signal_diagnostic_summary.csv"
    signal = pd.read_csv(signal_path) if signal_path.exists() else pd.DataFrame()
    row = overall.iloc[0]
    lines = [
        "# CICIoT2023 Signal Diagnostic",
        "",
        "This is a category-balanced external network-only diagnostic sample, not a full CICIoT2023 run.",
        "The Kaggle copy has no explicit timestamp or flow-order column, so temporal/accumulation QSTW claims should not be made from this dataset.",
        "",
        "## Sample",
        "",
        f"- Windows/rows: `{int(row['windows'])}`",
        f"- Source attack rows: `{int(row['source_attack_windows'])}`",
        f"- Source benign rows: `{int(row['source_benign_windows'])}`",
        f"- S3-only base accept rate: `{float(row['base_accept_rate']) * 100.0:.2f}%`",
        f"- Benign base accept rate: `{float(row['benign_base_accept_rate']) * 100.0:.2f}%`",
        f"- Attack base accept rate: `{float(row['attack_base_accept_rate']) * 100.0:.2f}%`",
        f"- Accepted-side attack contamination: `{float(row['accepted_side_attack_contamination']) * 100.0:.2f}%`",
        "",
        "The accepted-side contamination is high because this sample is category-balanced and intentionally attack-heavy.",
        "",
    ]
    if not signal.empty:
        top = signal.sort_values("processed_mean_abs_smd", ascending=False).head(8)
        lines.extend(["## Strongest Processed-Feature Separation", "", "| Category | Sample rows | Mean abs SMD | Top processed feature | Top abs SMD |", "| --- | ---: | ---: | --- | ---: |"])
        for _, item in top.iterrows():
            lines.append(
                f"| {item['category']} | {int(item['sample_rows'])} | {float(item['processed_mean_abs_smd']):.3f} | "
                f"{item['processed_top_feature']} | {float(item['processed_top_abs_smd']):.3f} |"
            )
        lines.append("")
    weak = by_category.sort_values("base_accept_rate", ascending=False).head(6)
    strong_reject = by_category.sort_values("base_accept_rate", ascending=True).head(6)
    lines.extend(["## S3 Base Accept By Category", "", "| Category | Windows | Base accept (%) | Soft score mean |", "| --- | ---: | ---: | ---: |"])
    for _, item in by_category.sort_values("category").iterrows():
        lines.append(
            f"| {item['category']} | {int(item['windows'])} | {float(item['base_accept_rate']) * 100.0:.2f} | {float(item['soft_score_mean']):.4f} |"
        )
    lines.extend(["", "## Interpretation", ""])
    lines.append(
        "DDoS, DoS, and Mirai show strong feature-level separation, so they are good candidates for the first static QRKW external stress-test."
    )
    lines.append(
        "MITM, DNS spoofing, and web/application-style families are weaker or more heterogeneous; category-wise reporting is necessary."
    )
    lines.append(
        "Because timestamp/order is unavailable, the next main experiment should be static QRKW accepted-side evaluation, with QSTW only as a supplementary row-order stress-test."
    )
    lines.append("")
    lines.append("Highest base-accept categories:")
    for _, item in weak.iterrows():
        lines.append(f"- {item['category']}: {float(item['base_accept_rate']) * 100.0:.2f}%")
    lines.append("")
    lines.append("Lowest base-accept categories:")
    for _, item in strong_reject.iterrows():
        lines.append(f"- {item['category']}: {float(item['base_accept_rate']) * 100.0:.2f}%")
    lines.append("")
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CICIoT2023 signal sample S3-only base accept diagnostics.")
    parser.add_argument("--sim-csv", default="results/ciciot2023/signal_s3/tables/sim_S3_A0_s3_only.csv")
    parser.add_argument("--features-csv", default="data/processed/ciciot2023_signal_sample/features.csv")
    parser.add_argument("--output-dir", default="results/ciciot2023/signal_diagnostic")
    args = parser.parse_args()
    overall, by_category = evaluate(Path(args.sim_csv), Path(args.output_dir), Path(args.features_csv))
    print(f"saved: {Path(args.output_dir) / 'ciciot2023_signal_s3_base_accept_overall.csv'}")
    print(f"saved: {Path(args.output_dir) / 'ciciot2023_signal_s3_base_accept_by_category.csv'}")
    print(overall.to_string(index=False))
    print(by_category[["category", "windows", "base_accept_rate", "accepted_side_share", "soft_score_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
