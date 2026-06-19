from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from qbm.model import FEATURE_COLUMNS


DEFAULT_RAW_DIR = Path("data/raw/CICIoT2023")
DEFAULT_PROCESSED_DIR = Path("data/processed/ciciot2023_signal_sample")
DEFAULT_RESULTS_DIR = Path("results/ciciot2023/signal_diagnostic")


PROTOCOL_COLS = [
    "Protocol Type",
    "HTTP",
    "HTTPS",
    "DNS",
    "Telnet",
    "SMTP",
    "SSH",
    "IRC",
    "TCP",
    "UDP",
    "DHCP",
    "ARP",
    "ICMP",
    "IPv",
    "LLC",
]
FLAG_COLS = [
    "fin_flag_number",
    "syn_flag_number",
    "rst_flag_number",
    "psh_flag_number",
    "ack_flag_number",
    "ece_flag_number",
    "cwr_flag_number",
    "ack_count",
    "syn_count",
    "fin_count",
    "urg_count",
    "rst_count",
]
RATE_COLS = ["Rate", "Srate", "Drate"]
DURATION_COLS = ["flow_duration", "Duration", "IAT"]
SIZE_COLS = ["Header_Length", "Tot sum", "Min", "Max", "AVG", "Tot size", "Magnitue"]
DISPERSION_COLS = ["Std", "Radius", "Covariance", "Variance", "Weight", "Number"]


def classify_label(label: object) -> tuple[str, str, int]:
    text = str(label)
    if text.lower() == "benigntraffic" or "benign" in text.lower():
        return "Benign", "BenignTraffic", 0
    if "-" in text:
        category, subcategory = text.split("-", 1)
        return category, subcategory, 1
    return text, text, 1


def csv_paths(raw_dir: Path) -> list[Path]:
    return sorted(raw_dir.glob("*/*.csv"))


def read_chunks(path: Path, chunksize: int) -> Iterable[pd.DataFrame]:
    yield from pd.read_csv(path, chunksize=chunksize, low_memory=False)


def add_label_columns(df: pd.DataFrame) -> pd.DataFrame:
    labels = df["label"].fillna("__MISSING__").astype(str)
    classified = labels.map(classify_label)
    out = df.copy()
    out["source_label_text"] = labels
    out["source_category"] = classified.map(lambda x: x[0])
    out["source_subcategory"] = classified.map(lambda x: x[1])
    out["is_attack"] = classified.map(lambda x: x[2]).astype(int)
    return out


def category_counts(raw_dir: Path, chunksize: int) -> Counter[str]:
    counts: Counter[str] = Counter()
    for path in csv_paths(raw_dir):
        for chunk in pd.read_csv(path, usecols=["label"], chunksize=chunksize, low_memory=False):
            labels = chunk["label"].fillna("__MISSING__").astype(str)
            counts.update(labels.map(lambda value: classify_label(value)[0]).tolist())
    return counts


def balanced_reservoir_sample(
    raw_dir: Path,
    *,
    per_category: int,
    chunksize: int,
    seed: int,
) -> tuple[pd.DataFrame, Counter[str]]:
    rng = np.random.default_rng(seed)
    counts = category_counts(raw_dir, chunksize)
    targets = {category: min(int(per_category), int(count)) for category, count in counts.items()}
    reservoirs: dict[str, pd.DataFrame] = {}
    row_offsets: dict[Path, int] = {}

    for path in csv_paths(raw_dir):
        split = path.parent.name
        row_offsets[path] = 0
        for chunk in read_chunks(path, chunksize):
            n = len(chunk)
            chunk = add_label_columns(chunk)
            chunk["source_split"] = split
            chunk["source_row_number"] = np.arange(row_offsets[path], row_offsets[path] + n, dtype=np.int64)
            row_offsets[path] += n
            chunk["__priority"] = rng.random(n)
            for category, group in chunk.groupby("source_category", sort=False):
                target = targets.get(str(category), 0)
                if target <= 0:
                    continue
                existing = reservoirs.get(str(category))
                combined = group if existing is None else pd.concat([existing, group], ignore_index=True)
                if len(combined) > target:
                    combined = combined.nsmallest(target, "__priority")
                reservoirs[str(category)] = combined.reset_index(drop=True)

    if not reservoirs:
        raise RuntimeError("No rows sampled from CICIoT2023")
    sample = pd.concat([reservoirs[key] for key in sorted(reservoirs)], ignore_index=True)
    sample = sample.drop(columns=["__priority"]).reset_index(drop=True)
    return sample, counts


def numeric_columns(df: pd.DataFrame) -> list[str]:
    ignore = {
        "label",
        "source_label_text",
        "source_category",
        "source_subcategory",
        "source_split",
    }
    cols = []
    for col in df.columns:
        if col in ignore:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        if values.notna().any():
            cols.append(col)
    return cols


def robust_scaled(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in columns:
        values = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if values.notna().sum() == 0:
            out[col] = 0.0
            continue
        lo = float(values.quantile(0.01))
        hi = float(values.quantile(0.99))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo = float(values.min())
            hi = float(values.max())
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            out[col] = 0.0
        else:
            out[col] = ((values.fillna(lo) - lo) / (hi - lo)).clip(0.0, 1.0)
    return out


def group_mean(scaled: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    available = [col for col in columns if col in scaled.columns]
    if not available:
        return pd.Series(0.0, index=scaled.index)
    return scaled[available].mean(axis=1).fillna(0.0)


def build_processed_features(sample: pd.DataFrame, processed_dir: Path) -> pd.DataFrame:
    raw_numeric = numeric_columns(sample)
    scaled = robust_scaled(sample, raw_numeric)
    processed = pd.DataFrame(
        {
            FEATURE_COLUMNS[0]: group_mean(scaled, PROTOCOL_COLS),
            FEATURE_COLUMNS[1]: group_mean(scaled, FLAG_COLS),
            FEATURE_COLUMNS[2]: group_mean(scaled, RATE_COLS),
            FEATURE_COLUMNS[3]: group_mean(scaled, DURATION_COLS),
            FEATURE_COLUMNS[4]: group_mean(scaled, SIZE_COLS),
            FEATURE_COLUMNS[5]: group_mean(scaled, DISPERSION_COLS),
        }
    )
    # Benign first gives S3/QBM/QRKW calibration a clean external benign prefix.
    out = pd.concat(
        [
            sample[
                [
                    "source_split",
                    "source_row_number",
                    "source_label_text",
                    "source_category",
                    "source_subcategory",
                    "is_attack",
                ]
            ].reset_index(drop=True),
            processed.reset_index(drop=True),
        ],
        axis=1,
    )
    out = out.sort_values(["is_attack", "source_category", "source_split", "source_row_number"]).reset_index(drop=True)
    out.insert(0, "window_id", np.arange(len(out), dtype=np.int64))
    out["phase"] = out["source_split"].astype(str)
    out["row_count"] = 1
    out["label"] = out["is_attack"].astype(float)
    out["attack_ratio"] = out["is_attack"].astype(float)
    out["malicious_row_count"] = out["is_attack"].astype(float)
    out["subLabel_mode"] = out["source_label_text"].astype(str)
    out["subLabelCat_mode"] = out["source_category"].astype(str)
    keep = [
        "window_id",
        *FEATURE_COLUMNS,
        "phase",
        "row_count",
        "label",
        "attack_ratio",
        "malicious_row_count",
        "subLabel_mode",
        "subLabelCat_mode",
        "source_split",
        "source_row_number",
        "source_label_text",
        "source_category",
        "source_subcategory",
    ]
    processed_dir.mkdir(parents=True, exist_ok=True)
    out[keep].to_csv(processed_dir / "features.csv", index=False)
    return out[keep]


def smd_rows(
    df: pd.DataFrame,
    *,
    columns: Sequence[str],
    category_col: str = "source_category",
    benign_name: str = "Benign",
) -> pd.DataFrame:
    numeric = pd.DataFrame({col: pd.to_numeric(df[col], errors="coerce") for col in columns})
    benign_mask = df[category_col].astype(str).eq(benign_name)
    benign = numeric.loc[benign_mask]
    rows = []
    for category in sorted(df[category_col].astype(str).unique()):
        if category == benign_name:
            continue
        cat = numeric.loc[df[category_col].astype(str).eq(category)]
        for col in columns:
            a = cat[col].dropna()
            b = benign[col].dropna()
            if len(a) < 2 or len(b) < 2:
                smd = float("nan")
            else:
                pooled = np.sqrt((float(a.var(ddof=1)) + float(b.var(ddof=1))) / 2.0)
                smd = (float(a.mean()) - float(b.mean())) / pooled if pooled > 1.0e-12 else 0.0
            rows.append(
                {
                    "category": category,
                    "feature": col,
                    "category_mean": float(a.mean()) if len(a) else float("nan"),
                    "benign_mean": float(b.mean()) if len(b) else float("nan"),
                    "smd": float(smd),
                    "abs_smd": abs(float(smd)) if np.isfinite(smd) else float("nan"),
                    "category_rows": int(len(a)),
                    "benign_rows": int(len(b)),
                }
            )
    return pd.DataFrame(rows)


def build_diagnostics(
    sample: pd.DataFrame,
    processed: pd.DataFrame,
    counts: Counter[str],
    results_dir: Path,
    per_category: int,
    seed: int,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    sample.to_csv(results_dir / "category_balanced_sample.csv", index=False)

    sample_counts = (
        sample.groupby(["source_category", "source_label_text"], as_index=False)
        .size()
        .rename(columns={"size": "sample_rows"})
        .sort_values(["source_category", "sample_rows"], ascending=[True, False])
    )
    sample_counts.to_csv(results_dir / "sample_label_counts.csv", index=False)

    raw_cols = numeric_columns(sample)
    raw_smd = smd_rows(sample, columns=raw_cols)
    raw_smd.to_csv(results_dir / "raw_feature_smd_by_category.csv", index=False)

    processed_for_smd = processed.copy()
    processed_for_smd["source_category"] = processed_for_smd["subLabelCat_mode"].astype(str)
    processed_smd = smd_rows(processed_for_smd, columns=list(FEATURE_COLUMNS))
    processed_smd.to_csv(results_dir / "processed_feature_smd_by_category.csv", index=False)

    summary_rows = []
    for category in sorted(sample["source_category"].astype(str).unique()):
        subset_raw = raw_smd[raw_smd["category"].eq(category)]
        subset_processed = processed_smd[processed_smd["category"].eq(category)]
        if category == "Benign":
            continue
        raw_top = subset_raw.sort_values("abs_smd", ascending=False).head(1)
        proc_top = subset_processed.sort_values("abs_smd", ascending=False).head(1)
        summary_rows.append(
            {
                "category": category,
                "total_dataset_rows": int(counts.get(category, 0)),
                "sample_rows": int((sample["source_category"].astype(str) == category).sum()),
                "raw_mean_abs_smd": float(subset_raw["abs_smd"].mean()) if not subset_raw.empty else float("nan"),
                "raw_max_abs_smd": float(subset_raw["abs_smd"].max()) if not subset_raw.empty else float("nan"),
                "raw_top_feature": str(raw_top["feature"].iloc[0]) if not raw_top.empty else "",
                "raw_top_abs_smd": float(raw_top["abs_smd"].iloc[0]) if not raw_top.empty else float("nan"),
                "processed_mean_abs_smd": float(subset_processed["abs_smd"].mean()) if not subset_processed.empty else float("nan"),
                "processed_max_abs_smd": float(subset_processed["abs_smd"].max()) if not subset_processed.empty else float("nan"),
                "processed_top_feature": str(proc_top["feature"].iloc[0]) if not proc_top.empty else "",
                "processed_top_abs_smd": float(proc_top["abs_smd"].iloc[0]) if not proc_top.empty else float("nan"),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("processed_mean_abs_smd", ascending=False)
    summary.to_csv(results_dir / "ciciot2023_signal_diagnostic_summary.csv", index=False)

    meta = {
        "raw_dir": str(DEFAULT_RAW_DIR),
        "per_category": int(per_category),
        "seed": int(seed),
        "sample_rows": int(len(sample)),
        "processed_rows": int(len(processed)),
        "feature_columns": list(FEATURE_COLUMNS),
        "feature_mapping": {
            FEATURE_COLUMNS[0]: PROTOCOL_COLS,
            FEATURE_COLUMNS[1]: FLAG_COLS,
            FEATURE_COLUMNS[2]: RATE_COLS,
            FEATURE_COLUMNS[3]: DURATION_COLS,
            FEATURE_COLUMNS[4]: SIZE_COLS,
            FEATURE_COLUMNS[5]: DISPERSION_COLS,
        },
        "note": (
            "CICIoT2023 has no timestamp/order columns in this Kaggle copy. "
            "Processed windows are category-balanced row-level diagnostic windows, not temporal windows."
        ),
    }
    (results_dir / "signal_diagnostic_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CICIoT2023 category-balanced signal diagnostic sample.")
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    parser.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_DIR))
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--per-category", type=int, default=3000)
    parser.add_argument("--chunksize", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    sample, counts = balanced_reservoir_sample(
        Path(args.raw_dir),
        per_category=args.per_category,
        chunksize=args.chunksize,
        seed=args.seed,
    )
    processed = build_processed_features(sample, Path(args.processed_dir))
    build_diagnostics(sample, processed, counts, Path(args.results_dir), args.per_category, args.seed)

    print(f"saved sample diagnostics: {Path(args.results_dir)}")
    print(f"saved processed features: {Path(args.processed_dir) / 'features.csv'}")
    print(f"sample rows: {len(sample)}")


if __name__ == "__main__":
    main()
