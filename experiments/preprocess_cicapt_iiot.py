from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List
import math

import numpy as np
import pandas as pd

from qbm.model import FEATURE_COLUMNS


DEFAULT_RAW_ROOT = Path("data/raw/CICAPT-IIOT")
DEFAULT_OUTPUT_DIR = Path("data/processed/cicapt_iiot")

USECOLS = [
    "ts",
    "Source IP",
    "Destination IP",
    "Source Port",
    "Destination Port",
    "Protocol Type",
    "Protocol_name",
    "Rate",
    "Srate",
    "Drate",
    "Duration",
    "flow_duration",
    "Tot size",
    "IAT",
    "fin_flag_number",
    "syn_flag_number",
    "rst_flag_number",
    "psh_flag_number",
    "ack_flag_number",
    "urg_flag_number",
    "label",
    "subLabel",
    "subLabelCat",
]


@dataclass
class WindowAgg:
    row_count: int = 0
    byte_sum: float = 0.0
    rate_sum: float = 0.0
    rate_sq_sum: float = 0.0
    iat_sum: float = 0.0
    iat_sq_sum: float = 0.0
    duration_sum: float = 0.0
    duration_sq_sum: float = 0.0
    flag_sum: float = 0.0
    syn_sum: float = 0.0
    rst_sum: float = 0.0
    fin_sum: float = 0.0
    ack_sum: float = 0.0
    malicious_count: int = 0
    endpoints: set[str] = field(default_factory=set)
    src_ips: set[str] = field(default_factory=set)
    dst_ips: set[str] = field(default_factory=set)
    src_ports: set[str] = field(default_factory=set)
    dst_ports: set[str] = field(default_factory=set)
    protocol_counts: Counter[str] = field(default_factory=Counter)
    dst_counts: Counter[str] = field(default_factory=Counter)
    label_counts: Counter[str] = field(default_factory=Counter)
    sublabel_counts: Counter[str] = field(default_factory=Counter)
    subcat_counts: Counter[str] = field(default_factory=Counter)
    phase_counts: Counter[str] = field(default_factory=Counter)


def _csv_paths(raw_root: Path, phase: str) -> list[tuple[str, Path]]:
    phase = phase.strip().lower()
    paths = {
        "phase1": raw_root / "Network_Traffic" / "Phase1" / "phase1_NetworkData.csv",
        "phase2": raw_root / "Network_Traffic" / "Phase2" / "phase2_NetworkData.csv",
    }
    if phase == "combined":
        return [("phase1", paths["phase1"]), ("phase2", paths["phase2"])]
    if phase not in paths:
        raise ValueError("phase must be one of: phase1, phase2, combined")
    return [(phase, paths[phase])]


def _read_chunks(path: Path, *, chunksize: int) -> Iterable[pd.DataFrame]:
    try:
        yield from pd.read_csv(
            path,
            usecols=USECOLS,
            chunksize=chunksize,
            dtype=str,
            on_bad_lines="skip",
        )
    except Exception:
        yield from pd.read_csv(
            path,
            usecols=USECOLS,
            chunksize=max(50_000, chunksize // 4),
            dtype=str,
            engine="python",
            on_bad_lines="skip",
        )


def _to_numeric(df: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce").fillna(default)


def _clean_str_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series("", index=df.index, dtype=str)
    return df[column].fillna("").astype(str)


def _entropy(counter: Counter[str]) -> float:
    total = float(sum(counter.values()))
    if total <= 0.0 or len(counter) <= 1:
        return 0.0
    probs = np.asarray([value / total for value in counter.values() if value > 0], dtype=float)
    entropy = float(-(probs * np.log(probs)).sum())
    return float(entropy / max(math.log(len(probs)), 1.0e-12))


def _std_from_sums(total: float, sq_total: float, n: int) -> float:
    if n <= 1:
        return 0.0
    mean = total / n
    var = max((sq_total / n) - (mean * mean), 0.0)
    return math.sqrt(var)


def _mode(counter: Counter[str], default: str = "0") -> str:
    if not counter:
        return default
    return str(counter.most_common(1)[0][0])


def _update_aggregates(
    aggregates: Dict[int, WindowAgg],
    chunk: pd.DataFrame,
    *,
    phase_name: str,
    t0: float,
    window_seconds: float,
) -> None:
    ts = _to_numeric(chunk, "ts", np.nan)
    valid = ts.notna()
    if not valid.any():
        return
    chunk = chunk.loc[valid].copy()
    ts = ts.loc[valid]
    window_ids = np.floor((ts.to_numpy(dtype=float) - float(t0)) / float(window_seconds)).astype(int)
    chunk["_window_id"] = window_ids

    for col in (
        "Rate",
        "Srate",
        "Drate",
        "Duration",
        "flow_duration",
        "Tot size",
        "IAT",
        "fin_flag_number",
        "syn_flag_number",
        "rst_flag_number",
        "psh_flag_number",
        "ack_flag_number",
        "urg_flag_number",
        "label",
    ):
        chunk[f"__num_{col}"] = _to_numeric(chunk, col, 0.0)

    for window_id, group in chunk.groupby("_window_id", sort=False):
        if int(window_id) < 0:
            continue
        agg = aggregates[int(window_id)]
        n = int(len(group))
        agg.row_count += n

        rate = group["__num_Rate"].to_numpy(dtype=float)
        iat = group["__num_IAT"].to_numpy(dtype=float)
        duration = group["__num_flow_duration"].to_numpy(dtype=float)
        if not np.isfinite(duration).any() or float(np.nanmax(duration)) <= 0.0:
            duration = group["__num_Duration"].to_numpy(dtype=float)

        agg.byte_sum += float(group["__num_Tot size"].sum())
        agg.rate_sum += float(np.nansum(rate))
        agg.rate_sq_sum += float(np.nansum(rate * rate))
        agg.iat_sum += float(np.nansum(iat))
        agg.iat_sq_sum += float(np.nansum(iat * iat))
        agg.duration_sum += float(np.nansum(duration))
        agg.duration_sq_sum += float(np.nansum(duration * duration))

        syn = group["__num_syn_flag_number"]
        rst = group["__num_rst_flag_number"]
        fin = group["__num_fin_flag_number"]
        ack = group["__num_ack_flag_number"]
        agg.syn_sum += float(syn.sum())
        agg.rst_sum += float(rst.sum())
        agg.fin_sum += float(fin.sum())
        agg.ack_sum += float(ack.sum())
        agg.flag_sum += float(syn.sum() + rst.sum() + fin.sum() + group["__num_urg_flag_number"].sum())

        labels = group["__num_label"]
        agg.malicious_count += int((labels > 0.0).sum())

        src_ips = [value for value in _clean_str_series(group, "Source IP").tolist() if value and value != "0"]
        dst_ips = [value for value in _clean_str_series(group, "Destination IP").tolist() if value and value != "0"]
        agg.src_ips.update(src_ips)
        agg.dst_ips.update(dst_ips)
        agg.endpoints.update(src_ips)
        agg.endpoints.update(dst_ips)
        agg.dst_counts.update(dst_ips)

        src_ports = [value for value in _clean_str_series(group, "Source Port").tolist() if value]
        dst_ports = [value for value in _clean_str_series(group, "Destination Port").tolist() if value]
        agg.src_ports.update(src_ports)
        agg.dst_ports.update(dst_ports)

        protocols = [value for value in _clean_str_series(group, "Protocol_name").tolist() if value]
        if not protocols:
            protocols = [value for value in _clean_str_series(group, "Protocol Type").tolist() if value]
        agg.protocol_counts.update(protocols)

        agg.label_counts.update(_clean_str_series(group, "label").tolist())
        agg.sublabel_counts.update(_clean_str_series(group, "subLabel").tolist())
        agg.subcat_counts.update(_clean_str_series(group, "subLabelCat").tolist())
        agg.phase_counts.update([phase_name] * n)


def _build_feature_frame(
    aggregates: Dict[int, WindowAgg],
    *,
    rolling_lookback: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    seen_endpoints: set[str] = set()
    prior_counts: list[float] = []

    for window_id in sorted(aggregates):
        agg = aggregates[window_id]
        n = max(int(agg.row_count), 1)
        endpoints = set(agg.endpoints)
        new_endpoints = endpoints - seen_endpoints
        new_endpoint_rate = len(new_endpoints) / max(len(endpoints), 1)
        seen_endpoints.update(endpoints)

        if prior_counts:
            baseline = float(np.mean(prior_counts[-rolling_lookback:]))
            burstiness = float(agg.row_count / max(baseline, 1.0))
        else:
            burstiness = 1.0
        prior_counts.append(float(agg.row_count))

        rate_mean = agg.rate_sum / n
        rate_std = _std_from_sums(agg.rate_sum, agg.rate_sq_sum, n)
        iat_mean = agg.iat_sum / n
        iat_std = _std_from_sums(agg.iat_sum, agg.iat_sq_sum, n)
        duration_mean = agg.duration_sum / n
        duration_std = _std_from_sums(agg.duration_sum, agg.duration_sq_sum, n)

        rate_cv = rate_std / max(abs(rate_mean), 1.0)
        iat_cv = iat_std / max(abs(iat_mean), 1.0e-6)
        duration_cv = duration_std / max(abs(duration_mean), 1.0e-6)
        flow_inconsistency = float(np.clip((0.45 * rate_cv) + (0.35 * iat_cv) + (0.20 * duration_cv), 0.0, 100.0))

        flag_disruption = float(agg.flag_sum / n)
        dst_entropy = _entropy(agg.dst_counts)
        proto_entropy = _entropy(agg.protocol_counts)
        density_entropy = float((0.70 * dst_entropy) + (0.30 * proto_entropy))

        rows.append(
            {
                "window_id": int(window_id),
                "phase": _mode(agg.phase_counts, "unknown"),
                "row_count": int(agg.row_count),
                "label": 1 if agg.malicious_count > 0 else 0,
                "attack_ratio": float(agg.malicious_count / n),
                "malicious_row_count": int(agg.malicious_count),
                "subLabel_mode": _mode(agg.sublabel_counts, "0"),
                "subLabelCat_mode": _mode(agg.subcat_counts, "0"),
                "unique_src_ip_count": int(len(agg.src_ips)),
                "unique_dst_ip_count": int(len(agg.dst_ips)),
                "unique_endpoint_count": int(len(endpoints)),
                "unique_src_port_count": int(len(agg.src_ports)),
                "unique_dst_port_count": int(len(agg.dst_ports)),
                "protocol_entropy": float(proto_entropy),
                "destination_entropy": float(dst_entropy),
                "rate_mean": float(rate_mean),
                "rate_std": float(rate_std),
                "iat_mean": float(iat_mean),
                "iat_std": float(iat_std),
                "duration_mean": float(duration_mean),
                "duration_std": float(duration_std),
                "flag_disruption_rate": float(flag_disruption),
                FEATURE_COLUMNS[0]: float(len(endpoints)),
                FEATURE_COLUMNS[1]: float(new_endpoint_rate),
                FEATURE_COLUMNS[2]: float(burstiness),
                FEATURE_COLUMNS[3]: float(flag_disruption),
                FEATURE_COLUMNS[4]: float(flow_inconsistency),
                FEATURE_COLUMNS[5]: float(density_entropy),
            }
        )

    return pd.DataFrame(rows).sort_values("window_id").reset_index(drop=True)


def preprocess_cicapt(
    *,
    raw_root: Path,
    output_dir: Path,
    phase: str,
    dt_minutes: int,
    dt_seconds: float | None,
    chunksize: int,
    max_rows: int | None,
    t0: float | None,
    rolling_lookback: int,
    write_parquet: bool,
) -> pd.DataFrame:
    paths = _csv_paths(raw_root, phase)
    for phase_name, path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing CICAPT NetworkData CSV for {phase_name}: {path}")

    if t0 is None:
        first_values = []
        for _phase_name, path in paths:
            local_min = None
            for probe in pd.read_csv(
                path,
                usecols=["ts"],
                chunksize=max(250_000, chunksize),
                dtype=str,
                on_bad_lines="skip",
            ):
                ts = pd.to_numeric(probe["ts"], errors="coerce").dropna()
                if not ts.empty:
                    value = float(ts.min())
                    local_min = value if local_min is None else min(local_min, value)
            if local_min is not None:
                first_values.append(float(local_min))
        if not first_values:
            raise ValueError("Could not infer t0 from CICAPT CSV files.")
        t0 = min(first_values)

    aggregates: Dict[int, WindowAgg] = defaultdict(WindowAgg)
    window_seconds = float(dt_seconds) if dt_seconds is not None else float(dt_minutes) * 60.0
    total_rows = 0

    for phase_name, path in paths:
        print(f"processing {phase_name}: {path}")
        for chunk in _read_chunks(path, chunksize=chunksize):
            if max_rows is not None:
                remaining = int(max_rows) - total_rows
                if remaining <= 0:
                    break
                if len(chunk) > remaining:
                    chunk = chunk.iloc[:remaining].copy()
            _update_aggregates(
                aggregates,
                chunk,
                phase_name=phase_name,
                t0=float(t0),
                window_seconds=window_seconds,
            )
            total_rows += int(len(chunk))
            if total_rows and total_rows % max(chunksize * 5, 1) == 0:
                print(f"  rows={total_rows:,} windows={len(aggregates):,}")
            if max_rows is not None and total_rows >= int(max_rows):
                break

    features = _build_feature_frame(aggregates, rolling_lookback=rolling_lookback)
    output_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_dir / "features.csv", index=False)
    meta = {
        "dataset": "CICAPT-IIOT",
        "raw_root": str(raw_root),
        "phase": str(phase),
        "dt_minutes": int(dt_minutes),
        "dt_seconds": float(window_seconds),
        "dt_minutes_effective": float(window_seconds) / 60.0,
        "t0": float(t0),
        "rows_processed": int(total_rows),
        "windows": int(len(features)),
        "feature_columns": list(FEATURE_COLUMNS),
    }
    pd.Series(meta).to_json(output_dir / "preprocess_meta.json", indent=2)
    if write_parquet:
        try:
            features.to_parquet(output_dir / "features.parquet", index=False)
        except Exception as exc:
            print(f"warning: failed to write parquet: {exc}")
    print(f"saved: {output_dir / 'features.csv'}")
    print(f"saved: {output_dir / 'preprocess_meta.json'}")
    return features


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess CICAPT-IIOT NetworkData CSV into QBM/QRKW window features.")
    parser.add_argument("--raw-root", default=str(DEFAULT_RAW_ROOT), help="CICAPT-IIOT root directory.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Processed output directory.")
    parser.add_argument("--phase", default="combined", choices=["phase1", "phase2", "combined"], help="Which phase(s) to process.")
    parser.add_argument("--dt-minutes", type=int, default=5, help="Window size in minutes.")
    parser.add_argument("--dt-seconds", type=float, default=None, help="Window size in seconds; overrides --dt-minutes.")
    parser.add_argument("--chunksize", type=int, default=300_000, help="CSV chunk size.")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional row cap for smoke tests.")
    parser.add_argument("--t0", type=float, default=None, help="Optional Unix timestamp origin.")
    parser.add_argument("--rolling-lookback", type=int, default=12, help="Lookback windows for burstiness baseline.")
    parser.add_argument("--no-parquet", action="store_true", help="Skip parquet output.")
    args = parser.parse_args()

    df = preprocess_cicapt(
        raw_root=Path(args.raw_root),
        output_dir=Path(args.output_dir),
        phase=str(args.phase),
        dt_minutes=int(args.dt_minutes),
        dt_seconds=args.dt_seconds,
        chunksize=int(args.chunksize),
        max_rows=args.max_rows,
        t0=args.t0,
        rolling_lookback=int(args.rolling_lookback),
        write_parquet=not bool(args.no_parquet),
    )
    print(df.head().to_string(index=False))
    print(df.tail().to_string(index=False))


if __name__ == "__main__":
    main()
