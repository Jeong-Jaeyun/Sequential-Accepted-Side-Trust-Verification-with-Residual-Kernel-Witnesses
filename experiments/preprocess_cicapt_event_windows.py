from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import pandas as pd

from experiments.preprocess_cicapt_iiot import (
    DEFAULT_RAW_ROOT,
    WindowAgg,
    _build_feature_frame,
    _csv_paths,
    _read_chunks,
    _update_aggregates,
)
from qbm.model import FEATURE_COLUMNS


def _parse_counts(value: str) -> List[int]:
    counts = [int(item.strip()) for item in str(value).split(",") if item.strip()]
    if not counts or any(item <= 0 for item in counts):
        raise ValueError("event counts must be positive integers")
    return sorted(set(counts))


def preprocess_event_count_sweep(
    *,
    raw_root: Path,
    output_root: Path,
    phase: str,
    event_counts: List[int],
    chunksize: int,
    max_rows: int | None,
    rolling_lookback: int,
) -> Dict[int, pd.DataFrame]:
    paths = _csv_paths(raw_root, phase)
    for phase_name, path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing CICAPT NetworkData CSV for {phase_name}: {path}")

    aggregates: Dict[int, Dict[int, WindowAgg]] = {count: defaultdict(WindowAgg) for count in event_counts}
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
            start = total_rows
            n = int(len(chunk))
            for count in event_counts:
                event_chunk = chunk.copy()
                event_chunk["ts"] = range(start, start + n)
                _update_aggregates(
                    aggregates[count],
                    event_chunk,
                    phase_name=phase_name,
                    t0=0.0,
                    window_seconds=float(count),
                )
            total_rows += n
            if total_rows and total_rows % max(chunksize * 5, 1) == 0:
                window_counts = ", ".join(f"{count}:{len(aggregates[count]):,}" for count in event_counts)
                print(f"  rows={total_rows:,} windows=({window_counts})")
            if max_rows is not None and total_rows >= int(max_rows):
                break

    outputs: Dict[int, pd.DataFrame] = {}
    for count in event_counts:
        features = _build_feature_frame(aggregates[count], rolling_lookback=rolling_lookback)
        output_dir = output_root / f"event_{count}"
        output_dir.mkdir(parents=True, exist_ok=True)
        features.to_csv(output_dir / "features.csv", index=False)
        meta = {
            "dataset": "CICAPT-IIOT",
            "raw_root": str(raw_root),
            "phase": str(phase),
            "window_mode": "event_count",
            "event_count": int(count),
            "event_order": "file_order",
            "rows_processed": int(total_rows),
            "windows": int(len(features)),
            "feature_columns": list(FEATURE_COLUMNS),
        }
        pd.Series(meta).to_json(output_dir / "preprocess_meta.json", indent=2)
        print(f"saved: {output_dir / 'features.csv'}")
        outputs[count] = features
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess CICAPT-IIOT into event-count flow windows.")
    parser.add_argument("--raw-root", default=str(DEFAULT_RAW_ROOT), help="CICAPT-IIOT root directory.")
    parser.add_argument("--output-root", default="data/processed/cicapt_iiot_event", help="Output root directory.")
    parser.add_argument("--phase", default="combined", choices=["phase1", "phase2", "combined"], help="Which phase(s) to process.")
    parser.add_argument("--event-counts", default="50,100,250", help="Comma-separated flow counts per window.")
    parser.add_argument("--chunksize", type=int, default=300_000, help="CSV chunk size.")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional row cap for smoke tests.")
    parser.add_argument("--rolling-lookback", type=int, default=12, help="Lookback windows for burstiness baseline.")
    args = parser.parse_args()

    outputs = preprocess_event_count_sweep(
        raw_root=Path(args.raw_root),
        output_root=Path(args.output_root),
        phase=str(args.phase),
        event_counts=_parse_counts(args.event_counts),
        chunksize=int(args.chunksize),
        max_rows=args.max_rows,
        rolling_lookback=int(args.rolling_lookback),
    )
    for count, df in outputs.items():
        print(f"\n[event_{count}]")
        print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
