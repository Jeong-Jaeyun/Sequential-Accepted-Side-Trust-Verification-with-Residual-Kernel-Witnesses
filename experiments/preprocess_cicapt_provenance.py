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

USECOLS = [
    "id",
    "type",
    "from",
    "to",
    "exe",
    "name",
    "pid",
    "ppid",
    "command line",
    "seen time",
    "start time",
    "time",
    "operation",
    "path",
    "subtype",
    "local address",
    "remote port",
    "protocol",
    "remote address",
    "local port",
    "label",
    "subLabel",
]

RISK_OPERATIONS = {
    "execve",
    "connect",
    "unlink",
    "rename",
    "rename (read)",
    "rename (write)",
    "load",
    "setgid",
    "setuid",
    "chmod",
    "chown",
}


@dataclass
class ProvenanceAgg:
    row_count: int = 0
    malicious_count: int = 0
    entities: set[str] = field(default_factory=set)
    processes: set[str] = field(default_factory=set)
    files: set[str] = field(default_factory=set)
    network_entities: set[str] = field(default_factory=set)
    pids: set[str] = field(default_factory=set)
    exe: set[str] = field(default_factory=set)
    command_lines: set[str] = field(default_factory=set)
    type_counts: Counter[str] = field(default_factory=Counter)
    operation_counts: Counter[str] = field(default_factory=Counter)
    sublabel_counts: Counter[str] = field(default_factory=Counter)
    phase_counts: Counter[str] = field(default_factory=Counter)
    edge_count: int = 0
    process_count: int = 0
    artifact_count: int = 0
    risk_op_count: int = 0


def _csv_paths(raw_root: Path, phase: str) -> list[tuple[str, Path]]:
    phase = phase.strip().lower()
    paths = {
        "phase1": raw_root / "Provenance_Logs" / "Phase1_Provenance.csv",
        "phase2": raw_root / "Provenance_Logs" / "Phase2_Provenance.csv",
    }
    if phase == "combined":
        return [("phase1", paths["phase1"]), ("phase2", paths["phase2"])]
    if phase not in paths:
        raise ValueError("phase must be one of: phase1, phase2, combined")
    return [(phase, paths[phase])]


def _read_chunks(path: Path, *, chunksize: int) -> Iterable[pd.DataFrame]:
    yield from pd.read_csv(
        path,
        usecols=USECOLS,
        chunksize=chunksize,
        dtype=str,
        on_bad_lines="skip",
    )


def _num(df: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce").fillna(default)


def _str(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series("", index=df.index, dtype=str)
    return df[column].fillna("").astype(str)


def _row_time(df: pd.DataFrame) -> pd.Series:
    candidates = pd.concat(
        [
            pd.to_numeric(df.get("time", pd.Series(np.nan, index=df.index)), errors="coerce"),
            pd.to_numeric(df.get("seen time", pd.Series(np.nan, index=df.index)), errors="coerce"),
            pd.to_numeric(df.get("start time", pd.Series(np.nan, index=df.index)), errors="coerce"),
        ],
        axis=1,
    )
    return candidates.min(axis=1)


def _entropy(counter: Counter[str]) -> float:
    total = float(sum(counter.values()))
    if total <= 0.0 or len(counter) <= 1:
        return 0.0
    probs = np.asarray([value / total for value in counter.values() if value > 0], dtype=float)
    entropy = float(-(probs * np.log(probs)).sum())
    return float(entropy / max(math.log(len(probs)), 1.0e-12))


def _mode(counter: Counter[str], default: str = "0") -> str:
    if not counter:
        return default
    return str(counter.most_common(1)[0][0])


def _infer_t0(paths: list[tuple[str, Path]], chunksize: int) -> float:
    mins: list[float] = []
    for _phase, path in paths:
        for chunk in _read_chunks(path, chunksize=chunksize):
            ts = _row_time(chunk).dropna()
            if not ts.empty:
                mins.append(float(ts.min()))
    if not mins:
        raise ValueError("Could not infer provenance t0.")
    return float(min(mins))


def _update_aggregates(
    aggregates: Dict[int, ProvenanceAgg],
    chunk: pd.DataFrame,
    *,
    phase_name: str,
    t0: float,
    window_seconds: float,
) -> int:
    ts = _row_time(chunk)
    valid = ts.notna()
    if not valid.any():
        return 0
    chunk = chunk.loc[valid].copy()
    ts = ts.loc[valid]
    window_ids = np.floor((ts.to_numpy(dtype=float) - float(t0)) / float(window_seconds)).astype(int)
    chunk["_window_id"] = window_ids
    labels = _num(chunk, "label", 0.0)
    chunk["__label"] = labels

    for window_id, group in chunk.groupby("_window_id", sort=False):
        if int(window_id) < 0:
            continue
        agg = aggregates[int(window_id)]
        n = int(len(group))
        agg.row_count += n
        agg.malicious_count += int((group["__label"] > 0.0).sum())
        agg.phase_counts.update([phase_name] * n)

        types = [value for value in _str(group, "type").tolist() if value]
        ops = [value for value in _str(group, "operation").tolist() if value]
        sublabels = [value for value in _str(group, "subLabel").tolist() if value]
        agg.type_counts.update(types)
        agg.operation_counts.update(ops)
        agg.sublabel_counts.update(sublabels)

        agg.edge_count += int(sum(1 for value in types if value.startswith("Was") or value == "Used"))
        agg.process_count += int(sum(1 for value in types if value == "Process"))
        agg.artifact_count += int(sum(1 for value in types if value == "Artifact"))
        agg.risk_op_count += int(sum(1 for value in ops if value in RISK_OPERATIONS))

        ids = [value for value in _str(group, "id").tolist() if value]
        src = [value for value in _str(group, "from").tolist() if value]
        dst = [value for value in _str(group, "to").tolist() if value]
        agg.entities.update(ids)
        agg.entities.update(src)
        agg.entities.update(dst)

        agg.pids.update(value for value in _str(group, "pid").tolist() if value)
        agg.pids.update(value for value in _str(group, "ppid").tolist() if value)
        agg.exe.update(value for value in _str(group, "exe").tolist() if value)
        agg.command_lines.update(value for value in _str(group, "command line").tolist() if value)
        agg.files.update(value for value in _str(group, "path").tolist() if value)

        local = [value for value in _str(group, "local address").tolist() if value]
        remote = [value for value in _str(group, "remote address").tolist() if value]
        agg.network_entities.update(local)
        agg.network_entities.update(remote)

    return int(valid.sum())


def _attack_info_times(raw_root: Path) -> np.ndarray:
    path = raw_root / "Supplementray_Material" / "attack_info.csv"
    if not path.exists():
        return np.asarray([], dtype=float)
    df = pd.read_csv(path)
    if "Time of Attack" not in df.columns:
        return np.asarray([], dtype=float)
    return pd.to_numeric(df["Time of Attack"], errors="coerce").dropna().to_numpy(dtype=float)


def _build_frame(
    aggregates: Dict[int, ProvenanceAgg],
    *,
    t0: float,
    window_seconds: float,
    rolling_lookback: int,
    attack_times: np.ndarray,
    attack_center_radius_seconds: float,
    label_mode: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    seen_entities: set[str] = set()
    prior_counts: list[float] = []
    attack_window_counts: Counter[int] = Counter()
    for value in attack_times:
        window_id = int(math.floor((float(value) - float(t0)) / float(window_seconds)))
        if window_id >= 0:
            attack_window_counts[window_id] += 1

    for window_id in sorted(aggregates):
        agg = aggregates[window_id]
        n = max(int(agg.row_count), 1)
        entities = set(agg.entities)
        new_entities = entities - seen_entities
        new_entity_rate = len(new_entities) / max(len(entities), 1)
        seen_entities.update(entities)

        if prior_counts:
            baseline = float(np.mean(prior_counts[-rolling_lookback:]))
            burstiness = float(agg.row_count / max(baseline, 1.0))
        else:
            burstiness = 1.0
        prior_counts.append(float(agg.row_count))

        type_entropy = _entropy(agg.type_counts)
        operation_entropy = _entropy(agg.operation_counts)
        sublabel_entropy = _entropy(agg.sublabel_counts)
        edge_ratio = agg.edge_count / n
        process_ratio = agg.process_count / n
        artifact_ratio = agg.artifact_count / n
        network_ratio = len(agg.network_entities) / max(len(entities), 1)
        risk_op_rate = agg.risk_op_count / n
        graph_shift = float(
            np.clip(
                (0.35 * operation_entropy)
                + (0.25 * type_entropy)
                + (0.20 * edge_ratio)
                + (0.10 * process_ratio)
                + (0.10 * network_ratio),
                0.0,
                10.0,
            )
        )
        density_entropy = float(np.clip((0.50 * type_entropy) + (0.35 * operation_entropy) + (0.15 * sublabel_entropy), 0.0, 1.0))

        window_center = float(t0) + (float(window_id) + 0.5) * float(window_seconds)
        if attack_times.size:
            min_distance = float(np.min(np.abs(attack_times - window_center)))
        else:
            min_distance = float("nan")
        attack_info_count = int(attack_window_counts.get(int(window_id), 0))
        if attack_center_radius_seconds > 0.0 and np.isfinite(min_distance):
            attack_centered = int(min_distance <= float(attack_center_radius_seconds))
        else:
            attack_centered = int(attack_info_count > 0)

        provenance_label = int(agg.malicious_count > 0)
        label_mode_norm = label_mode.strip().lower()
        if label_mode_norm == "attack_info_centered":
            label = attack_centered
        elif label_mode_norm == "union":
            label = int(provenance_label or attack_centered)
        else:
            label = provenance_label

        rows.append(
            {
                "window_id": int(window_id),
                "phase": _mode(agg.phase_counts, "unknown"),
                "row_count": int(agg.row_count),
                "label": int(label),
                "attack_ratio": float(agg.malicious_count / n),
                "malicious_row_count": int(agg.malicious_count),
                "subLabel_mode": _mode(agg.sublabel_counts, "0"),
                "subLabelCat_mode": _mode(agg.sublabel_counts, "0"),
                "attack_info_count": int(attack_info_count),
                "attack_centered_label": int(attack_centered),
                "attack_center_distance_sec": float(min_distance),
                "unique_entity_count": int(len(entities)),
                "unique_pid_count": int(len(agg.pids)),
                "unique_file_count": int(len(agg.files)),
                "unique_exe_count": int(len(agg.exe)),
                "unique_command_count": int(len(agg.command_lines)),
                "unique_network_entity_count": int(len(agg.network_entities)),
                "type_entropy": float(type_entropy),
                "operation_entropy": float(operation_entropy),
                "sublabel_entropy": float(sublabel_entropy),
                "risk_operation_rate": float(risk_op_rate),
                "edge_ratio": float(edge_ratio),
                "process_ratio": float(process_ratio),
                "artifact_ratio": float(artifact_ratio),
                FEATURE_COLUMNS[0]: float(len(entities)),
                FEATURE_COLUMNS[1]: float(new_entity_rate),
                FEATURE_COLUMNS[2]: float(burstiness),
                FEATURE_COLUMNS[3]: float(risk_op_rate),
                FEATURE_COLUMNS[4]: float(graph_shift),
                FEATURE_COLUMNS[5]: float(density_entropy),
            }
        )
    return pd.DataFrame(rows).sort_values("window_id").reset_index(drop=True)


def preprocess_provenance(
    *,
    raw_root: Path,
    output_dir: Path,
    phase: str,
    window_seconds: float,
    chunksize: int,
    max_rows: int | None,
    t0: float | None,
    rolling_lookback: int,
    label_mode: str,
    attack_center_radius_seconds: float,
) -> pd.DataFrame:
    paths = _csv_paths(raw_root, phase)
    for phase_name, path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing CICAPT provenance CSV for {phase_name}: {path}")
    if t0 is None:
        t0 = _infer_t0(paths, chunksize=max(chunksize, 50_000))

    aggregates: Dict[int, ProvenanceAgg] = defaultdict(ProvenanceAgg)
    total_rows = 0
    timestamped_rows = 0
    for phase_name, path in paths:
        print(f"processing {phase_name}: {path}")
        for chunk in _read_chunks(path, chunksize=chunksize):
            if max_rows is not None:
                remaining = int(max_rows) - total_rows
                if remaining <= 0:
                    break
                if len(chunk) > remaining:
                    chunk = chunk.iloc[:remaining].copy()
            timestamped_rows += _update_aggregates(
                aggregates,
                chunk,
                phase_name=phase_name,
                t0=float(t0),
                window_seconds=float(window_seconds),
            )
            total_rows += int(len(chunk))
            if max_rows is not None and total_rows >= int(max_rows):
                break

    features = _build_frame(
        aggregates,
        t0=float(t0),
        window_seconds=float(window_seconds),
        rolling_lookback=int(rolling_lookback),
        attack_times=_attack_info_times(raw_root),
        attack_center_radius_seconds=float(attack_center_radius_seconds),
        label_mode=str(label_mode),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_dir / "features.csv", index=False)
    meta = {
        "dataset": "CICAPT-IIOT",
        "source": "Provenance_Logs",
        "raw_root": str(raw_root),
        "phase": str(phase),
        "window_mode": "time",
        "dt_seconds": float(window_seconds),
        "t0": float(t0),
        "rows_processed": int(total_rows),
        "timestamped_rows": int(timestamped_rows),
        "windows": int(len(features)),
        "label_mode": str(label_mode),
        "attack_center_radius_seconds": float(attack_center_radius_seconds),
        "feature_columns": list(FEATURE_COLUMNS),
    }
    pd.Series(meta).to_json(output_dir / "preprocess_meta.json", indent=2)
    print(f"saved: {output_dir / 'features.csv'}")
    print(f"saved: {output_dir / 'preprocess_meta.json'}")
    return features


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess CICAPT-IIOT provenance logs into QRKW-compatible windows.")
    parser.add_argument("--raw-root", default=str(DEFAULT_RAW_ROOT), help="CICAPT-IIOT root directory.")
    parser.add_argument("--output-dir", default="data/processed/cicapt_iiot_provenance_60s", help="Processed output directory.")
    parser.add_argument("--phase", default="combined", choices=["phase1", "phase2", "combined"], help="Which phase(s) to process.")
    parser.add_argument("--window-seconds", type=float, default=60.0, help="Window size in seconds.")
    parser.add_argument("--chunksize", type=int, default=100_000, help="CSV chunk size.")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional row cap for smoke tests.")
    parser.add_argument("--t0", type=float, default=None, help="Optional Unix timestamp origin.")
    parser.add_argument("--rolling-lookback", type=int, default=12, help="Lookback windows for burstiness baseline.")
    parser.add_argument(
        "--label-mode",
        default="provenance",
        choices=["provenance", "attack_info_centered", "union"],
        help="Native label source for output label column.",
    )
    parser.add_argument(
        "--attack-center-radius-seconds",
        type=float,
        default=0.0,
        help="Mark windows whose center is within this radius of attack_info timestamps.",
    )
    args = parser.parse_args()

    df = preprocess_provenance(
        raw_root=Path(args.raw_root),
        output_dir=Path(args.output_dir),
        phase=str(args.phase),
        window_seconds=float(args.window_seconds),
        chunksize=int(args.chunksize),
        max_rows=args.max_rows,
        t0=args.t0,
        rolling_lookback=int(args.rolling_lookback),
        label_mode=str(args.label_mode),
        attack_center_radius_seconds=float(args.attack_center_radius_seconds),
    )
    print(df.head().to_string(index=False))
    print(df[df["label"] > 0].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
