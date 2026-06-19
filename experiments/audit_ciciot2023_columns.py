from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_RAW_DIR = Path("data/raw/CICIoT2023")
DEFAULT_OUTPUT_DIR = Path("results/ciciot2023/audit")


TIMESTAMP_PATTERNS = (
    "timestamp",
    "time_stamp",
    "flow_start",
    "flow_end",
    "start_time",
    "end_time",
    "stime",
    "ltime",
    "date",
    "datetime",
)
ORDER_PATTERNS = ("row_id", "flow_id", "id", "index", "frame", "packet_id", "flow_order", "order")
SRC_DST_PATTERNS = (
    "src_ip",
    "source_ip",
    "src_addr",
    "source_addr",
    "src_mac",
    "source_mac",
    "dst_ip",
    "dest_ip",
    "destination_ip",
    "dst_addr",
    "dest_addr",
    "destination_addr",
    "dst_mac",
    "dest_mac",
    "destination_mac",
)
PORT_PATTERNS = ("port", "sport", "dport")
PROTOCOL_PATTERNS = (
    "protocol",
    "proto",
    "tcp",
    "udp",
    "icmp",
    "http",
    "https",
    "dns",
    "arp",
    "dhcp",
    "ipv",
    "ssh",
    "smtp",
    "telnet",
    "irc",
)
FLOW_PATTERNS = ("duration", "flow_duration", "iat")
PACKET_PATTERNS = ("packet", "pkt", "number", "count", "flag")
BYTE_PATTERNS = ("byte", "size", "length", "header", "tot sum", "tot size")
RATE_PATTERNS = ("rate", "srate", "drate")


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def has_any(name: str, patterns: Iterable[str]) -> bool:
    n = norm(name)
    return any(pattern in n for pattern in patterns)


def classify_label(label: object) -> tuple[str, str]:
    text = str(label)
    low = text.lower()
    if "benign" in low:
        return "Benign", text
    if "-" in text:
        category, sub = text.split("-", 1)
        return category, sub
    return text, text


def read_header(path: Path) -> list[str]:
    return list(pd.read_csv(path, nrows=0).columns)


def candidate_columns(columns: list[str]) -> dict[str, list[str]]:
    label_cols = [c for c in columns if norm(c) in {"label", "class", "attack", "attack_label", "target", "category", "subcategory", "sub_label"}]
    timestamp_cols = [c for c in columns if has_any(c, TIMESTAMP_PATTERNS)]
    order_cols = [c for c in columns if has_any(c, ORDER_PATTERNS)]
    # IAT is a duration-like feature, not an absolute timestamp.
    timestamp_cols = [c for c in timestamp_cols if norm(c) != "iat"]
    order_cols = [c for c in order_cols if norm(c) not in {"number", "ack_count", "syn_count", "fin_count", "urg_count", "rst_count"}]
    return {
        "timestamp": timestamp_cols,
        "order": order_cols,
        "label": label_cols,
        "src_dst": [c for c in columns if has_any(c, SRC_DST_PATTERNS)],
        "port": [c for c in columns if has_any(c, PORT_PATTERNS)],
        "protocol": [c for c in columns if has_any(c, PROTOCOL_PATTERNS)],
        "flow_duration": [c for c in columns if has_any(c, FLOW_PATTERNS)],
        "packet": [c for c in columns if has_any(c, PACKET_PATTERNS)],
        "byte": [c for c in columns if has_any(c, BYTE_PATTERNS)],
        "rate": [c for c in columns if has_any(c, RATE_PATTERNS)],
    }


def audit_labels(path: Path, label_col: str, chunksize: int) -> tuple[int, Counter, Counter, Counter]:
    row_count = 0
    labels: Counter = Counter()
    categories: Counter = Counter()
    subcategories: Counter = Counter()
    for chunk in pd.read_csv(path, usecols=[label_col], chunksize=chunksize, low_memory=False):
        series = chunk[label_col].fillna("__MISSING__").astype(str)
        row_count += int(len(series))
        labels.update(series)
        for value, count in series.value_counts().items():
            category, subcategory = classify_label(value)
            categories[category] += int(count)
            subcategories[subcategory] += int(count)
    return row_count, labels, categories, subcategories


def monotonic_check(path: Path, column: str, chunksize: int) -> dict[str, object]:
    previous = None
    checked = 0
    inversions = 0
    parse_failures = 0
    for chunk in pd.read_csv(path, usecols=[column], chunksize=chunksize, low_memory=False):
        values = pd.to_numeric(chunk[column], errors="coerce")
        if values.isna().all():
            parsed_dt = pd.to_datetime(chunk[column], errors="coerce")
            values = parsed_dt.astype("int64") if parsed_dt.notna().any() else values
        arr = values.to_numpy(dtype=float, na_value=np.nan)
        finite = arr[np.isfinite(arr)]
        parse_failures += int(len(arr) - len(finite))
        if finite.size == 0:
            continue
        diffs = np.diff(finite)
        inversions += int(np.sum(diffs < 0))
        if previous is not None and finite[0] < previous:
            inversions += 1
        previous = float(finite[-1])
        checked += int(finite.size)
    return {
        "column": column,
        "checked_values": checked,
        "parse_failures": parse_failures,
        "inversions": inversions,
        "monotonic_non_decreasing": bool(checked > 0 and inversions == 0),
    }


def top_counter(counter: Counter, n: int = 50) -> list[dict[str, object]]:
    total = sum(counter.values())
    rows = []
    for key, count in counter.most_common(n):
        rows.append({"name": key, "count": int(count), "ratio": float(count / total) if total else 0.0})
    return rows


def write_csv_counter(counter: Counter, path: Path, name_col: str) -> None:
    total = sum(counter.values())
    rows = [
        {name_col: key, "count": int(count), "ratio": float(count / total) if total else 0.0}
        for key, count in counter.most_common()
    ]
    pd.DataFrame(rows).to_csv(path, index=False)


def audit_file(path: Path, chunksize: int) -> dict[str, object]:
    columns = read_header(path)
    candidates = candidate_columns(columns)
    label_col = "label" if "label" in columns else (candidates["label"][0] if candidates["label"] else "")
    row_count = None
    labels: Counter = Counter()
    categories: Counter = Counter()
    subcategories: Counter = Counter()
    if label_col:
        row_count, labels, categories, subcategories = audit_labels(path, label_col, chunksize)

    monotonic = []
    for column in candidates["timestamp"] + candidates["order"]:
        monotonic.append(monotonic_check(path, column, chunksize))

    return {
        "path": str(path),
        "file_size_bytes": int(path.stat().st_size),
        "rows": row_count,
        "columns": columns,
        "column_count": len(columns),
        "candidates": candidates,
        "label_column": label_col,
        "label_top": top_counter(labels),
        "category_top": top_counter(categories),
        "subcategory_top": top_counter(subcategories),
        "monotonic_checks": monotonic,
    }


def dataframe_rows_for_columns(audits: list[dict[str, object]]) -> pd.DataFrame:
    rows = []
    for audit in audits:
        split = Path(audit["path"]).parent.name
        for col in audit["columns"]:
            rows.append(
                {
                    "split": split,
                    "column": col,
                    "normalized": norm(col),
                    "is_timestamp_candidate": col in audit["candidates"]["timestamp"],
                    "is_order_candidate": col in audit["candidates"]["order"],
                    "is_label_candidate": col in audit["candidates"]["label"],
                    "is_src_dst_candidate": col in audit["candidates"]["src_dst"],
                    "is_port_candidate": col in audit["candidates"]["port"],
                    "is_protocol_candidate": col in audit["candidates"]["protocol"],
                    "is_flow_duration_candidate": col in audit["candidates"]["flow_duration"],
                    "is_packet_candidate": col in audit["candidates"]["packet"],
                    "is_byte_candidate": col in audit["candidates"]["byte"],
                    "is_rate_candidate": col in audit["candidates"]["rate"],
                }
            )
    return pd.DataFrame(rows)


def build_global_summary(audits: list[dict[str, object]]) -> dict[str, object]:
    all_columns = audits[0]["columns"] if audits else []
    common_schema = all(audit["columns"] == all_columns for audit in audits)
    total_rows = sum(int(audit["rows"] or 0) for audit in audits)
    categories = Counter()
    labels = Counter()
    for audit in audits:
        labels.update({row["name"]: row["count"] for row in audit["label_top"]})
        categories.update({row["name"]: row["count"] for row in audit["category_top"]})
    candidates = candidate_columns(all_columns)
    timestamp_available = bool(candidates["timestamp"])
    explicit_order_available = bool(candidates["order"])
    src_dst_or_port_available = bool(candidates["src_dst"] or candidates["port"])
    protocol_available = bool(candidates["protocol"])
    duration_packet_byte_rate_available = bool(
        candidates["flow_duration"] and (candidates["packet"] or candidates["byte"]) and candidates["rate"]
    )
    if timestamp_available:
        row_order_assessment = "timestamp candidate exists; monotonic check required per split"
    elif explicit_order_available:
        row_order_assessment = "explicit order/id candidate exists; use only after monotonic/semantic validation"
    else:
        row_order_assessment = (
            "no timestamp or explicit order column; row order is implicit and cannot support strong temporal QSTW claims"
        )
    return {
        "split_count": len(audits),
        "common_schema": common_schema,
        "total_rows": total_rows,
        "column_count": len(all_columns),
        "timestamp_available": timestamp_available,
        "explicit_order_available": explicit_order_available,
        "label_available": any(bool(audit["label_column"]) for audit in audits),
        "separate_category_column_available": any(norm(c) in {"category", "cat"} for c in all_columns),
        "separate_subcategory_column_available": any(norm(c) in {"subcategory", "sub_category", "sub_label"} for c in all_columns),
        "derived_category_from_label_available": bool(labels),
        "src_dst_or_port_available": src_dst_or_port_available,
        "protocol_available": protocol_available,
        "duration_packet_byte_rate_available": duration_packet_byte_rate_available,
        "row_order_assessment": row_order_assessment,
        "recommended_external_protocol": (
            "static QRKW accepted-side external stress-test as main CICIoT2023 result; "
            "QSTW temporal/accumulation only as row-order stress-test or order-available subset"
            if not timestamp_available and not explicit_order_available
            else "static QRKW plus order-aware QSTW can be evaluated after order validation"
        ),
        "columns": all_columns,
        "candidate_columns": candidates,
        "top_categories": top_counter(categories, n=100),
        "top_labels": top_counter(labels, n=100),
    }


def write_report(summary: dict[str, object], audits: list[dict[str, object]], output_dir: Path) -> None:
    lines = [
        "# CICIoT2023 Column Audit",
        "",
        "## Verdict",
        "",
        f"- Common schema across splits: `{summary['common_schema']}`",
        f"- Total rows across audited splits: `{summary['total_rows']}`",
        f"- Timestamp column available: `{summary['timestamp_available']}`",
        f"- Explicit order column available: `{summary['explicit_order_available']}`",
        f"- Label column available: `{summary['label_available']}`",
        f"- Separate category/subcategory columns: `{summary['separate_category_column_available']}` / `{summary['separate_subcategory_column_available']}`",
        f"- Category can be derived from label: `{summary['derived_category_from_label_available']}`",
        f"- src/dst/port columns available: `{summary['src_dst_or_port_available']}`",
        f"- Protocol-derived features available: `{summary['protocol_available']}`",
        f"- Duration/packet-or-byte/rate features available: `{summary['duration_packet_byte_rate_available']}`",
        "",
        f"Row-order assessment: {summary['row_order_assessment']}",
        "",
        f"Recommended use: {summary['recommended_external_protocol']}",
        "",
        "## Direct Answers",
        "",
        "1. timestamp or flow order: no explicit timestamp/order column was found.",
        "2. label/category/subcategory: `label` exists; category/subcategory must be derived from label strings.",
        "3. src/dst/protocol/port: protocol-derived columns exist; src/dst identity and port columns were not found.",
        "4. flow duration/packet/byte/rate: duration, flags/count-like fields, byte/size-like fields, and rate fields exist.",
        "5. row order preserves time: not verifiable from columns; do not make strong temporal/accumulation claims on CICIoT2023.",
        "",
        "## Split Summary",
        "",
        "| Split | Rows | Size MB | Label column | Timestamp candidates | Order candidates |",
        "| --- | ---: | ---: | --- | --- | --- |",
    ]
    for audit in audits:
        split = Path(audit["path"]).parent.name
        size_mb = int(audit["file_size_bytes"]) / (1024 * 1024)
        lines.append(
            f"| {split} | {audit['rows']} | {size_mb:.1f} | `{audit['label_column']}` | "
            f"`{', '.join(audit['candidates']['timestamp'])}` | `{', '.join(audit['candidates']['order'])}` |"
        )
    lines.extend(["", "## Top Categories", "", "| Category | Count | Ratio |", "| --- | ---: | ---: |"])
    for row in summary["top_categories"][:30]:
        lines.append(f"| {row['name']} | {row['count']} | {row['ratio']:.4f} |")
    lines.extend(["", "## Top Labels", "", "| Label | Count | Ratio |", "| --- | ---: | ---: |"])
    for row in summary["top_labels"][:50]:
        lines.append(f"| {row['name']} | {row['count']} | {row['ratio']:.4f} |")
    lines.append("")
    (output_dir / "ciciot2023_column_audit.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit CICIoT2023 columns before external stress-test experiments.")
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--chunksize", type=int, default=500_000)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_paths = sorted(raw_dir.glob("*/*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found under {raw_dir}")

    audits = [audit_file(path, args.chunksize) for path in csv_paths]
    summary = build_global_summary(audits)

    (output_dir / "ciciot2023_column_audit.json").write_text(
        json.dumps({"summary": summary, "splits": audits}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    dataframe_rows_for_columns(audits).to_csv(output_dir / "ciciot2023_column_inventory.csv", index=False)
    for audit in audits:
        split = Path(audit["path"]).parent.name
        write_csv_counter(Counter({row["name"]: row["count"] for row in audit["label_top"]}), output_dir / f"{split}_label_counts.csv", "label")
        write_csv_counter(Counter({row["name"]: row["count"] for row in audit["category_top"]}), output_dir / f"{split}_category_counts.csv", "category")
    write_csv_counter(Counter({row["name"]: row["count"] for row in summary["top_labels"]}), output_dir / "all_label_counts.csv", "label")
    write_csv_counter(Counter({row["name"]: row["count"] for row in summary["top_categories"]}), output_dir / "all_category_counts.csv", "category")
    write_report(summary, audits, output_dir)

    print(f"saved: {output_dir / 'ciciot2023_column_audit.md'}")
    print(f"saved: {output_dir / 'ciciot2023_column_audit.json'}")
    print(f"timestamp_available={summary['timestamp_available']}")
    print(f"explicit_order_available={summary['explicit_order_available']}")
    print(f"recommended_external_protocol={summary['recommended_external_protocol']}")


if __name__ == "__main__":
    main()
