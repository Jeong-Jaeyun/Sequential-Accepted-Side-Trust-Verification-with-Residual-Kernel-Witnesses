from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import pandas as pd


DEFAULT_VARIANTS: Dict[str, str] = {
    "flow_10s": "data/processed/cicapt_iiot_flow_10s",
    "event_50": "data/processed/cicapt_iiot_event/event_50",
    "provenance_30s": "data/processed/cicapt_iiot_provenance_30s",
}


def _label_mask(df: pd.DataFrame) -> pd.Series:
    label = pd.to_numeric(df.get("label", 0), errors="coerce").fillna(0.0) > 0.0
    ratio = pd.to_numeric(df.get("attack_ratio", 0), errors="coerce").fillna(0.0) > 0.0
    return label | ratio


def build_focus_set(
    *,
    input_dir: Path,
    output_dir: Path,
    benign_prefix: int,
    radius_windows: int,
) -> pd.DataFrame:
    path = input_dir / "features.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing features.csv: {path}")
    df = pd.read_csv(path, low_memory=False).sort_values("window_id").reset_index(drop=True)
    attack_mask = _label_mask(df)
    if not bool(attack_mask.any()):
        raise ValueError(f"No native attack/source-label windows in {path}")

    keep = pd.Series(False, index=df.index)
    benign_prefix_idx = df.index[~attack_mask][: max(0, int(benign_prefix))]
    keep.loc[benign_prefix_idx] = True

    radius = max(0, int(radius_windows))
    attack_positions = df.index[attack_mask].to_list()
    n = len(df)
    for pos in attack_positions:
        lo = max(0, int(pos) - radius)
        hi = min(n - 1, int(pos) + radius)
        keep.iloc[lo : hi + 1] = True

    out = df.loc[keep].copy().sort_values("window_id").reset_index(drop=True)
    out["native_focus_set"] = 1
    out["native_focus_radius_windows"] = int(radius)
    out["native_focus_benign_prefix"] = int(benign_prefix)

    output_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_dir / "features.csv", index=False)
    meta = {
        "source_processed_dir": str(input_dir),
        "focus_mode": "benign_prefix_plus_attack_neighborhood",
        "benign_prefix": int(benign_prefix),
        "radius_windows": int(radius),
        "source_windows": int(len(df)),
        "source_attack_windows": int(attack_mask.sum()),
        "focused_windows": int(len(out)),
        "focused_attack_windows": int(_label_mask(out).sum()),
    }
    pd.Series(meta).to_json(output_dir / "preprocess_meta.json", indent=2)
    print(
        f"saved: {output_dir / 'features.csv'} "
        f"(source={len(df):,}, focus={len(out):,}, attacks={int(_label_mask(out).sum()):,})"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CICAPT native attack-centered focused feature sets.")
    parser.add_argument("--output-root", default="data/processed/cicapt_native_focus", help="Output root directory.")
    parser.add_argument("--benign-prefix", type=int, default=1000, help="Number of early benign windows to keep for calibration.")
    parser.add_argument("--radius-windows", type=int, default=12, help="Window radius around every native attack window.")
    parser.add_argument(
        "--variants",
        default="flow_10s,event_50,provenance_30s",
        help="Comma-separated variant keys. Known keys: flow_10s,event_50,provenance_30s.",
    )
    args = parser.parse_args()

    output_root = Path(args.output_root)
    for key in [item.strip() for item in str(args.variants).split(",") if item.strip()]:
        if key not in DEFAULT_VARIANTS:
            raise KeyError(f"Unknown variant key: {key}")
        build_focus_set(
            input_dir=Path(DEFAULT_VARIANTS[key]),
            output_dir=output_root / key,
            benign_prefix=int(args.benign_prefix),
            radius_windows=int(args.radius_windows),
        )


if __name__ == "__main__":
    main()
