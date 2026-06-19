from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_TABLE = Path("results/experiments/paper_cicapt_native_pack/tables/table2_default_accepted_side_native_evaluation.csv")
CLASSICAL_TABLE = Path("results/experiments/05_classical_residual_kernel_ablation/cicapt_classical_kernel_ablation.csv")

VARIANT_MAP = {
    "Provenance 30 s full": "Prov. 30s",
    "Provenance 60 s full": "Prov. 60s",
    "provenance_30s_full": "Prov. 30s",
    "provenance_60s_full": "Prov. 60s",
}


def _fmt_bcc(value: float) -> str:
    return f"{float(value):.2f}%"


def _fmt_veto(veto: int, total: int) -> str:
    return f"{int(veto)}/{int(total)}"


def build(out_dir: Path) -> None:
    default_df = pd.read_csv(DEFAULT_TABLE)
    classical_df = pd.read_csv(CLASSICAL_TABLE)
    rows: list[dict[str, object]] = []

    for _, row in default_df.iterrows():
        if row["Method"] != "S3+StrongQ+old QBM":
            continue
        variant = VARIANT_MAP.get(str(row["Variant"]), str(row["Variant"]))
        if variant not in {"Prov. 30s", "Prov. 60s"}:
            continue
        rows.append(
            {
                "Variant": variant,
                "Gate": "old QBM default",
                "Score type": "single residual energy",
                "Prototype top-k": "No",
                "Benign quantile calibration": "No",
                "Threshold protocol": "default locked threshold",
                "Veto": _fmt_veto(row["Vetoed attack"], row["Accepted attack before"]),
                "BCC": _fmt_bcc(row["Benign cost (%)"]),
            }
        )

    for variant_key in ["provenance_30s_full", "provenance_60s_full"]:
        variant = VARIANT_MAP[variant_key]
        subset = classical_df[(classical_df["variant"] == variant_key) & (pd.to_numeric(classical_df["q"], errors="coerce") == 0.05)]
        for method, gate, score_type in [
            ("Classical Mahalanobis", "Mahalanobis control", "prototype kernel distance"),
            ("QRKW", "QRKW", "quantum prototype kernel"),
        ]:
            item = subset[subset["method"] == method].iloc[0]
            rows.append(
                {
                    "Variant": variant,
                    "Gate": gate,
                    "Score type": score_type,
                    "Prototype top-k": "Yes",
                    "Benign quantile calibration": "Yes",
                    "Threshold protocol": "accepted-benign q=0.05 quantile",
                    "Veto": _fmt_veto(item["attack_veto"], item["attack_before"]),
                    "BCC": _fmt_bcc(float(item["benign_cost"]) * 100.0),
                }
            )

    out = pd.DataFrame(rows)
    out["Variant_order"] = out["Variant"].map({"Prov. 60s": 0, "Prov. 30s": 1})
    out["Gate_order"] = out["Gate"].map({"old QBM default": 0, "Mahalanobis control": 1, "QRKW": 2})
    out = out.sort_values(["Variant_order", "Gate_order"]).drop(columns=["Variant_order", "Gate_order"])

    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "gate_protocol_ablation_table.csv", index=False)
    with (out_dir / "gate_protocol_ablation_table.tex").open("w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{lllcccrr}\n")
        f.write("\\toprule\n")
        f.write("Variant & Gate & Score type & Top-$k$ & Cal. & Threshold & Veto & BCC \\\\\n")
        f.write("\\midrule\n")
        for _, row in out.iterrows():
            f.write(
                f"{row['Variant']} & {row['Gate']} & {row['Score type']} & "
                f"{row['Prototype top-k']} & {row['Benign quantile calibration']} & "
                f"{row['Threshold protocol']} & {row['Veto']} & {row['BCC']} \\\\\n"
            )
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
    print(f"saved: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build old-QBM/Mahalanobis/QRKW protocol ablation table.")
    parser.add_argument("--out-dir", default="results/experiments/07_gate_protocol_ablation")
    args = parser.parse_args()
    build(Path(args.out_dir))


if __name__ == "__main__":
    main()
