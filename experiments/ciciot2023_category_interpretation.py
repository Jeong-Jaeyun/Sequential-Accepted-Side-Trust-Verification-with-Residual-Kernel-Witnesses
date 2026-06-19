from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ATTACK_FAMILY = {
    "DDoS": "DDoS",
    "DoS": "DoS",
    "Mirai": "Mirai",
    "Recon": "Recon",
    "DNS_Spoofing": "Spoofing/MITM",
    "MITM": "Spoofing/MITM",
    "Backdoor_Malware": "Web/BF/Infiltration",
    "BrowserHijacking": "Web/BF/Infiltration",
    "CommandInjection": "Web/BF/Infiltration",
    "DictionaryBruteForce": "Web/BF/Infiltration",
    "SqlInjection": "Web/BF/Infiltration",
    "Uploading_Attack": "Web/BF/Infiltration",
    "VulnerabilityScan": "Web/BF/Infiltration",
    "XSS": "Web/BF/Infiltration",
    "Benign": "Benign",
}

METHOD_ORDER = {
    "old_qbm_default": 0,
    "qrkw_default": 1,
    "qrkw_threshold": 2,
    "contrastive_self_witness": 3,
    "qstw_stack": 4,
    "budgeted_qstw_gate": 5,
}


def ratio(num: int, den: int) -> float:
    return float(num) / float(den) if den else float("nan")


def family_for(category: str) -> str:
    return ATTACK_FAMILY.get(str(category), "Other")


def _empty_if_missing(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def _add_static_rows(static_by_category: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if static_by_category.empty:
        return rows
    method_map = {
        "s3_qbm_strongq": "old_qbm_default",
        "s3_qrkw_strongq": "qrkw_default",
    }
    for _, row in static_by_category.iterrows():
        method_key = method_map.get(str(row["pipeline_mode"]))
        if method_key is None:
            continue
        category = str(row["category"])
        attack_before = int(row["accepted_attack_before_stage2"])
        attack_veto = int(row["attack_vetoed_by_stage2"])
        rows.append(
            {
                "dataset": "CICIoT2023",
                "evaluation_scope": "stage2_pilot_network_only_external",
                "method_key": method_key,
                "q": np.nan,
                "category": category,
                "attack_family": family_for(category),
                "accepted_attack_before": attack_before,
                "attack_vetoed": attack_veto,
                "remaining_false_trust": int(row["remaining_false_trust"]),
                "attack_veto_rate": ratio(attack_veto, attack_before),
                "accepted_benign_before": int(row["accepted_benign_before_stage2"]),
                "benign_vetoed": int(row["benign_vetoed_by_stage2"]),
                "benign_veto_cost": float(row["benign_veto_cost"]) if pd.notna(row["benign_veto_cost"]) else np.nan,
            }
        )
    return rows


def _add_qrkw_sweep_rows(sweep_by_category: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if sweep_by_category.empty:
        return rows
    for _, row in sweep_by_category.iterrows():
        category = str(row["category"])
        attack_before = int(row["attack_before"])
        attack_veto = int(row["attack_veto"])
        rows.append(
            {
                "dataset": "CICIoT2023",
                "evaluation_scope": "stage2_pilot_network_only_external",
                "method_key": "qrkw_threshold",
                "q": float(row["q"]),
                "category": category,
                "attack_family": family_for(category),
                "accepted_attack_before": attack_before,
                "attack_vetoed": attack_veto,
                "remaining_false_trust": int(row["remaining_false_trust"]),
                "attack_veto_rate": ratio(attack_veto, attack_before),
                "accepted_benign_before": int(row["benign_before"]),
                "benign_vetoed": int(row["benign_veto"]),
                "benign_veto_cost": float(row["benign_cost"]) if pd.notna(row["benign_cost"]) else np.nan,
            }
        )
    return rows


def _add_qstw_rows(qstw_by_category: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if qstw_by_category.empty:
        return rows
    components = {"contrastive_self_witness", "qstw_stack", "budgeted_qstw_gate"}
    for _, row in qstw_by_category.iterrows():
        component = str(row["component"])
        if component not in components:
            continue
        category = str(row["category"])
        attack_before = int(row["accepted_attack_before_stage3"])
        attack_veto = int(row["attack_vetoed_by_stage3"])
        rows.append(
            {
                "dataset": "CICIoT2023",
                "evaluation_scope": "stage3_row_order_stress_test",
                "method_key": component,
                "q": float(row["q"]),
                "category": category,
                "attack_family": family_for(category),
                "accepted_attack_before": attack_before,
                "attack_vetoed": attack_veto,
                "remaining_false_trust": int(row["remaining_false_trust"]),
                "attack_veto_rate": ratio(attack_veto, attack_before),
                "accepted_benign_before": int(row["accepted_benign_before_stage3"]),
                "benign_vetoed": int(row["benign_vetoed_by_stage3"]),
                "benign_veto_cost": float(row["benign_veto_cost"]) if pd.notna(row["benign_veto_cost"]) else np.nan,
            }
        )
    return rows


def _family_long(category_long: pd.DataFrame) -> pd.DataFrame:
    if category_long.empty:
        return pd.DataFrame()
    grouped = (
        category_long.groupby(["dataset", "evaluation_scope", "method_key", "q", "attack_family"], dropna=False)
        .agg(
            accepted_attack_before=("accepted_attack_before", "sum"),
            attack_vetoed=("attack_vetoed", "sum"),
            remaining_false_trust=("remaining_false_trust", "sum"),
            accepted_benign_before=("accepted_benign_before", "sum"),
            benign_vetoed=("benign_vetoed", "sum"),
        )
        .reset_index()
    )
    grouped["attack_veto_rate"] = grouped.apply(
        lambda row: ratio(int(row["attack_vetoed"]), int(row["accepted_attack_before"])),
        axis=1,
    )
    grouped["benign_veto_cost"] = grouped.apply(
        lambda row: ratio(int(row["benign_vetoed"]), int(row["accepted_benign_before"])),
        axis=1,
    )
    grouped["_method_order"] = grouped["method_key"].map(METHOD_ORDER).fillna(99).astype(int)
    return grouped.sort_values(["attack_family", "_method_order", "q"]).drop(columns=["_method_order"]).reset_index(drop=True)


def _q_value_label(q_value: Any) -> str:
    if pd.isna(q_value):
        return "default"
    return f"q{float(q_value):.2f}".replace(".", "")


def _wide_q05(category_long: pd.DataFrame) -> pd.DataFrame:
    if category_long.empty:
        return pd.DataFrame()
    keep = category_long[
        category_long["method_key"].isin(
            ["old_qbm_default", "qrkw_default", "qrkw_threshold", "contrastive_self_witness", "qstw_stack", "budgeted_qstw_gate"]
        )
    ].copy()
    keep = keep[keep["q"].isna() | np.isclose(keep["q"].astype(float), 0.05, equal_nan=True)]
    rows = []
    for category, group in keep.groupby("category", dropna=False):
        item: dict[str, Any] = {
            "category": category,
            "attack_family": family_for(str(category)),
        }
        attack_before = int(group["accepted_attack_before"].max()) if not group.empty else 0
        item["accepted_attack_before"] = attack_before
        for _, row in group.iterrows():
            label = str(row["method_key"])
            if label == "qrkw_threshold":
                label = "qrkw_q05"
            elif label in {"contrastive_self_witness", "qstw_stack", "budgeted_qstw_gate"}:
                label = f"{label}_q05"
            item[f"{label}_attack_vetoed"] = int(row["attack_vetoed"])
            item[f"{label}_attack_veto_rate"] = float(row["attack_veto_rate"])
            item[f"{label}_benign_veto_cost"] = float(row["benign_veto_cost"]) if pd.notna(row["benign_veto_cost"]) else np.nan
        rows.append(item)
    wide = pd.DataFrame(rows)
    return wide.sort_values(["attack_family", "category"]).reset_index(drop=True)


def _overall_lookup(static_overall: pd.DataFrame, qrkw_sweep: pd.DataFrame, qstw_overall: pd.DataFrame) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    if not static_overall.empty:
        for mode, key in {"s3_qbm_strongq": "old_qbm_default", "s3_qrkw_strongq": "qrkw_default"}.items():
            row = static_overall[static_overall["pipeline_mode"].eq(mode)]
            if not row.empty:
                first = row.iloc[0]
                out[key] = {
                    "attack_veto_rate": float(first["attack_veto_rate"]),
                    "benign_veto_cost": float(first["benign_veto_cost"]),
                    "attack_vetoed": int(first["attack_vetoed_by_stage2"]),
                    "attack_before": int(first["accepted_attack_before_stage2"]),
                }
    if not qrkw_sweep.empty:
        row = qrkw_sweep[np.isclose(qrkw_sweep["q"].astype(float), 0.05)]
        if not row.empty:
            first = row.iloc[0]
            out["qrkw_q05"] = {
                "attack_veto_rate": float(first["attack_veto_rate"]),
                "benign_veto_cost": float(first["benign_cost"]),
                "attack_vetoed": int(first["attack_veto"]),
                "attack_before": int(first["attack_before"]),
            }
    if not qstw_overall.empty:
        for component in ["contrastive_self_witness", "qstw_stack", "budgeted_qstw_gate"]:
            row = qstw_overall[qstw_overall["component"].eq(component) & np.isclose(qstw_overall["q"].astype(float), 0.05)]
            if not row.empty:
                first = row.iloc[0]
                out[f"{component}_q05"] = {
                    "attack_veto_rate": float(first["attack_veto_rate"]),
                    "benign_veto_cost": float(first["benign_cost"]),
                    "attack_vetoed": int(first["attack_veto"]),
                    "attack_before": int(first["attack_before"]),
                }
    return out


def _write_report(
    *,
    output_dir: Path,
    overall: dict[str, dict[str, float]],
    family_long: pd.DataFrame,
    wide_q05: pd.DataFrame,
) -> None:
    lines = [
        "# CICIoT2023 Category-Wise Interpretation",
        "",
        "Scope: external network-only stress-test. No timestamp/order column exists, so QSTW rows are supplementary row-order stress-test evidence only.",
        "",
        "## Overall q=0.05 / Default",
        "",
        "| Method | Attack vetoed | Attack before | Attack veto (%) | Benign cost (%) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    labels = [
        ("old_qbm_default", "old QBM default"),
        ("qrkw_default", "QRKW default"),
        ("qrkw_q05", "QRKW q=0.05"),
        ("contrastive_self_witness_q05", "Contrastive self-witness q=0.05"),
        ("qstw_stack_q05", "QSTW stack q=0.05"),
        ("budgeted_qstw_gate_q05", "Budgeted QSTW q=0.05"),
    ]
    for key, label in labels:
        if key not in overall:
            continue
        row = overall[key]
        lines.append(
            f"| {label} | {int(row['attack_vetoed'])} | {int(row['attack_before'])} | "
            f"{float(row['attack_veto_rate']) * 100.0:.2f} | {float(row['benign_veto_cost']) * 100.0:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Family q=0.05",
            "",
            "| Family | Method | Attack vetoed | Attack before | Attack veto (%) |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    fam = family_long[family_long["q"].isna() | np.isclose(family_long["q"].astype(float), 0.05, equal_nan=True)].copy()
    fam = fam[fam["attack_family"].ne("Benign")]
    fam["_method_order"] = fam["method_key"].map(METHOD_ORDER).fillna(99).astype(int)
    fam = fam.sort_values(["attack_family", "_method_order", "q"])
    for _, row in fam.iterrows():
        label = str(row["method_key"])
        if label == "qrkw_threshold":
            label = "qrkw_q05"
        elif pd.notna(row["q"]) and label in {"contrastive_self_witness", "qstw_stack", "budgeted_qstw_gate"}:
            label = f"{label}_q05"
        lines.append(
            f"| {row['attack_family']} | {label} | {int(row['attack_vetoed'])} | "
            f"{int(row['accepted_attack_before'])} | {float(row['attack_veto_rate']) * 100.0:.2f} |"
        )

    if not wide_q05.empty:
        metric = "contrastive_self_witness_q05_attack_veto_rate"
        if metric in wide_q05.columns:
            attack_rows = wide_q05[wide_q05["attack_family"].ne("Benign")].copy()
            strong = attack_rows.sort_values(metric, ascending=False).head(5)
            weak = attack_rows.sort_values(metric, ascending=True).head(5)
            lines.extend(
                [
                    "",
                    "## Contrastive Split",
                    "",
                    "Strongest categories by contrastive self-witness at q=0.05:",
                ]
            )
            for _, row in strong.iterrows():
                lines.append(f"- {row['category']}: {float(row[metric]) * 100.0:.2f}%")
            lines.append("")
            lines.append("Weakest categories by contrastive self-witness at q=0.05:")
            for _, row in weak.iterrows():
                lines.append(f"- {row['category']}: {float(row[metric]) * 100.0:.2f}%")

    lines.extend(
        [
            "",
            "## Reading",
            "",
            "The external dataset does not support a strong temporal claim. The useful finding is that network-only residual separability is family-dependent, and CICIoT2023 favors contrastive residual witnesses more than the CICAPT-tuned budgeted QSTW policy.",
            "",
        ]
    )
    output_dir.joinpath("README.md").write_text("\n".join(lines), encoding="utf-8")


def _write_figures(
    *,
    output_dir: Path,
    static_overall: pd.DataFrame,
    qstw_overall: pd.DataFrame,
    family_long: pd.DataFrame,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    if not qstw_overall.empty:
        fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=160)
        labels = {
            "static_qrkw": "Static QRKW",
            "contrastive_self_witness": "Contrastive witness",
            "qstw_stack": "QSTW stack",
            "budgeted_qstw_gate": "Budgeted QSTW",
        }
        for component, label in labels.items():
            frame = qstw_overall[qstw_overall["component"].eq(component)].sort_values("benign_cost")
            if frame.empty:
                continue
            ax.plot(
                frame["benign_cost"] * 100.0,
                frame["attack_veto_rate"] * 100.0,
                marker="o",
                linewidth=1.8,
                markersize=4,
                label=label,
            )
        if not static_overall.empty:
            points = {
                "s3_qbm_strongq": "old QBM default",
                "s3_qrkw_strongq": "QRKW default",
            }
            for mode, label in points.items():
                row = static_overall[static_overall["pipeline_mode"].eq(mode)]
                if row.empty:
                    continue
                first = row.iloc[0]
                ax.scatter(
                    [float(first["benign_veto_cost"]) * 100.0],
                    [float(first["attack_veto_rate"]) * 100.0],
                    s=45,
                    marker="x",
                    label=label,
                )
        ax.set_xlabel("Benign acceptance cost (%)")
        ax.set_ylabel("Accepted attack veto rate (%)")
        ax.set_title("CICIoT2023 Network-Only Trade-off")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / "ciciot2023_overall_tradeoff_curve.png")
        plt.close(fig)

    if not family_long.empty:
        fam = family_long[
            (family_long["attack_family"].ne("Benign"))
            & (
                family_long["q"].isna()
                | np.isclose(family_long["q"].astype(float), 0.05, equal_nan=False)
            )
            & family_long["method_key"].isin(
                ["old_qbm_default", "qrkw_threshold", "contrastive_self_witness", "budgeted_qstw_gate"]
            )
        ].copy()
        if not fam.empty:
            fam["method_label"] = fam["method_key"].replace(
                {
                    "old_qbm_default": "old QBM",
                    "qrkw_threshold": "QRKW q=0.05",
                    "contrastive_self_witness": "Contrastive q=0.05",
                    "budgeted_qstw_gate": "Budgeted QSTW q=0.05",
                }
            )
            pivot = fam.pivot_table(
                index="attack_family",
                columns="method_label",
                values="attack_veto_rate",
                aggfunc="first",
            )
            order = ["DDoS", "DoS", "Mirai", "Recon", "Spoofing/MITM", "Web/BF/Infiltration"]
            pivot = pivot.reindex([item for item in order if item in pivot.index])
            fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=160)
            pivot.mul(100.0).plot(kind="bar", ax=ax, width=0.82)
            ax.set_xlabel("")
            ax.set_ylabel("Accepted attack veto rate (%)")
            ax.set_title("CICIoT2023 Family-Wise q=0.05 / Default")
            ax.grid(True, axis="y", alpha=0.25)
            ax.legend(fontsize=8, ncols=2)
            fig.tight_layout()
            fig.savefig(output_dir / "ciciot2023_family_q05_attack_veto.png")
            plt.close(fig)


def build(
    *,
    static_eval_dir: Path,
    qstw_dir: Path,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    static_overall = _empty_if_missing(static_eval_dir / "ciciot2023_static_qrkw_accepted_side.csv")
    static_by_category = _empty_if_missing(static_eval_dir / "ciciot2023_static_qrkw_accepted_side_by_category.csv")
    qrkw_sweep = _empty_if_missing(static_eval_dir / "ciciot2023_qrkw_threshold_sweep.csv")
    qrkw_sweep_by_category = _empty_if_missing(static_eval_dir / "ciciot2023_qrkw_threshold_sweep_by_category.csv")
    qstw_overall = _empty_if_missing(qstw_dir / "ciciot2023_row_order_qstw_eval.csv")
    qstw_by_category = _empty_if_missing(qstw_dir / "ciciot2023_row_order_qstw_by_category.csv")

    rows = []
    rows.extend(_add_static_rows(static_by_category))
    rows.extend(_add_qrkw_sweep_rows(qrkw_sweep_by_category))
    rows.extend(_add_qstw_rows(qstw_by_category))
    category_long = pd.DataFrame(rows)
    if not category_long.empty:
        category_long["_method_order"] = category_long["method_key"].map(METHOD_ORDER).fillna(99).astype(int)
        category_long = category_long.sort_values(["category", "_method_order", "q"]).drop(columns=["_method_order"])
        category_long = category_long.reset_index(drop=True)

    family_long = _family_long(category_long)
    wide = _wide_q05(category_long)
    overall = _overall_lookup(static_overall, qrkw_sweep, qstw_overall)

    output_dir.mkdir(parents=True, exist_ok=True)
    category_long.to_csv(output_dir / "ciciot2023_category_method_long.csv", index=False)
    family_long.to_csv(output_dir / "ciciot2023_family_method_long.csv", index=False)
    wide.to_csv(output_dir / "ciciot2023_category_method_comparison_q05.csv", index=False)
    _write_report(output_dir=output_dir, overall=overall, family_long=family_long, wide_q05=wide)
    _write_figures(output_dir=output_dir, static_overall=static_overall, qstw_overall=qstw_overall, family_long=family_long)
    return category_long, family_long, wide


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CICIoT2023 category-wise external interpretation tables.")
    parser.add_argument("--static-eval-dir", default="results/ciciot2023/stage2_static_qrkw/eval")
    parser.add_argument("--qstw-dir", default="results/ciciot2023/stage3_row_order_qstw")
    parser.add_argument("--output-dir", default="results/ciciot2023/stage4_category_interpretation")
    args = parser.parse_args()

    category_long, family_long, wide = build(
        static_eval_dir=Path(args.static_eval_dir),
        qstw_dir=Path(args.qstw_dir),
        output_dir=Path(args.output_dir),
    )
    print(f"saved: {Path(args.output_dir) / 'ciciot2023_category_method_long.csv'}")
    print(f"saved: {Path(args.output_dir) / 'ciciot2023_family_method_long.csv'}")
    print(f"saved: {Path(args.output_dir) / 'ciciot2023_category_method_comparison_q05.csv'}")
    cols = [
        "category",
        "attack_family",
        "accepted_attack_before",
        "old_qbm_default_attack_veto_rate",
        "qrkw_default_attack_veto_rate",
        "qrkw_q05_attack_veto_rate",
        "contrastive_self_witness_q05_attack_veto_rate",
        "qstw_stack_q05_attack_veto_rate",
        "budgeted_qstw_gate_q05_attack_veto_rate",
    ]
    available = [col for col in cols if col in wide.columns]
    print(wide[available].to_string(index=False))


if __name__ == "__main__":
    main()
