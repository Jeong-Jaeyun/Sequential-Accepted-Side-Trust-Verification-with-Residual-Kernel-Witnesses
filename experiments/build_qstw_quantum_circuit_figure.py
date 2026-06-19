from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle


FEATURE_LABELS = [
    ("q0", "trust-sim gap"),
    ("q1", "overlap spread"),
    ("q2", "context dev."),
    ("q3", "policy contra."),
    ("q4", "coherence loss"),
    ("q5", "benign delta"),
    ("q6", "temporal inc."),
    ("q7", "witness disagree"),
]

PAIR_TERMS = [
    (0, 1, "0.18", r"$\alpha_{01}$"),
    (0, 4, "0.14", r"$\alpha_{04}$"),
    (2, 3, "0.18", r"$\alpha_{23}$"),
    (2, 5, "0.20", r"$\alpha_{25}$"),
    (6, 7, "0.20", r"$\alpha_{67}$"),
    (3, 6, "0.16", r"$\alpha_{36}$"),
]

WIRE_COLOR = "#384252"
TEXT_COLOR = "#111827"
ENCODE_FC = "#dbeafe"
ENTANGLE_FC = "#ede9fe"
OUTPUT_FC = "#ecfdf5"
EDGE_COLOR = "#1f2937"


def _gate(ax: plt.Axes, x: float, y: float, text: str, *, fc: str, width: float = 0.78, height: float = 0.46) -> None:
    box = FancyBboxPatch(
        (x - width / 2.0, y - height / 2.0),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.035",
        linewidth=1.0,
        edgecolor=EDGE_COLOR,
        facecolor=fc,
        zorder=5,
    )
    ax.add_patch(box)
    ax.text(x, y, text, ha="center", va="center", fontsize=8.2, color=TEXT_COLOR, zorder=6)


def _rzz(ax: plt.Axes, x: float, y1: float, y2: float, label: str) -> None:
    lo, hi = sorted([y1, y2])
    ax.plot([x, x], [lo, hi], color=EDGE_COLOR, lw=1.15, zorder=3)
    for y in (y1, y2):
        ax.add_patch(Circle((x, y), radius=0.075, facecolor=ENTANGLE_FC, edgecolor=EDGE_COLOR, lw=1.0, zorder=4))
    _gate(ax, x, (y1 + y2) / 2.0, label, fc="white", width=0.66, height=0.34)


def build_figure(out_stem: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    n = len(FEATURE_LABELS)
    y_positions = {idx: float(n - 1 - idx) for idx in range(n)}
    fig, ax = plt.subplots(figsize=(12.0, 5.4))
    ax.set_xlim(-0.15, 12.4)
    ax.set_ylim(-1.15, n - 0.15)
    ax.axis("off")

    x_start = 1.35
    x_end = 11.65
    for idx, (qid, label) in enumerate(FEATURE_LABELS):
        y = y_positions[idx]
        ax.plot([x_start, x_end], [y, y], color=WIRE_COLOR, lw=1.1, zorder=1)
        ax.text(0.0, y, f"{qid}", ha="left", va="center", fontsize=9.0, color=TEXT_COLOR, fontweight="bold")
        ax.text(0.36, y, label, ha="left", va="center", fontsize=8.4, color="#374151")
        _gate(ax, 2.25, y, r"$R_Y(\theta_k)$", fc=ENCODE_FC)
        _gate(ax, 3.25, y, r"$R_Z(\varphi_k)$", fc=ENCODE_FC)

    pair_xs = [4.65, 5.65, 6.65, 7.65, 8.65, 9.65]
    for x, (left, right, _coupling, label) in zip(pair_xs, PAIR_TERMS):
        _rzz(ax, x, y_positions[left], y_positions[right], label)

    _gate(ax, 11.05, (y_positions[0] + y_positions[n - 1]) / 2.0, r"$|\psi_Q(x)\rangle$", fc=OUTPUT_FC, width=1.05, height=0.62)

    ax.text(2.75, n - 0.32, "local compatibility encoding", ha="center", va="bottom", fontsize=9.5, color=TEXT_COLOR)
    ax.text(7.15, n - 0.32, "sparse residual-pair RZZ interactions", ha="center", va="bottom", fontsize=9.5, color=TEXT_COLOR)
    ax.text(11.05, n - 0.32, "feature state", ha="center", va="bottom", fontsize=9.5, color=TEXT_COLOR)

    ax.plot([4.05, 4.05], [-0.55, n - 0.45], color="#9ca3af", lw=0.8, ls=(0, (4, 3)))
    ax.plot([10.25, 10.25], [-0.55, n - 0.45], color="#9ca3af", lw=0.8, ls=(0, (4, 3)))

    formula = (
        r"$\theta_k=2\arcsin\sqrt{x_k}$,  "
        r"$\varphi_k=\lambda_\varphi\pi(2x_k-1)$,  "
        r"$\alpha_{ij}=L\,\kappa_{ij}(c_i+c_j)/2$,  "
        r"$c_k=2x_k-1$"
    )
    ax.text(6.05, -0.38, formula, ha="center", va="center", fontsize=8.4, color="#374151")
    ax.text(
        6.05,
        -0.83,
        "The same 8-qubit feature-map template is used for static QRKW and temporal QRKW inside QSTW.",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#4b5563",
    )

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".png"), dpi=420, bbox_inches="tight")
    plt.close(fig)


def write_metadata(out_stem: Path) -> None:
    payload = {
        "name": "QSTW QRKW/T-QRKW quantum feature-map primitive",
        "residual_dimension": 8,
        "feature_labels": [{"qubit": qid, "feature": label} for qid, label in FEATURE_LABELS],
        "local_encoding": ["RY(theta_k)", "RZ(phi_k)"],
        "theta": "2 * arcsin(sqrt(x_k))",
        "phi": "lambda_phi * pi * (2*x_k - 1)",
        "lambda_phi": 0.28,
        "layers": 2,
        "rzz_pair_terms": [
            {"left": left, "right": right, "coupling": float(coupling), "symbol": symbol.replace("$", "")}
            for left, right, coupling, symbol in PAIR_TERMS
        ],
        "angle": "alpha_ij = layers * coupling_ij * ((2*x_i - 1) + (2*x_j - 1)) / 2",
        "used_by": ["static QRKW risk R_Q", "temporal QRKW risk R_T"],
        "non_quantum_qstw_channels": ["sequential accumulator R_A", "contrastive risk R_C", "multi-scale risk R_S"],
    }
    out_stem.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the supplementary QSTW quantum feature-map circuit figure.")
    parser.add_argument("--out-stem", default="documents/figure/qstw_quantum_feature_map")
    args = parser.parse_args()
    out_stem = Path(args.out_stem)
    build_figure(out_stem)
    write_metadata(out_stem)
    print(f"saved: {out_stem.with_suffix('.pdf')}")
    print(f"saved: {out_stem.with_suffix('.png')}")
    print(f"saved: {out_stem.with_suffix('.json')}")


if __name__ == "__main__":
    main()
