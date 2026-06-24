"""Paper C figures from committed evidence (vector PDFs).

  fig_battery.pdf, settled-science by controller across the 4 actuator-fault classes
  fig_gainbias.pdf, the GAIN+BIAS "wall" that sits at 0% for all but the RMA+DOB and bias oracle

Numbers from taxonomy_settled.json (WS1 battery) and gain_bias_dob.json (DOB). Run from
paper/controller_study/ via ``python figures.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TAX = json.loads((ROOT / "evidence/program/taxonomy_settled.json").read_text())
DOB = json.loads((ROOT / "evidence/program/gain_bias_dob.json").read_text())
FIGS = Path(__file__).resolve().parent / "figs"
FIGS.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9})

CLASSES = ["sign", "gain", "gain_bias", "total_loss"]
CLABEL = ["SIGN", "GAIN", "GAIN+BIAS", "LOSS"]


def _rate(src: str, key: str, c: str) -> float:
    if src == "tax":
        return 100 * float(TAX["by_class"][c][key]["settled_science"]["rate"])
    return 100 * float(DOB["by_class"][c][key]["settled_science_rate"])


def fig_battery() -> None:
    rows = [
        ("PD", "tax", "pd_fault_unaware"),
        ("Classical", "tax", "classical_adaptive"),
        ("RMA [WS1]", "tax", "rma_student_latched"),
        ("RMA+DOB [ours]", "dob", "rma_widebias_plus_dob"),
        ("Oracle (g+b)", "dob", "teacher_bias_ff_oracle"),
    ]
    import numpy as np

    x = np.arange(len(CLASSES))
    w = 0.16
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    colors = ["#7f7f7f", "#ff7f0e", "#1f77b4", "#2ca02c", "#9467bd"]
    for i, (label, src, key) in enumerate(rows):
        vals = [_rate(src, key, c) for c in CLASSES]
        ax.bar(x + (i - 2) * w, vals, w, label=label, color=colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels(CLABEL)
    ax.set_ylabel("settled-science (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Controller battery (held-out faults, settled gate)")
    ax.legend(fontsize=7, ncol=5, loc="upper center", frameon=False, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_battery.pdf")
    plt.close(fig)


def fig_gainbias() -> None:
    rows = [
        ("PD", "tax", "pd_fault_unaware"),
        ("Classical", "tax", "classical_adaptive"),
        ("ICL", "tax", "icl_adaptive_lit"),
        ("Nussbaum", "tax", "nussbaum_adaptive_lit"),
        ("GRU+PPO", "tax", "gru_ppo_fair"),
        ("RMA [WS1]", "tax", "rma_student_latched"),
        ("teacher\n(g oracle)", "tax", "teacher_privileged"),
        ("RMA+DOB\n[ours]", "dob", "rma_widebias_plus_dob"),
        ("oracle\n(g+b)", "dob", "teacher_bias_ff_oracle"),
    ]
    vals = [_rate(src, key, "gain_bias") for _, src, key in rows]
    labels = [r[0] for r in rows]
    colors = ["#7f7f7f"] * 7 + ["#2ca02c", "#9467bd"]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    bars = ax.bar(labels, vals, color=colors)
    for rect, v in zip(bars, vals, strict=True):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_ylabel("GAIN+BIAS settled (%)")
    ax.set_ylim(0, 105)
    ax.set_title("The additive-bias wall, 0\\% for all but the disturbance observer")
    ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_gainbias.pdf")
    plt.close(fig)


def main() -> None:
    fig_battery()
    fig_gainbias()
    print(f"wrote 2 figures to {FIGS}")


if __name__ == "__main__":
    main()
