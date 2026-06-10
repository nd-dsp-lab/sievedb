import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from typing import Optional
from benchmark.plots.style import apply_style, save_figure, resolve_output_dir, load_csv

DISP_COLORS = {
    "exact_hit":       "#4878cf",
    "containment_hit": "#6acc65",
    "partial_hit":     "#ff7f0e",
    "miss":            "#d62728",
}
DISP_LABELS = {
    "exact_hit":       "Exact hit",
    "containment_hit": "Containment hit",
    "partial_hit":     "Partial hit",
    "miss":            "Miss",
}
DISP_MARKERS = {
    "exact_hit":       "s",
    "containment_hit": "o",
    "partial_hit":     "^",
    "miss":            "D",
}
DISP_LINESTYLES = {
    "exact_hit":       (0, (4, 2)),
    "containment_hit": "solid",
    "partial_hit":     "solid",
    "miss":            (0, (1, 1)),
}

def plot_all(csv_path: str, output_dir: Optional[str] = None):
    apply_style()
    df = load_csv(csv_path)
    output_dir = str(resolve_output_dir(output_dir=output_dir, csv_path=csv_path))

    sem = df[df["cache_type"] == "semantic"].copy()
    sem["cache_fraction"] = sem["cache_fraction"].astype(float)
    fracs = sorted(sem["cache_fraction"].unique())
    fracs_pct = [int(f * 100) for f in fracs]
    x_pos = np.arange(len(fracs))

    stack_order = ["exact_hit", "containment_hit", "partial_hit", "miss"]
    pcts = {}
    for disp in stack_order:
        pcts[disp] = np.array([
            (sem[sem["cache_fraction"] == f]["cache_disposition"] == disp).sum()
            / max(len(sem[sem["cache_fraction"] == f]), 1) * 100
            for f in fracs
        ])

    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    width = 0.55
    bottoms = np.zeros(len(fracs))
    for disp in stack_order:
        ax.bar(
            x_pos, pcts[disp], width,
            bottom=bottoms,
            color=DISP_COLORS[disp],
            label=DISP_LABELS[disp],
            edgecolor="white",
            linewidth=0.4,
        )
        bottoms += pcts[disp]

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{p}%" for p in fracs_pct])
    ax.set_xlabel("Cache size (% of dataset)")
    ax.set_ylabel("Query fraction (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7, loc="upper center",
              bbox_to_anchor=(0.5, 1.18), ncol=4, reverse=True,
              frameon=False, handlelength=1.0, handletextpad=0.4,
              columnspacing=0.8)
    plt.tight_layout(rect=[0, 0, 1, 0.87])
    save_figure(fig, "exp2_cache_disposition", output_dir)

if __name__ == "__main__":
    import sys
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "benchmark/results/exp2_cache_sf1.csv"
    plot_all(csv_path)
