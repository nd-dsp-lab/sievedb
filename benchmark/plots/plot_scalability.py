import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from typing import Optional
from benchmark.plots.style import apply_style, save_figure, COLORS, LABELS, MARKERS, LINESTYLES, resolve_output_dir, load_csv

def plot_all(csv_paths: dict, output_dir: Optional[str] = None):
    apply_style()
    output_dir = str(resolve_output_dir(output_dir=output_dir, csv_paths=csv_paths))

    modes = ["no_opt", "cache_only", "predicate_aware_sharding", "hybrid"]
    sfs = sorted(csv_paths.keys())

    fig, ax = plt.subplots(figsize=(5.5, 3.8))

    import matplotlib.ticker as _mticker
    SIZE = {"no_opt": 9, "cache_only": 11, "predicate_aware_sharding": 8,
            "hybrid": 9}
    OPEN_FILL = {"cache_only", "predicate_aware_sharding"}
    for mode in modes:
        latencies = []
        for sf in sfs:
            df = load_csv(csv_paths[sf])
            sub = df[df["mode"] == mode]
            if "bandwidth_mbps" in df.columns and df["bandwidth_mbps"].notna().any():
                bw = float(df["bandwidth_mbps"].dropna().min())
                sub = sub[sub["bandwidth_mbps"] == bw]
            latencies.append(sub["e2e_latency_ms"].sum() / 1000.0 if len(sub) > 0 else 0)

        kw = dict(
            marker=MARKERS[mode], color=COLORS[mode],
            linestyle="none", label=LABELS[mode],
            markersize=SIZE.get(mode, 9), markeredgewidth=1.2,
            markeredgecolor=COLORS[mode],
        )
        if mode in OPEN_FILL:
            kw["markerfacecolor"] = "white"
        ax.plot(sfs, latencies, **kw)
        valid = [(s, l) for s, l in zip(sfs, latencies) if l > 0]
        if len(valid) >= 2:
            xs = np.log10([s for s, _ in valid])
            ys = np.log10([l for _, l in valid])
            slope, intercept = np.polyfit(xs, ys, 1)
            fit_x = np.array([min(sfs), max(sfs)])
            fit_y = 10 ** (intercept + slope * np.log10(fit_x))
            ax.plot(fit_x, fit_y, color=COLORS[mode], linestyle="-",
                    linewidth=1.5 if mode == "hybrid" else 1.0, alpha=0.7)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("TPC-H scale factor", fontsize=12)
    ax.set_ylabel("Total runtime (s)", fontsize=12)
    ax.tick_params(axis="both", which="major", labelsize=11)
    ax.set_xticks(sfs)
    ax.set_xticklabels([str(sf) for sf in sfs])
    ax.xaxis.set_minor_locator(_mticker.NullLocator())
    ax.yaxis.set_minor_locator(_mticker.NullLocator())
    ax.tick_params(axis="both", which="minor", length=0)
    ax.legend(fontsize=10, loc="lower center", bbox_to_anchor=(0.5, 1.02),
              ncol=4, frameon=True, framealpha=0.95, edgecolor="gray",
              handlelength=1.5, columnspacing=1.0, handletextpad=0.4,
              borderpad=0.3)
    fig.tight_layout()
    save_figure(fig, "exp9_scalability_latency", output_dir)

    plot_scalability_comparison(csv_paths, output_dir)

def plot_scalability_comparison(csv_paths: dict, output_dir: str):
    from benchmark.plots.plot_hybrid import BAR_COLORS
    apply_style()

    sfs = sorted(csv_paths.keys())
    bar_modes = ["cache_only", "predicate_aware_sharding", "hybrid"]

    runtime = {}
    for mode in bar_modes:
        vals = []
        for sf in sfs:
            df = load_csv(csv_paths[sf])
            sub = df[df["mode"] == mode]
            if "bandwidth_mbps" in df.columns and df["bandwidth_mbps"].notna().any():
                bw = float(df["bandwidth_mbps"].dropna().min())
                sub = sub[sub["bandwidth_mbps"] == bw]
            vals.append(sub["e2e_latency_ms"].sum() / 1000.0 if len(sub) > 0 else 0.0)
        runtime[mode] = vals

    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    n_sfs = len(sfs)
    n_modes = len(bar_modes)
    x = np.arange(n_sfs)
    width = 0.8 / n_modes

    for i, mode in enumerate(bar_modes):
        offset = (i - (n_modes - 1) / 2) * width
        ax.bar(
            x + offset, runtime[mode], width * 0.9,
            color=BAR_COLORS.get(mode, "#999999"),
            label=LABELS.get(mode, mode),
            alpha=0.9,
        )

    ax.set_xlabel("TPC-H Scale Factor")
    ax.set_ylabel("Runtime (sec)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(sf) for sf in sfs], fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    save_figure(fig, "exp9_scalability_comparison", output_dir)

if __name__ == "__main__":
    import sys
    paths = {}
    for arg in sys.argv[1:]:
        for sf in [1, 10, 100]:
            if f"sf{sf}" in arg:
                paths[sf] = arg
    if paths:
        plot_all(paths)
