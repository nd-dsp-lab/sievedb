from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmark.plots.style import (
    COLORS, LABELS, LINESTYLES, MARKERS, apply_style, save_figure, resolve_output_dir,
    load_csv,
)

MODES: List[str] = ["no_opt", "cache_only", "predicate_aware_sharding", "hybrid"]

def _unique_fracs(df: pd.DataFrame) -> List[float]:
    return sorted(float(x) for x in df["cache_fraction"].unique())

def _mode_mean(df: pd.DataFrame, mode: str, col: str) -> pd.DataFrame:
    return (
        df[df["mode"] == mode]
        .groupby("cache_fraction")[col]
        .mean()
        .reset_index()
        .rename(columns={col: "value"})
        .sort_values("cache_fraction")
    )

def plot_latency_vs_cache_size(df: pd.DataFrame, output_dir: str):
    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    present_modes = [m for m in MODES if m in df["mode"].unique()]
    for mode in present_modes:
        sub = _mode_mean(df, mode, "e2e_latency_ms")
        if sub.empty:
            continue
        ax.plot(
            sub["cache_fraction"] * 100,
            sub["value"],
            marker=MARKERS.get(mode, "o"),
            color=COLORS.get(mode, None),
            linestyle=LINESTYLES.get(mode, "-"),
            label=LABELS.get(mode, mode),
            linewidth=2.0 if mode == "hybrid" else 1.3,
            markersize=6 if mode == "hybrid" else 4,
        )

    fracs = _unique_fracs(df)
    ax.set_xlabel("Cache Size (% of Dataset)")
    ax.set_ylabel("Avg Query Latency (ms)")
    ax.set_xlim(-1, max(fracs) * 100 + 2 if fracs else 10)
    ax.legend(fontsize=8, loc="best")
    save_figure(fig, "exp4_hybrid_latency", output_dir)

def plot_bytes_transferred(df: pd.DataFrame, output_dir: str):
    fig, ax = plt.subplots(figsize=(3.5, 2.5))

    present_modes = [m for m in MODES if m in df["mode"].unique()]
    for mode in present_modes:
        sub = _mode_mean(df, mode, "bytes_transferred")
        if sub.empty:
            continue
        sub["mb"] = sub["value"] / (1024 * 1024)
        ax.plot(
            sub["cache_fraction"] * 100,
            sub["mb"],
            marker=MARKERS.get(mode, "o"),
            color=COLORS.get(mode, None),
            linestyle=LINESTYLES.get(mode, "-"),
            label=LABELS.get(mode, mode),
        )

    ax.set_xlabel("Cache Size (% of Dataset)")
    ax.set_ylabel("Avg Bytes Transferred (MB)")
    ax.legend(fontsize=8, loc="best")
    save_figure(fig, "exp4_bytes_transferred", output_dir)

def plot_latency_breakdown(df: pd.DataFrame, output_dir: str):
    fracs = _unique_fracs(df)
    if not fracs:
        return

    non_zero = [f for f in fracs if f > 0]
    target = non_zero[len(non_zero) // 2] if non_zero else fracs[0]

    present_modes = [m for m in MODES if m in df["mode"].unique()]
    cols = [
        "z3_check_time_ms",
        "dag_traversal_time_ms",
        "ipfs_fetch_time_ms",
        "duckdb_exec_time_ms",
    ]
    labels = ["Z3 Check", "DAG Traversal", "IPFS Fetch", "DuckDB Exec"]
    colors = ["#9467bd", "#ffcc00", "#1f77b4", "#2ca02c"]

    fig, ax = plt.subplots(figsize=(3.8, 2.6))
    x = np.arange(len(present_modes))
    width = 0.6
    bottoms = np.zeros(len(present_modes))

    for col, lbl, clr in zip(cols, labels, colors):
        values = []
        for mode in present_modes:
            sub = df[(df["mode"] == mode) & (df["cache_fraction"] == target)]
            values.append(sub[col].mean() if len(sub) > 0 else 0.0)
        ax.bar(x, values, width, bottom=bottoms, label=lbl, color=clr, alpha=0.9)
        bottoms += np.array(values)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [LABELS.get(m, m).split("(")[0].strip() for m in present_modes],
        fontsize=8, rotation=15, ha="right",
    )
    ax.set_ylabel("Latency (ms)")
    ax.set_title(f"Breakdown @ {int(target * 100)}% cache", fontsize=9)
    ax.legend(fontsize=7, loc="best")
    save_figure(fig, "exp4_latency_breakdown", output_dir)

def plot_cache_disposition(df: pd.DataFrame, output_dir: str):
    fracs = _unique_fracs(df)
    if not fracs:
        return
    non_zero = [f for f in fracs if f > 0]
    target = non_zero[len(non_zero) // 2] if non_zero else fracs[0]

    present_modes = [m for m in MODES if m in df["mode"].unique()]
    dispositions = ["full_hit", "partial_hit", "miss", "disabled"]
    disp_colors = ["#2ca02c", "#ffbb33", "#d62728", "#999999"]

    fig, ax = plt.subplots(figsize=(3.8, 2.6))
    x = np.arange(len(present_modes))
    width = 0.6
    bottoms = np.zeros(len(present_modes))

    for disp, clr in zip(dispositions, disp_colors):
        fractions = []
        for mode in present_modes:
            sub = df[(df["mode"] == mode) & (df["cache_fraction"] == target)]
            if sub.empty:
                fractions.append(0.0)
                continue
            fractions.append(
                (sub["cache_disposition"] == disp).mean()
            )
        ax.bar(x, fractions, width, bottom=bottoms,
               label=disp, color=clr, alpha=0.9)
        bottoms += np.array(fractions)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [LABELS.get(m, m).split("(")[0].strip() for m in present_modes],
        fontsize=8, rotation=15, ha="right",
    )
    ax.set_ylabel("Fraction of Queries")
    ax.set_ylim(0, 1.0)
    ax.set_title(f"Disposition @ {int(target * 100)}% cache", fontsize=9)
    ax.legend(fontsize=7, loc="best", ncol=2)
    save_figure(fig, "exp4_cache_disposition", output_dir)

BAR_MODES: List[str] = ["no_opt", "cache_only", "predicate_aware_sharding", "hybrid"]
BAR_COLORS = {
    "no_opt": "#666666",
    "cache_only": "#9467bd",
    "predicate_aware_sharding": "#ff7f0e",
    "hybrid": "#8c564b",
}

def _bw_label(mbps: float) -> str:
    return f"{int(mbps)}"

def plot_bandwidth_comparison(df: pd.DataFrame, output_dir: str):
    bandwidths = sorted(df["bandwidth_mbps"].unique())
    present_modes = [m for m in BAR_MODES if m in df["mode"].unique()]
    if not present_modes or not bandwidths:
        return

    runtime = (
        df.groupby(["bandwidth_mbps", "mode"])["e2e_latency_ms"]
        .sum()
        .reset_index()
    )
    runtime["runtime_sec"] = runtime["e2e_latency_ms"] / 1000.0

    fig, ax1 = plt.subplots(figsize=(4.5, 3.0))

    n_bw = len(bandwidths)
    n_modes = len(present_modes)
    x = np.arange(n_bw)
    width = 0.8 / n_modes

    for i, mode in enumerate(present_modes):
        vals = []
        for bw in bandwidths:
            row = runtime[
                (runtime["bandwidth_mbps"] == bw) & (runtime["mode"] == mode)
            ]
            vals.append(row["runtime_sec"].values[0] if len(row) else 0.0)
        offset = (i - (n_modes - 1) / 2) * width
        ax1.bar(
            x + offset, vals, width * 0.9,
            color=BAR_COLORS.get(mode, "#999999"),
            label=LABELS.get(mode, mode),
            alpha=0.9,
        )

    ax1.set_xlabel("Network bandwidth (Mbps)", fontsize=12)
    ax1.set_ylabel("Runtime (sec)", fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels([_bw_label(bw) for bw in bandwidths], fontsize=11)
    ax1.tick_params(axis="y", labelsize=11)
    ax1.set_yscale("log")
    import matplotlib.ticker as _mticker
    ax1.yaxis.set_minor_locator(_mticker.NullLocator())
    ax1.tick_params(axis="y", which="minor", length=0)
    ax1.legend(fontsize=11, loc="upper right", handlelength=1.8,
               labelspacing=0.3, borderpad=0.4)
    save_figure(fig, "exp4_bandwidth_comparison", output_dir)

def plot_all(csv_path: str, output_dir: Optional[str] = None):
    apply_style()
    output_dir = str(resolve_output_dir(output_dir=output_dir, csv_path=csv_path))
    df = load_csv(csv_path)
    if df.empty:
        return
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    plot_bandwidth_comparison(df, output_dir)

def plot_runtime_vs_bandwidth(df: pd.DataFrame, output_dir: str):
    bandwidths = sorted(df["bandwidth_mbps"].unique())
    if not bandwidths:
        return

    has_reps = "rep" in df.columns and df["rep"].nunique() > 1
    if has_reps:
        per_rep = (
            df.groupby(["bandwidth_mbps", "mode", "rep"])["e2e_latency_ms"]
              .sum().reset_index()
        )
        per_rep["runtime_sec"] = per_rep["e2e_latency_ms"] / 1000.0
        agg = per_rep.groupby(["bandwidth_mbps", "mode"])["runtime_sec"].agg(
            ["mean", "std"]).reset_index()
    else:
        per_cell = (
            df.groupby(["bandwidth_mbps", "mode"])["e2e_latency_ms"]
              .sum().reset_index()
        )
        per_cell["runtime_sec"] = per_cell["e2e_latency_ms"] / 1000.0
        agg = per_cell.assign(mean=per_cell["runtime_sec"], std=0.0)

    fig, ax = plt.subplots()
    for mode in MODES:
        sub = agg[agg["mode"] == mode].sort_values("bandwidth_mbps")
        if sub.empty:
            continue
        xs = sub["bandwidth_mbps"].values
        ys = sub["mean"].values
        es = sub["std"].fillna(0).values
        ax.errorbar(
            xs, ys, yerr=es,
            marker=MARKERS.get(mode, "o"),
            color=COLORS.get(mode, "#999"),
            linestyle=LINESTYLES.get(mode, "-"),
            label=LABELS.get(mode, mode),
            linewidth=2.0 if mode == "hybrid" else 1.5,
            capsize=3, elinewidth=1.0,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Network bandwidth (Mbps)", fontsize=14)
    ax.set_ylabel("Total runtime (s, mean ± std)" if has_reps else "Total runtime (s)",
                  fontsize=14)
    ax.set_xticks(bandwidths)
    def _fmt(b):
        b = int(b)
        return f"{b // 1000}k" if b >= 1000 else str(b)
    ax.set_xticklabels([_fmt(b) for b in bandwidths])
    ax.tick_params(axis="both", which="major", labelsize=12)
    ax.minorticks_off()
    ax.legend(fontsize=11)
    fig.tight_layout()
    save_figure(fig, "exp4_runtime_vs_bandwidth", output_dir)

def plot_cache_fraction_comparison(df: pd.DataFrame, output_dir: str):
    fractions = sorted(df["cache_fraction"].unique())
    present_modes = [
        m for m in BAR_MODES
        if m in df["mode"].unique() and m != "no_opt"
    ]
    if not present_modes or not fractions:
        return

    runtime = (
        df.groupby(["cache_fraction", "mode"])["e2e_latency_ms"]
        .sum()
        .reset_index()
    )
    runtime["runtime_sec"] = runtime["e2e_latency_ms"] / 1000.0

    fig, ax1 = plt.subplots(figsize=(4.5, 3.0))
    n_frac = len(fractions)
    n_modes = len(present_modes)
    x = np.arange(n_frac)
    width = 0.8 / n_modes

    for i, mode in enumerate(present_modes):
        vals = []
        for frac in fractions:
            row = runtime[
                (runtime["cache_fraction"] == frac) & (runtime["mode"] == mode)
            ]
            vals.append(row["runtime_sec"].values[0] if len(row) else 0.0)
        offset = (i - (n_modes - 1) / 2) * width
        ax1.bar(
            x + offset, vals, width * 0.9,
            color=BAR_COLORS.get(mode, "#999999"),
            label=LABELS.get(mode, mode),
            alpha=0.9,
        )

    ax1.set_xlabel("Cache fraction (of total dataset)")
    ax1.set_ylabel("Runtime (sec)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{f:g}" for f in fractions], fontsize=8)
    ax1.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    save_figure(fig, "exp10_cache_fraction_comparison", output_dir)

def plot_runtime_vs_cache_fraction(df: pd.DataFrame, output_dir: str):
    fractions = sorted(df["cache_fraction"].unique())
    if not fractions:
        return
    runtime = (
        df.groupby(["cache_fraction", "mode"])["e2e_latency_ms"]
        .sum()
        .reset_index()
    )
    runtime["runtime_sec"] = runtime["e2e_latency_ms"] / 1000.0

    fig, ax = plt.subplots()
    for mode in MODES:
        sub = runtime[runtime["mode"] == mode].sort_values("cache_fraction")
        if sub.empty:
            continue
        ax.plot(
            sub["cache_fraction"], sub["runtime_sec"],
            marker=MARKERS.get(mode, "o"),
            color=COLORS.get(mode, "#999"),
            linestyle=LINESTYLES.get(mode, "-"),
            label=LABELS.get(mode, mode),
            linewidth=2.0 if mode == "hybrid" else 1.5,
        )
    ax.set_xlabel("Cache fraction (of total dataset)")
    ax.set_ylabel("Total runtime (s)")
    ax.set_xticks(fractions)
    ax.set_xticklabels([f"{f:g}" for f in fractions])
    ax.legend(fontsize=8)
    save_figure(fig, "exp10_runtime_vs_cache_fraction", output_dir)

def plot_bandwidth_all(csv_path: str, output_dir: Optional[str] = None):
    apply_style()
    output_dir = str(resolve_output_dir(output_dir=output_dir, csv_path=csv_path))
    df = load_csv(csv_path)
    if df.empty:
        return
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    plot_bandwidth_comparison(df, output_dir)

if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else \
        "benchmark/results/latest/exp4_hybrid_sf1.csv"
    plot_all(path)
