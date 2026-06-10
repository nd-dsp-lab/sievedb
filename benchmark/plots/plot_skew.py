from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmark.plots.style import (
    COLORS, LABELS, LINESTYLES, MARKERS, apply_style, save_figure, resolve_output_dir,
    load_csv,
)

MODES: List[str] = ["no_opt", "cache_only", "predicate_aware_sharding", "hybrid"]

def _alphas(df: pd.DataFrame) -> List[float]:
    return sorted(float(x) for x in df["zipf_alpha"].unique())

def _mode_mean(df: pd.DataFrame, mode: str, col: str) -> pd.DataFrame:
    return (
        df[df["mode"] == mode]
        .groupby("zipf_alpha")[col]
        .mean()
        .reset_index()
        .rename(columns={col: "value"})
        .sort_values("zipf_alpha")
    )

def plot_latency_vs_skew(df: pd.DataFrame, output_dir: str):
    apply_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    present_modes = [m for m in MODES if m in df["mode"].unique()]
    for mode in present_modes:
        sub = _mode_mean(df, mode, "e2e_latency_ms")
        if sub.empty:
            continue
        ax.plot(
            sub["zipf_alpha"],
            sub["value"],
            marker=MARKERS.get(mode, "o"),
            color=COLORS.get(mode, None),
            linestyle=LINESTYLES.get(mode, "-"),
            label=LABELS.get(mode, mode),
            linewidth=2.0 if mode == "hybrid" else 1.3,
            markersize=6 if mode == "hybrid" else 4,
        )

    alphas = _alphas(df)
    ax.set_yticks([0, 500, 1000, 1500, 2000])
    ax.set_ylim(0, 2200)
    ax.set_xlabel("Zipf skew factor (α)")
    ax.set_ylabel("Avg query latency (ms)")
    ax.set_xticks(alphas)
    ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.87))
    save_figure(fig, "exp5_skew_latency", output_dir)

def plot_hit_rate_vs_skew(df: pd.DataFrame, output_dir: str):
    apply_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    cache_modes = [m for m in ["cache_only", "hybrid"] if m in df["mode"].unique()]
    for mode in cache_modes:
        sub = df[df["mode"] == mode].copy()
        hit_dispositions = {"exact_hit", "containment_hit", "full_hit", "partial_hit"}
        sub["is_hit"] = sub["cache_disposition"].isin(hit_dispositions).astype(float)
        hit_rate = (
            sub.groupby("zipf_alpha")["is_hit"]
            .mean()
            .reset_index()
            .sort_values("zipf_alpha")
        )
        ax.plot(
            hit_rate["zipf_alpha"],
            hit_rate["is_hit"] * 100,
            marker=MARKERS.get(mode, "o"),
            color=COLORS.get(mode, None),
            linestyle=LINESTYLES.get(mode, "-"),
            label=LABELS.get(mode, mode),
            linewidth=2.0 if mode == "hybrid" else 1.3,
            markersize=6 if mode == "hybrid" else 4,
        )

    alphas = _alphas(df)
    ax.set_xlabel("Zipf Skew Factor (α)")
    ax.set_ylabel("Cache Hit Rate (%)")
    ax.set_xticks(alphas)
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8, loc="upper left")
    save_figure(fig, "exp5_skew_hit_rate", output_dir)

def plot_bytes_vs_skew(df: pd.DataFrame, output_dir: str):
    apply_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.8))

    present_modes = [m for m in MODES if m in df["mode"].unique()]
    for mode in present_modes:
        sub = _mode_mean(df, mode, "bytes_transferred")
        if sub.empty:
            continue
        ax.plot(
            sub["zipf_alpha"],
            sub["value"] / (1024 * 1024),
            marker=MARKERS.get(mode, "o"),
            color=COLORS.get(mode, None),
            linestyle=LINESTYLES.get(mode, "-"),
            label=LABELS.get(mode, mode),
            linewidth=2.0 if mode == "hybrid" else 1.3,
            markersize=6 if mode == "hybrid" else 4,
        )

    alphas = _alphas(df)
    ax.set_xlabel("Zipf Skew Factor (α)")
    ax.set_ylabel("Avg Bytes Transferred (MB)")
    ax.set_xticks(alphas)
    ax.legend(fontsize=8, loc="upper right")
    save_figure(fig, "exp5_skew_bytes", output_dir)

def plot_latency_breakdown(df: pd.DataFrame, output_dir: str):
    apply_style()

    alphas = _alphas(df)
    target_alpha = 1.5 if 1.5 in alphas else alphas[len(alphas) // 2]
    sub = df[df["zipf_alpha"] == target_alpha]

    components = [
        ("dag_traversal_time_ms", "DAG Traversal", "#aec7e8"),
        ("ipfs_fetch_time_ms",    "IPFS Fetch",    "#1f77b4"),
        ("decrypt_time_ms",       "Decrypt",       "#ffbb78"),
        ("duckdb_exec_time_ms",   "DuckDB Exec",   "#2ca02c"),
        ("z3_check_time_ms",      "Z3 Check",      "#9467bd"),
    ]

    present_modes = [m for m in MODES if m in sub["mode"].unique()]
    x = np.arange(len(present_modes))
    width = 0.55

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    bottoms = np.zeros(len(present_modes))

    for col, label, color in components:
        if col not in sub.columns:
            continue
        vals = np.array([
            sub[sub["mode"] == m][col].mean() if m in sub["mode"].unique() else 0.0
            for m in present_modes
        ])
        ax.bar(x, vals, width, bottom=bottoms, label=label, color=color)
        bottoms += vals

    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(m, m) for m in present_modes], rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("Avg Latency (ms)")
    ax.set_title(f"α = {target_alpha}", fontsize=9)
    ax.legend(fontsize=7, loc="upper right", ncol=1)
    save_figure(fig, "exp5_skew_breakdown", output_dir)

BAR_COLORS = {
    "no_opt":       "#666666",
    "cache_only":   "#9467bd",
    "predicate_aware_sharding":"#ff7f0e",
    "hybrid":       "#8c564b",
}
BAR_LABELS = LABELS

def plot_runtime_vs_skew(df: pd.DataFrame, output_dir: str):
    apply_style()
    alphas = _alphas(df)
    present_modes = [m for m in MODES if m in df["mode"].unique()]

    has_rep = "rep" in df.columns and df["rep"].nunique() > 1
    group_cols = ["zipf_alpha", "mode"] + (["rep"] if has_rep else [])
    per_rep_total = (
        df.groupby(group_cols)["e2e_latency_ms"].sum().reset_index()
    )
    per_rep_total["runtime_sec"] = per_rep_total["e2e_latency_ms"] / 1000.0
    if has_rep:
        agg = per_rep_total.groupby(["zipf_alpha", "mode"])["runtime_sec"].agg(
            ["mean", "std"]).reset_index()
        runtime = agg.rename(columns={"mean": "runtime_sec", "std": "runtime_std"})
    else:
        runtime = per_rep_total
        runtime["runtime_std"] = 0.0

    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    n_alpha = len(alphas)
    bar_modes = [m for m in present_modes if m != "no_opt"]
    n_modes = len(bar_modes)
    x = np.arange(n_alpha)
    width = 0.8 / max(n_modes, 1)

    for i, mode in enumerate(bar_modes):
        vals, errs = [], []
        for alpha in alphas:
            row = runtime[(runtime["zipf_alpha"] == alpha) & (runtime["mode"] == mode)]
            vals.append(row["runtime_sec"].values[0] if len(row) else 0.0)
            errs.append(row["runtime_std"].values[0] if len(row) else 0.0)
        offset = (i - (n_modes - 1) / 2) * width
        ax.bar(x + offset, vals, width * 0.9,
               yerr=errs if has_rep else None, capsize=2.5,
               error_kw={"elinewidth": 0.8, "ecolor": "#333333"},
               color=BAR_COLORS.get(mode, "#999999"),
               label=BAR_LABELS.get(mode, mode), alpha=0.9)

    if "no_opt" in present_modes:
        no_opt_med = runtime[runtime["mode"] == "no_opt"]["runtime_sec"].median()
        ax.axhline(no_opt_med, color=BAR_COLORS.get("no_opt", "#666666"),
                   linestyle="--", linewidth=1.0, alpha=0.7,
                   label=BAR_LABELS.get("no_opt", "no_opt"))

    ax.set_xlabel("Zipf skew factor (α)", fontsize=12)
    ax.set_ylabel("Runtime (sec)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([str(a) for a in alphas], fontsize=11)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_yticks([0, 200, 400, 600, 800])
    ax.minorticks_off()
    ax.tick_params(axis="y", which="minor", length=0)
    ax.legend(fontsize=11, loc="center right", handlelength=1.8,
              labelspacing=0.3, borderpad=0.4)
    plt.tight_layout()
    save_figure(fig, "exp5_skew_runtime", output_dir)

def plot_all(csv_path: str, fig_dir: str | None = None):
    apply_style()
    df = load_csv(csv_path)
    output_dir = str(resolve_output_dir(fig_dir, csv_path))

    plot_runtime_vs_skew(df, output_dir)
