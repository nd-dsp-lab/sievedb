import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from typing import Optional
from benchmark.plots.style import (
    apply_style, save_figure, COLORS, LABELS, MARKERS, LINESTYLES,
    resolve_output_dir, load_csv,
)

def plot_all(csv_path: str, output_dir: Optional[str] = None):
    return

def plot_combined(csv_paths: dict, output_dir: Optional[str] = None):
    apply_style()
    output_dir = str(resolve_output_dir(output_dir=output_dir, csv_paths=csv_paths))

    DATASET_LABEL   = {"tpch": "TPC-H", "ssb": "SSB"}
    DATASET_MARKER  = {"tpch": "o",      "ssb": "s"}
    DATASET_HATCH   = {"tpch": "",       "ssb": "///"}

    dataset_order = [ds for ds in ["tpch", "ssb"] if ds in csv_paths]
    frames = {ds: load_csv(csv_paths[ds]) for ds in dataset_order}
    modes  = ["no_opt", "predicate_aware_sharding"]

    breakdown_cols   = ["dag_traversal_time_ms", "duckdb_exec_time_ms", "decrypt_time_ms", "ipfs_fetch_time_ms"]
    breakdown_labels = ["DAG Traversal", "DuckDB Exec", "Decryption", "IPFS Fetch"]
    breakdown_colors = ["#F0E442", "#E69F00", "#CC79A7", "#0072B2"]

    DATASET_COLOR = {"tpch": "#E69F00", "ssb": "#0072B2"}
    MODE_LS       = {"no_opt": (0, (5, 2)), "predicate_aware_sharding": "solid"}
    MODE_MARKER   = {"no_opt": "D",         "predicate_aware_sharding": "o"}

    fig, ax = plt.subplots(figsize=(3.5, 2.6))

    stats = {}
    for ds in dataset_order:
        df = frames[ds]
        for mode in modes:
            sub = (df[df["mode"] == mode]
                   .groupby("selectivity")
                   .agg(median=("e2e_latency_ms", "median"),
                        std=("e2e_latency_ms", "std"),
                        n=("e2e_latency_ms", "count"))
                   .reset_index()
                   .sort_values("selectivity"))
            sub["sem"] = sub["std"].fillna(0) / np.sqrt(sub["n"].clip(lower=1))
            ax.errorbar(
                sub["selectivity"], sub["median"],
                yerr=1.96 * sub["sem"],
                color=DATASET_COLOR[ds],
                linestyle=MODE_LS[mode],
                marker=MODE_MARKER[mode],
                markersize=4.8,
                markeredgewidth=1.1,
                markeredgecolor=DATASET_COLOR[ds],
                markerfacecolor=DATASET_COLOR[ds] if mode == "predicate_aware_sharding" else "white",
                linewidth=1.6,
                elinewidth=0.8,
                capsize=2.2,
                capthick=0.8,
                label=f"{DATASET_LABEL[ds]} \u2013 {LABELS[mode]}",
                zorder=3,
            )
            stats[(ds, mode)] = sub

    ax.set_xlabel("Fraction of rows selected", fontsize=9)
    ax.set_ylabel("Query latency (ms)", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(0.008, 1.4)
    sel_ticks = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
    ax.set_xticks(sel_ticks)
    ax.set_xticklabels([f"{s:g}" if s < 1 else "1.0" for s in sel_ticks])
    all_medians = [s["median"].max() for s in stats.values() if not s.empty]
    y_max = max(all_medians) if all_medians else 1e4
    y_top = 10 ** np.ceil(np.log10(y_max * 1.3))
    ax.set_yscale("log")
    ax.set_ylim(500, y_top)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(
        lambda v, _: f"{int(v/1000)}k" if v >= 1000 else str(int(v))
    ))
    ax.tick_params(axis="both", labelsize=8)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", visible=True, linestyle="--", linewidth=0.4, alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        fontsize=7.5, ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        handlelength=1.8,
        handletextpad=0.4,
        columnspacing=0.8,
        borderpad=0.3,
    )
    fig.tight_layout()
    fig.subplots_adjust(top=0.84)
    save_figure(fig, "exp1_combined_latency_selectivity", output_dir)

    ref_df = frames[dataset_order[0]]
    sel_labels = sorted(ref_df["selectivity"].unique())
    x = np.arange(len(sel_labels))
    n_bars = len(dataset_order)
    width  = 0.8 / n_bars

    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    DS_COLOR = {"tpch": "#e69500", "ssb": "#1f77b4"}
    pas_at_min = {}
    no_opt_baseline = {}
    per_ds = {}
    for bar_idx, ds in enumerate(dataset_order):
        df = frames[ds]
        sub = (df[df["mode"] == "predicate_aware_sharding"]
               .groupby("selectivity")
               .agg(bytes_transferred=("bytes_transferred", "median"))
               .reset_index()
               .set_index("selectivity")
               .reindex(sel_labels)
               .reset_index())
        mb = sub["bytes_transferred"] / (1024 * 1024)
        offset = (bar_idx - n_bars / 2 + 0.5) * width
        bars = ax.bar(x + offset, mb, width,
               color=DS_COLOR[ds], edgecolor="black", linewidth=0.5,
               alpha=0.9, label=f"{DATASET_LABEL[ds]} (Predicate-aware sharding)")
        pas_at_min[ds] = float(mb.iloc[0])
        no_opt = df[df["mode"] == "no_opt"]["bytes_transferred"].median() / (1024 * 1024)
        no_opt_baseline[ds] = no_opt
        ax.axhline(no_opt, color=DS_COLOR[ds], linestyle="--", linewidth=1.0,
                   alpha=0.7, label=f"{DATASET_LABEL[ds]} (No optimization)")
        per_ds[ds] = {"bars": bars, "mb": list(mb), "no_opt": no_opt}

    y_bottom = 50
    for sel_idx in range(len(sel_labels)):
        for ds in dataset_order:
            bar_obj = per_ds[ds]["bars"][sel_idx]
            mb_val = per_ds[ds]["mb"][sel_idx]
            if mb_val <= y_bottom:
                continue
            center_y = (y_bottom * mb_val) ** 0.5
            pruning = max(0.0, 1.0 - mb_val / max(per_ds[ds]["no_opt"], 1e-9))
            ax.text(bar_obj.get_x() + bar_obj.get_width() / 2,
                    center_y, f"{pruning*100:.0f}%",
                    ha="center", va="center", fontsize=7,
                    color="white", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in sel_labels], fontsize=11)
    ax.set_xlabel("Fraction of rows selected", fontsize=12)
    ax.set_ylabel("Data transferred (MB)", fontsize=12)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_yscale("log")
    top_baseline = max(no_opt_baseline.values()) if no_opt_baseline else 1.0
    ax.set_ylim(bottom=50, top=top_baseline * 1.15)
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.tick_params(axis="y", which="minor", length=0)
    ax.legend(fontsize=9, ncol=2, loc="lower center",
              bbox_to_anchor=(0.5, 1.02),
              frameon=True, framealpha=0.95, edgecolor="gray",
              handlelength=1.8, columnspacing=1.0,
              labelspacing=0.3, borderpad=0.4)
    fig.tight_layout()
    save_figure(fig, "exp1_combined_network_transfer", output_dir)

    from matplotlib.patches import Patch

    DATASET_LABEL_ROW = {"tpch": "TPC-H", "ssb": "SSB"}
    MODE_COL_TITLE    = {"no_opt": "No optimization", "predicate_aware_sharding": "Predicate-aware sharding"}

    n_comp = len(breakdown_cols)
    n_rows = len(dataset_order)
    n_cols = len(modes)

    global_max = 0.0
    for ds in dataset_order:
        df_ds = frames[ds]
        for mode in modes:
            sub = (df_ds[df_ds["mode"] == mode]
                   .groupby("selectivity")[breakdown_cols].median())
            global_max = max(global_max,
                             float(sub.max().max()),
                             float(sub.sum(axis=1).max()))
    y_top = 10 ** np.ceil(np.log10(global_max * 1.3))

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(7.0, 1.9 * n_rows + 0.4),
        sharey=True,
        sharex=True,
    )
    if n_rows == 1:
        axes = [axes]

    for r_idx, ds in enumerate(dataset_order):
        df_ds = frames[ds]
        sel_vals = sorted(df_ds["selectivity"].unique())
        n_sel = len(sel_vals)
        bar_w = 0.72 / n_comp
        group_x = np.arange(n_sel)

        for c_idx, mode in enumerate(modes):
            ax = axes[r_idx][c_idx]
            sub = (df_ds[df_ds["mode"] == mode]
                   .groupby("selectivity")[breakdown_cols].median()
                   .reindex(sel_vals))

            for i, (col, color, lbl) in enumerate(zip(breakdown_cols, breakdown_colors, breakdown_labels)):
                vals = sub[col].values.clip(min=0.5)
                offsets = group_x + (i - n_comp / 2 + 0.5) * bar_w
                ax.bar(offsets, vals, bar_w * 0.92,
                       color=color, alpha=0.9,
                       edgecolor="white", linewidth=0.3,
                       label=lbl, zorder=3)

            totals = sub[breakdown_cols].sum(axis=1).values
            ax.plot(group_x, totals,
                    color="#888888", marker="D", markersize=3.2,
                    linewidth=0.9, linestyle=":", zorder=4,
                    label="Total (sum)" if (r_idx == 0 and c_idx == 0) else None)

            ax.set_yscale("log")
            ax.set_xticks(group_x)
            ax.set_xticklabels([f"{s:g}" for s in sel_vals], fontsize=11)
            ax.tick_params(axis="y", labelsize=11)
            ax.set_ylim(1, y_top)
            ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=6))
            ax.yaxis.set_major_formatter(
                plt.FuncFormatter(lambda v, _:
                    (f"{int(v/1000)}k" if v >= 1000 else
                     (f"{int(v)}" if v >= 1 else "")))
            )
            ax.yaxis.set_minor_locator(mticker.NullLocator())
            ax.tick_params(axis="y", which="minor", length=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", which="major", linestyle="--",
                    linewidth=0.4, alpha=0.5, zorder=0)
            ax.grid(axis="x", visible=False)
            ax.set_xlim(-0.5, n_sel - 0.5)

            if r_idx == 0:
                ax.set_title(MODE_COL_TITLE[mode], fontsize=12, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(f"{DATASET_LABEL_ROW[ds]}\nQuery latency (ms)", fontsize=12)
            if r_idx == n_rows - 1:
                ax.set_xlabel("Fraction of rows selected", fontsize=12)

    legend_handles = [
        Patch(facecolor=color, alpha=0.9, label=lbl)
        for color, lbl in zip(breakdown_colors, breakdown_labels)
    ]
    from matplotlib.lines import Line2D
    legend_handles.append(Line2D([0], [0], color="#888888", marker="D",
                                 markersize=3.5, linewidth=0.9,
                                 linestyle=":", label="Total"))
    fig.legend(
        handles=legend_handles,
        fontsize=11, ncol=len(legend_handles),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.03),
        frameon=False,
        handlelength=1.8,
        handletextpad=0.5,
        columnspacing=1.0,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save_figure(fig, "exp1_combined_latency_breakdown", output_dir)

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for ds in dataset_order:
        df = frames[ds]
        sub = (df[df["mode"] == "predicate_aware_sharding"]
               .groupby("selectivity")
               .agg(median=("pruning_ratio", "median"),
                    std=("pruning_ratio", "std"),
                    n=("pruning_ratio", "count"))
               .reset_index().sort_values("selectivity"))
        sub["sem"] = sub["std"].fillna(0) / np.sqrt(sub["n"].clip(lower=1))
        ax.errorbar(
            sub["selectivity"], sub["median"],
            yerr=1.96 * sub["sem"],
            color=DATASET_COLOR[ds],
            linestyle="solid",
            marker=DATASET_MARKER[ds],
            markersize=4.8, markeredgewidth=1.1,
            markeredgecolor=DATASET_COLOR[ds],
            markerfacecolor=DATASET_COLOR[ds],
            linewidth=1.6, elinewidth=0.8, capsize=2.2, capthick=0.8,
            label=DATASET_LABEL[ds], zorder=3,
        )
    ax.set_xlabel("Fraction of rows selected", fontsize=9)
    ax.set_ylabel("Pruning ratio", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(0.008, 1.4)
    ax.set_ylim(-0.02, 1.0)
    sel_ticks = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
    ax.set_xticks(sel_ticks)
    ax.set_xticklabels([f"{s:g}" if s < 1 else "1.0" for s in sel_ticks])
    ax.tick_params(axis="both", labelsize=8)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.45, zorder=0)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    save_figure(fig, "exp1_combined_pruning_ratio", output_dir)

if __name__ == "__main__":
    import sys
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "benchmark/results/exp1_pushdown_sf1.csv"
    plot_all(csv_path)
