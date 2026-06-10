import os
from typing import Dict, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from benchmark.plots.style import (
    COLORS, LABELS, LINESTYLES, MARKERS,
    apply_style, resolve_output_dir, save_figure, load_csv,
)

def _agg_by_sel(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    sub = df[df["mode"] == mode].groupby("selectivity").agg(
        latency=("e2e_latency_ms", "median"),
        latency_p95=("e2e_latency_ms", lambda x: np.percentile(x, 95)),
        bytes=("bytes_transferred", "median"),
        shards_fetched=("shards_fetched", "median"),
        shards_total=("shards_total", "median"),
        dag=("dag_traversal_time_ms", "median"),
        ipfs=("ipfs_fetch_time_ms", "median"),
        duck=("duckdb_exec_time_ms", "median"),
        decrypt=("decrypt_time_ms", "median"),
    ).reset_index()
    return sub.sort_values("selectivity")

def plot_all(csv_path: str, output_dir: Optional[str] = None):
    apply_style()
    df = load_csv(csv_path)
    output_dir = str(resolve_output_dir(output_dir=output_dir, csv_path=csv_path))

    pairs = sorted(df["pair_name"].dropna().unique()) if "pair_name" in df.columns else ["all"]

    n = len(pairs)
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 2.5), sharey=True)
    if n == 1:
        axes = [axes]
    for ax, pair in zip(axes, pairs):
        sub_df = df[df["pair_name"] == pair] if "pair_name" in df.columns else df
        for mode in ("no_opt", "predicate_aware_sharding"):
            agg = _agg_by_sel(sub_df, mode)
            if agg.empty:
                continue
            ax.plot(
                agg["selectivity"], agg["latency"],
                marker=MARKERS[mode], color=COLORS[mode],
                linestyle=LINESTYLES[mode], label=LABELS[mode],
            )
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_title(pair.replace("_", " x "))
        ax.set_xlabel("Per-table fraction selected")
    axes[0].set_ylabel("Query latency (ms)")
    axes[-1].legend(loc="best")
    fig.tight_layout()
    save_figure(fig, "exp7_multitable_latency", output_dir)

    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for mode in ("no_opt", "predicate_aware_sharding"):
        agg = df[df["mode"] == mode].groupby("selectivity").agg(
            mb=("bytes_transferred", lambda x: x.median() / (1024 * 1024)),
        ).reset_index().sort_values("selectivity")
        if agg.empty:
            continue
        ax.plot(
            agg["selectivity"], agg["mb"],
            marker=MARKERS[mode], color=COLORS[mode],
            linestyle=LINESTYLES[mode], label=LABELS[mode],
        )
    ax.set_xscale("log")
    ax.set_xlabel("Per-table fraction selected")
    ax.set_ylabel("Data transferred (MB)")
    ax.legend()
    save_figure(fig, "exp7_multitable_bytes", output_dir)

    target_sel = 0.10
    if target_sel in df["selectivity"].unique():
        fig, ax = plt.subplots(figsize=(3.5, 2.5))
        modes = ["no_opt", "predicate_aware_sharding"]
        components = [
            ("dag_traversal_time_ms",  "DAG traversal", "#fee08b"),
            ("ipfs_fetch_time_ms",     "IPFS fetch",    "#1f77b4"),
            ("decrypt_time_ms",        "Decryption",    "#d75f9e"),
            ("duckdb_exec_time_ms",    "DuckDB exec",   "#ff7f0e"),
        ]
        x = np.arange(len(modes))
        width = 0.5
        bottoms = np.zeros(len(modes))
        for col, label, color in components:
            vals = []
            for mode in modes:
                sub = df[(df["mode"] == mode) & (df["selectivity"] == target_sel)]
                vals.append(sub[col].median() if not sub.empty else 0.0)
            ax.bar(x, vals, width=width, bottom=bottoms, label=label, color=color)
            bottoms += np.array(vals)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[m] for m in modes])
        ax.set_ylabel(f"Latency breakdown @ sel={target_sel} (ms)")
        ax.legend(loc="upper right", fontsize=7)
        save_figure(fig, "exp7_multitable_breakdown", output_dir)

def plot_combined(csv_paths: Dict[str, str], output_dir: Optional[str] = None):
    apply_style()
    output_dir = str(resolve_output_dir(
        output_dir=output_dir,
        csv_paths=csv_paths,
    ))

    dataset_styles = {
        "tpch": {"color": "#1f77b4", "marker": "s", "ls": (0, (1, 1))},
        "ssb":  {"color": "#2ca02c", "marker": "o", "ls": "solid"},
    }
    mode_label = {"no_opt": "No opt", "predicate_aware_sharding": "Pushdown"}

    import os
    frames_nt = {}
    for ds in ("tpch", "ssb"):
        p = csv_paths.get(ds)
        if p and os.path.exists(p):
            frames_nt[ds] = load_csv(p)
    if frames_nt:
        order = list(frames_nt.keys())
        DS_LABEL = {"tpch": "TPC-H", "ssb": "SSB"}
        DS_COLOR = {"tpch": "#e69500", "ssb": "#1f77b4"}
        ref_df = next(iter(frames_nt.values()))
        sel_labels = sorted(ref_df["selectivity"].unique())
        x = np.arange(len(sel_labels))
        n_bars = len(order)
        width = 0.8 / n_bars
        fig, ax = plt.subplots(figsize=(4.5, 3.6))
        per_ds = {}
        for bar_idx, ds in enumerate(order):
            df = frames_nt[ds]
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
                   alpha=0.9,
                   label=f"{DS_LABEL[ds]} (Predicate-aware sharding)")
            no_opt = df[df["mode"] == "no_opt"]["bytes_transferred"].median() / (1024 * 1024)
            ax.axhline(no_opt, color=DS_COLOR[ds], linestyle="--", linewidth=1.0,
                       alpha=0.7, label=f"{DS_LABEL[ds]} (No optimization)")
            per_ds[ds] = {"bars": bars, "mb": list(mb), "no_opt": no_opt}
        y_bottom = 100
        for sel_idx in range(len(sel_labels)):
            for ds in order:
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
        ax.set_xlabel("Per-table fraction selected", fontsize=12)
        ax.set_ylabel("Data transferred (MB)", fontsize=12)
        ax.tick_params(axis="y", labelsize=11)
        ax.set_yscale("log")
        data_max = max(no_opt for no_opt in
                       [frames_nt[d][frames_nt[d]["mode"] == "no_opt"]
                        ["bytes_transferred"].median() / (1024 * 1024)
                        for d in order])
        ax.set_ylim(100, data_max * 1.5)
        ax.yaxis.set_major_locator(mticker.FixedLocator([100, 1000]))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        ax.tick_params(axis="y", which="minor", length=0)
        ax.legend(fontsize=9, ncol=2, loc="lower center",
                  bbox_to_anchor=(0.5, 1.02),
                  frameon=True, framealpha=0.95, edgecolor="gray",
                  handlelength=1.8, columnspacing=1.0,
                  labelspacing=0.3, borderpad=0.4)
        fig.tight_layout()
        save_figure(fig, "exp7_combined_network_transfer", output_dir)

def plot_combined_breakdown(csv_paths: Dict[str, str], output_dir: Optional[str] = None):
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    apply_style()
    output_dir = str(resolve_output_dir(output_dir=output_dir, csv_paths=csv_paths))

    dataset_order = [ds for ds in ("tpch", "ssb") if ds in csv_paths]
    frames = {}
    for ds in dataset_order:
        p = csv_paths[ds]
        if p and os.path.exists(p):
            frames[ds] = load_csv(p)

    dataset_order = [ds for ds in dataset_order if ds in frames]
    if not dataset_order:
        return

    DATASET_LABEL_ROW = {"tpch": "TPC-H", "ssb": "SSB"}
    MODE_COL_TITLE = {"no_opt": "No optimization", "predicate_aware_sharding": "Predicate-aware sharding"}

    breakdown_cols = [
        "dag_traversal_time_ms",
        "duckdb_exec_time_ms",
        "decrypt_time_ms",
        "ipfs_fetch_time_ms",
    ]
    breakdown_labels = ["DAG Traversal", "DuckDB Exec", "Decryption", "IPFS Fetch"]
    breakdown_colors = ["#F0E442", "#E69F00", "#CC79A7", "#0072B2"]

    modes = ["no_opt", "predicate_aware_sharding"]
    n_rows = len(dataset_order)
    n_cols = len(modes)
    n_comp = len(breakdown_cols)

    global_max = 0.0
    for ds in dataset_order:
        df_ds = frames[ds]
        for mode in modes:
            sub = (df_ds[df_ds["mode"] == mode]
                   .groupby("selectivity")[breakdown_cols].median())
            global_max = max(global_max,
                             float(sub.max().max()) if not sub.empty else 0.0,
                             float(sub.sum(axis=1).max()) if not sub.empty else 0.0)
    y_top = 10 ** np.ceil(np.log10(max(global_max, 1.0) * 1.3))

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
            sub = (
                df_ds[df_ds["mode"] == mode]
                .groupby("selectivity")[breakdown_cols]
                .median()
                .reindex(sel_vals)
            )

            for i, (col, color, lbl) in enumerate(
                zip(breakdown_cols, breakdown_colors, breakdown_labels)
            ):
                vals = sub[col].values.clip(min=0.5)
                offsets = group_x + (i - n_comp / 2 + 0.5) * bar_w
                ax.bar(
                    offsets, vals, bar_w * 0.92,
                    color=color, alpha=0.9,
                    edgecolor="white", linewidth=0.3,
                    label=lbl, zorder=3,
                )

            totals = sub[breakdown_cols].sum(axis=1).values
            ax.plot(
                group_x, totals,
                color="#888888", marker="D", markersize=3.2,
                linewidth=0.9, linestyle=":", zorder=4,
                label="Total" if (r_idx == 0 and c_idx == 0) else None,
            )

            ax.set_yscale("log")
            ax.set_xticks(group_x)
            ax.set_xticklabels([f"{s:g}" for s in sel_vals], fontsize=11)
            ax.tick_params(axis="y", labelsize=11)
            ax.set_ylim(1, y_top)
            ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=6))
            ax.yaxis.set_major_formatter(
                plt.FuncFormatter(
                    lambda v, _: (
                        f"{int(v/1000)}k" if v >= 1000
                        else (f"{int(v)}" if v >= 1 else "")
                    )
                )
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
                ax.set_title(MODE_COL_TITLE[mode], fontsize=12,
                             fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(
                    f"{DATASET_LABEL_ROW[ds]}\nQuery latency (ms)", fontsize=12
                )
            if r_idx == n_rows - 1:
                ax.set_xlabel("Per-table fraction selected", fontsize=12)

    legend_handles = [
        Patch(facecolor=color, alpha=0.9, label=lbl)
        for color, lbl in zip(breakdown_colors, breakdown_labels)
    ]
    legend_handles.append(
        Line2D([0], [0], color="#888888", marker="D",
               markersize=3.5, linewidth=0.9, linestyle=":", label="Total")
    )
    fig.legend(
        handles=legend_handles,
        fontsize=11, ncol=len(legend_handles),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.03),
        frameon=False,
        handlelength=1.8,
        handletextpad=0.5,
        columnspacing=1.2,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save_figure(fig, "exp7_combined_latency_breakdown", output_dir)

    DATASET_LABEL = {"tpch": "TPC-H", "ssb": "SSB"}
    DATASET_COLOR = {"tpch": "#e69500", "ssb": "#1f77b4"}
    DATASET_MARKER = {"tpch": "o", "ssb": "s"}
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for ds in dataset_order:
        df_ds = frames[ds]
        sub = (df_ds[df_ds["mode"] == "predicate_aware_sharding"]
               .groupby("selectivity")
               .agg(median=("pruning_ratio", "median"),
                    std=("pruning_ratio", "std"),
                    n=("pruning_ratio", "count"))
               .reset_index().sort_values("selectivity"))
        sub["sem"] = sub["std"].fillna(0) / np.sqrt(sub["n"].clip(lower=1))
        ax.errorbar(
            sub["selectivity"], sub["median"],
            yerr=1.96 * sub["sem"],
            color=DATASET_COLOR[ds], linestyle="solid",
            marker=DATASET_MARKER[ds], markersize=4.8,
            markeredgewidth=1.1, markeredgecolor=DATASET_COLOR[ds],
            markerfacecolor=DATASET_COLOR[ds],
            linewidth=1.6, elinewidth=0.8, capsize=2.2, capthick=0.8,
            label=DATASET_LABEL[ds], zorder=3,
        )
    ax.set_xlabel("Per-table fraction selected", fontsize=9)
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
    save_figure(fig, "exp7_combined_pruning_ratio", output_dir)

def plot_compare(
    exp1_csv: str,
    exp7_csv: str,
    output_dir: str,
    label_suffix: str = "",
):
    apply_style()
    df1 = load_csv(exp1_csv)
    df7 = load_csv(exp7_csv)

    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    series = [
        (df1, "no_opt",        "Single, no opt",     "#999999", "x", (0, (5, 5))),
        (df1, "predicate_aware_sharding", "Single, pushdown",   "#1f77b4", "s", (0, (1, 1))),
        (df7, "no_opt",        "Multi, no opt",      "#444444", "v", (0, (3, 3))),
        (df7, "predicate_aware_sharding", "Multi, pushdown",    "#0b3d61", "o", "solid"),
    ]
    for df, mode, label, color, marker, ls in series:
        agg = df[df["mode"] == mode].groupby("selectivity").agg(
            latency=("e2e_latency_ms", "median"),
        ).reset_index().sort_values("selectivity")
        if agg.empty:
            continue
        ax.plot(
            agg["selectivity"], agg["latency"],
            marker=marker, color=color, linestyle=ls, label=label,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Per-table fraction selected")
    ax.set_ylabel("Query latency (ms)")
    ax.legend(fontsize=7, loc="best")
    name = "exp7_compare_single_vs_multi"
    if label_suffix:
        name += f"_{label_suffix}"
    save_figure(fig, name, output_dir)
