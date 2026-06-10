import logging
import os
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmark.plots.style import apply_style, save_figure

logger = logging.getLogger(__name__)

def _load(csv_path: str) -> Optional[pd.DataFrame]:
    if not os.path.exists(csv_path):
        return None
    df = pd.read_csv(csv_path)
    if df.empty or "shard_size_kb" not in df.columns:
        return None
    return df

def _agg(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    return (
        df.groupby(["shard_size_kb", "selectivity"])[value_col]
          .median()
          .reset_index()
    )

def _plot_metric(df: pd.DataFrame, value_col: str, ylabel: str,
                 fname: str, fig_dir: str, log_x: bool = True,
                 log_y: bool = False, normalize: bool = False):
    apply_style()
    agg = _agg(df, value_col)
    fig, ax = plt.subplots()
    for s in sorted(agg["selectivity"].unique()):
        sub = agg[agg["selectivity"] == s].sort_values("shard_size_kb").copy()
        y = sub[value_col]
        if normalize:
            y = y / y.min()
        ax.plot(sub["shard_size_kb"] / 1024.0, y,
                marker="o", label=f"s={s:g}")
    if normalize:
        ax.axhline(1.0, color="gray", linewidth=0.5, linestyle=":")
    if log_x:
        ax.set_xscale("log", base=2)
    if log_y:
        ax.set_yscale("log")
    sizes_mb = sorted(agg["shard_size_kb"].unique() / 1024.0)
    ax.set_xticks(sizes_mb)
    ax.set_xticklabels([f"{int(s)}" for s in sizes_mb])
    ax.minorticks_off()
    ax.set_xlabel("Target shard size (MB)")
    ax.set_ylabel(ylabel)
    ax.legend(title="Selectivity", loc="best")
    save_figure(fig, fname, fig_dir)

STAGE_COLS = [
    ("dag_traversal_time_ms", "DAG Traversal", "#f4d03f"),
    ("duckdb_exec_time_ms",   "DuckDB Exec",   "#e67e22"),
    ("decrypt_time_ms",       "Decryption",    "#d63384"),
    ("ipfs_fetch_time_ms",    "IPFS Fetch",    "#1f77b4"),
]

def _plot_breakdown_panels(df: pd.DataFrame, fig_dir: str,
                           sizes_mb: Optional[List[int]] = None,
                           fname: str = "exp8_shard_breakdown"):
    apply_style()
    sizes_kb_all = sorted(df["shard_size_kb"].unique())
    if sizes_mb is None:
        sizes_kb = sizes_kb_all
    else:
        sizes_kb = [int(m * 1024) for m in sizes_mb if int(m * 1024) in sizes_kb_all]
    if not sizes_kb:
        logger.warning("breakdown: no requested sizes present in CSV")
        return

    sels = sorted(df["selectivity"].unique())
    n = len(sels)
    fig, axes = plt.subplots(1, n, figsize=(7.0, 2.8),
                             sharey=True, squeeze=False)
    axes = axes[0]

    x = np.arange(len(sizes_kb))
    width = 0.18
    size_labels = [f"{kb // 1024}" for kb in sizes_kb]

    for idx, s in enumerate(sels):
        ax = axes[idx]
        sub = df[df["selectivity"] == s]
        med = (sub.groupby("shard_size_kb")[[c for c, _, _ in STAGE_COLS] + ["e2e_latency_ms"]]
                  .median().reindex(sizes_kb))

        for i, (col, label, color) in enumerate(STAGE_COLS):
            offset = (i - 1.5) * width
            ax.bar(x + offset, med[col].values, width,
                   label=label if idx == 0 else None,
                   color=color, edgecolor="white", linewidth=0.3)

        ax.plot(x, med["e2e_latency_ms"].values, color="gray",
                linestyle=":", marker="D", markersize=4,
                label="Total" if idx == 0 else None)

        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(size_labels, fontsize=11)
        ax.tick_params(axis="y", labelsize=11)
        ax.minorticks_off()
        ax.tick_params(axis="y", which="minor", length=0)
        ax.set_title(f"s = {s:g}", fontsize=12)
        ax.set_xlabel("Shard size (MB)", fontsize=12)
        if idx == 0:
            ax.set_ylabel("Latency (ms)", fontsize=12)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               ncol=len(STAGE_COLS) + 1, frameon=False,
               fontsize=11, handlelength=1.8, columnspacing=1.2,
               bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save_figure(fig, fname, fig_dir)

def plot_all(csv_path: str, fig_dir: str):
    df = _load(csv_path)
    if df is None:
        logger.warning(f"plot_shard_size: no usable data at {csv_path}")
        return
    _plot_breakdown_panels(df, fig_dir, sizes_mb=[1, 4, 16, 64])
