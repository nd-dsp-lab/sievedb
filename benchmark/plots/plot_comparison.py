from __future__ import annotations

import logging
import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmark.plots.style import apply_style, save_figure, load_csv

logger = logging.getLogger(__name__)

SYSTEM_ORDER: List[str] = ["enclavedb", "fpdb", "web3db", "mtdb", "sievedb"]
CENTRALIZED_COUNT = 2
SYSTEM_LABELS: Dict[str, str] = {
    "web3db":    "Web3DB",
    "mtdb":      "MtDB",
    "enclavedb": "EnclaveDB",
    "fpdb":      "FPDB",
    "sievedb":   "SieveDB",
}
SYSTEM_COLORS: Dict[str, str] = {
    "web3db":    "#666666",
    "mtdb":      "#9b59b6",
    "enclavedb": "#2ecc71",
    "fpdb":      "#e67e22",
    "sievedb":   "#8b4513",
}

def _load(*csv_paths: str) -> pd.DataFrame:
    dfs = []
    for path in csv_paths:
        if not path or not os.path.exists(path):
            logger.warning(f"plot_comparison: missing csv {path}")
            continue
        df = load_csv(path)
        if "system" not in df.columns:
            logger.warning(f"plot_comparison: {path} has no 'system' column; skipping")
            continue
        dfs.append(df)
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)

def plot_all(csv_path: str, fig_dir: str,
             mtdb_sievedb_csv: str = None, fpdb_csv: str = None):
    import glob
    apply_style()
    if os.path.isdir(csv_path):
        paths = sorted(glob.glob(os.path.join(csv_path, "exp11_*_sf*.csv")))
        if not paths:
            logger.warning(f"plot_comparison: no exp11_*_sf*.csv in {csv_path}")
            return
        df = _load(*paths)
        fig_dir = fig_dir or csv_path
    else:
        df = _load(csv_path, mtdb_sievedb_csv, fpdb_csv)
    if df.empty:
        logger.warning("plot_comparison: no data to plot.")
        return

    runtime: Dict[str, float] = {}
    for sys_name in SYSTEM_ORDER:
        sub = df[df["system"] == sys_name]
        if len(sub) == 0:
            continue
        runtime[sys_name] = sub["e2e_latency_ms"].sum() / 1000.0

    if not runtime:
        logger.warning("plot_comparison: no recognised systems in data.")
        return

    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    systems_present = [s for s in SYSTEM_ORDER if s in runtime]
    x = np.arange(len(systems_present))
    vals = [runtime[s] for s in systems_present]
    colors = [SYSTEM_COLORS[s] for s in systems_present]
    labels = [SYSTEM_LABELS[s] for s in systems_present]

    bars = ax.bar(x, vals, color=colors, alpha=0.9, edgecolor="white", linewidth=0.5)

    centralized_present = sum(1 for s in systems_present if s in {"enclavedb", "fpdb"})
    if 0 < centralized_present < len(systems_present):
        ax.axvline(centralized_present - 0.5, color="gray", linestyle=":",
                   linewidth=0.8, alpha=0.6)
        ymax = max(vals) * 1.15 if vals else 1.0
        ax.text(centralized_present / 2.0 - 0.5, ymax, "Centralized",
                ha="center", va="bottom", fontsize=8, color="gray", style="italic")
        ax.text((centralized_present + len(systems_present)) / 2.0 - 0.5, ymax,
                "Decentralized", ha="center", va="bottom", fontsize=8,
                color="gray", style="italic")

    baseline = max(vals) if vals else 1.0
    for rect, v in zip(bars, vals):
        if v > 0:
            speedup = baseline / v
            ax.text(rect.get_x() + rect.get_width() / 2.0,
                    v, f"{speedup:.1f}x", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Total runtime (s)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    fig.tight_layout()
    sf_vals = df["scale_factor"].dropna().unique() if "scale_factor" in df.columns else []
    sf_suffix = f"_sf{int(sf_vals[0])}" if len(sf_vals) == 1 else ""
    save_figure(fig, f"exp11_comparison{sf_suffix}", fig_dir)
