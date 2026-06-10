from __future__ import annotations

import csv
import logging
import os
from collections import defaultdict
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

from benchmark.plots.style import apply_style, save_figure

logger = logging.getLogger(__name__)

SYSTEM_LABELS: Dict[str, str] = {
    "sievedb":         r"SieveDB" + "\n" + r"$\mathit{(decentralized,\ secure)}$",
    "mtdb":            r"MtDB"    + "\n" + r"$\mathit{(decentralized,\ secure)}$",
    "web3db":          r"Web3DB"  + "\n" + r"$\mathit{(decentralized,\ insecure)}$",
    "enclavedb":       r"EnclaveDB" + "\n" + r"$\mathit{(local\ disk,\ secure)}$",
    "fpdb_10ms":       r"FPDB"    + "\n" + r"$\mathit{(centralized,\ insecure)}$",
}
SYSTEM_COLORS: Dict[str, str] = {
    "sievedb":         "#8b4513",
    "mtdb":            "#9b59b6",
    "web3db":          "#666666",
    "enclavedb":       "#2ecc71",
    "fpdb_10ms":       "#e67e22",
}
SYSTEM_LINESTYLES: Dict[str, str] = {
    "sievedb":         "-",
    "mtdb":            "-",
    "web3db":          "-",
    "fpdb_10ms":       "-",
}

def _load_per_bw(csv_path: str) -> Dict[float, float]:
    if not csv_path or not os.path.exists(csv_path):
        return {}
    rows = list(csv.DictReader(open(csv_path)))
    bw_lat: Dict[float, List[float]] = defaultdict(list)
    for r in rows:
        try:
            bw = float(r["bandwidth_mbps"])
            bw_lat[bw].append(float(r["e2e_latency_ms"]))
        except (KeyError, ValueError):
            continue
    return {bw: sum(v) / 1000.0 for bw, v in bw_lat.items()}

def _load_single(csv_path: str) -> float:
    if not csv_path or not os.path.exists(csv_path):
        return None
    rows = list(csv.DictReader(open(csv_path)))
    if not rows:
        return None
    return sum(float(r["e2e_latency_ms"]) for r in rows) / 1000.0

def plot_all(sweep_dir: str, ref_dir: str, fig_dir: str):
    apply_style()

    sweep_curves: Dict[str, Dict[float, float]] = {}
    for sys_name in ("sievedb", "mtdb", "web3db"):
        path = os.path.join(sweep_dir, f"exp12_{sys_name}_bwsweep.csv")
        sweep_curves[sys_name] = _load_per_bw(path)
        if not sweep_curves[sys_name]:
            logger.warning(f"plot_exp12: empty sweep for {sys_name}")
    p = os.path.join(sweep_dir, "exp12_fpdb_faithful_bwsweep_10ms.csv")
    sweep_curves["fpdb_10ms"] = _load_per_bw(p)

    refs: Dict[str, float] = {}
    refs["enclavedb"] = _load_single(os.path.join(ref_dir, "exp11_enclavedb_sf10.csv"))

    all_bws = sorted({bw for curve in sweep_curves.values() for bw in curve.keys()})
    if not all_bws:
        logger.error("plot_exp12: no bandwidth points loaded")
        return

    fig, ax = plt.subplots(figsize=(5.5, 4.0))

    for sys_name in ("mtdb", "web3db", "fpdb_10ms", "sievedb"):
        curve = sweep_curves.get(sys_name, {})
        if not curve:
            continue
        xs = sorted(curve.keys())
        ys = [curve[x] for x in xs]
        ax.plot(xs, ys,
                marker="o", markersize=7,
                linewidth=2.2 if sys_name == "sievedb" else 1.5,
                linestyle=SYSTEM_LINESTYLES.get(sys_name, "-"),
                color=SYSTEM_COLORS[sys_name],
                label=SYSTEM_LABELS[sys_name])

    REF_LABELS = {"enclavedb": r"EnclaveDB" + "\n" + r"$\mathit{(local\ disk,\ secure)}$"}
    bw_range = (all_bws[0], all_bws[-1])
    for sys_name in ("enclavedb",):
        if refs.get(sys_name) is None:
            continue
        y = refs[sys_name]
        ax.hlines(y, bw_range[0], bw_range[1],
                  color=SYSTEM_COLORS[sys_name], linestyle="--",
                  linewidth=1.2,
                  label=REF_LABELS[sys_name])

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(all_bws)
    ax.set_xticklabels([f"{int(b)}" for b in all_bws], fontsize=12)
    ax.tick_params(axis="y", which="major", labelsize=12)
    ax.minorticks_off()
    ax.set_xlabel("WAN bandwidth (Mbps)", fontsize=14)
    ax.set_ylabel("Total runtime (s)", fontsize=14)
    ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.02),
              ncol=3, framealpha=0.95,
              edgecolor="gray", handlelength=1.5, labelspacing=0.3,
              borderpad=0.3, columnspacing=0.8)
    ax.grid(True, which="major", alpha=0.3)
    fig.tight_layout()
    save_figure(fig, "exp12_bandwidth_crossover", fig_dir)

def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweep-dir", required=True,
                   help="Dir with exp12_*_bwsweep.csv files")
    p.add_argument("--ref-dir", required=True,
                   help="Dir with exp11_enclavedb_sf10.csv + exp11_fpdb_sf10.csv")
    p.add_argument("--fig-dir", default=None,
                   help="Output dir (default: same as --sweep-dir)")
    args = p.parse_args()
    plot_all(args.sweep_dir, args.ref_dir, args.fig_dir or args.sweep_dir)

if __name__ == "__main__":
    main()
