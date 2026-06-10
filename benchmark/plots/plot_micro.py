import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from typing import Optional
from benchmark.plots.style import apply_style, save_figure, resolve_output_dir, load_csv

def plot_all(csv_path: str, output_dir: Optional[str] = None):
    apply_style()
    df = load_csv(csv_path)
    output_dir = str(resolve_output_dir(output_dir=output_dir, csv_path=csv_path))

    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    z3_data = df[df["experiment"] == "micro_z3"]
    if len(z3_data) > 0:
        ax.plot(
            z3_data["n_cache_entries"], z3_data["z3_check_time_ms"],
            marker="o", color="#1f77b4", linewidth=1.5,
        )
        ax.set_xlabel("Number of Cache Entries")
        ax.set_ylabel("Z3 Check Time (ms)")
        save_figure(fig, "exp6_z3_scaling", output_dir)
    else:
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    fetch_times = df[df["ipfs_fetch_time_ms"] > 0]["ipfs_fetch_time_ms"]
    if len(fetch_times) > 0:
        ax.hist(fetch_times, bins=50, color="#1f77b4", alpha=0.7, edgecolor="black", linewidth=0.5)
        ax.axvline(fetch_times.median(), color="red", linestyle="--", label=f"Median: {fetch_times.median():.0f}ms")
        ax.axvline(fetch_times.quantile(0.95), color="orange", linestyle="--", label=f"p95: {fetch_times.quantile(0.95):.0f}ms")
        ax.set_xlabel("IPFS Fetch Time (ms)")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
        save_figure(fig, "exp6_ipfs_latency_dist", output_dir)
    else:
        plt.close(fig)

if __name__ == "__main__":
    import sys
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "benchmark/results/exp6_micro_sf1.csv"
    plot_all(csv_path)
