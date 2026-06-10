import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path
from typing import Dict, Optional

USENIX_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.figsize": (3.5, 2.5),
    "figure.dpi": 300,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.5,
    "lines.markersize": 5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "legend.framealpha": 0.8,
    "legend.edgecolor": "gray",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
}

COLORS = {
    "no_opt": "#666666",
    "cache_only": "#d62728",
    "predicate_aware_sharding": "#1f77b4",
    "pushdown_only": "#1f77b4",
    "hybrid": "#2ca02c",
    "semantic": "#2ca02c",
    "kv": "#d62728",
    "lru": "#ff7f0e",
}

MARKERS = {
    "no_opt": "x",
    "cache_only": "^",
    "predicate_aware_sharding": "s",
    "pushdown_only": "s",
    "hybrid": "o",
    "semantic": "o",
    "kv": "^",
    "lru": "^",
}

LABELS = {
    "no_opt": "No optimization",
    "cache_only": "Semantic cache",
    "predicate_aware_sharding": "Predicate-aware sharding",
    "pushdown_only": "Predicate-aware sharding",
    "hybrid": "SieveDB (hybrid)",
    "semantic": "Semantic cache",
    "kv": "KV cache",
    "lru": "LRU",
}

LINESTYLES = {
    "no_opt": (0, (5, 5)),
    "cache_only": (0, (3, 1)),
    "predicate_aware_sharding": (0, (1, 1)),
    "pushdown_only": (0, (1, 1)),
    "hybrid": "solid",
    "semantic": "solid",
    "kv": (0, (3, 1)),
    "lru": (0, (5, 5)),
}

def apply_style():
    plt.rcParams.update(USENIX_STYLE)

LEGACY_MODE_ALIASES = {
    "pushdown_only": "predicate_aware_sharding",
}

def normalize_mode(mode: str) -> str:
    return LEGACY_MODE_ALIASES.get(mode, mode)

def normalize_modes_df(df):
    if "mode" in df.columns:
        df["mode"] = df["mode"].apply(normalize_mode)
    return df

def load_csv(path, **kwargs):
    import pandas as pd
    return normalize_modes_df(pd.read_csv(path, **kwargs))

def resolve_output_dir(
    output_dir: Optional[str] = None,
    csv_path: Optional[str] = None,
    csv_paths: Optional[Dict[object, str]] = None,
) -> Path:
    if output_dir:
        return Path(output_dir)

    if csv_path:
        return Path(csv_path).resolve().parent

    if csv_paths:
        first_csv = next(iter(csv_paths.values()), None)
        if first_csv:
            return Path(first_csv).resolve().parent

    return Path("nsdi2027_paper/figure")

PAPER_FIGURE_DIR = Path("nsdi2027_paper/figure")

def save_figure(fig, name: str, output_dir: str = "nsdi2027_paper/figure"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", format="pdf")
    fig.savefig(out / f"{name}.png", format="png", dpi=600)
    plt.close(fig)

def double_column_fig():
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    return fig, ax
