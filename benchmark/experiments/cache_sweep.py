from __future__ import annotations

import logging

from benchmark.experiments.hybrid import HybridExperiment

logger = logging.getLogger(__name__)

class CacheSweepExperiment(HybridExperiment):

    name = "Hybrid Cache-Fraction Sweep"
    config_key = "experiment_cache_sweep"
    file_prefix = "exp10_cache_sweep"

    def _run_sweep(self):
        sweep = self.exp_config.get("sweep_type", "cache_fraction")
        if sweep != "cache_fraction":
            logger.warning(
                "Exp10 ignores sweep_type=%r; forcing cache_fraction.", sweep,
            )
        fixed_bw = float(self.exp_config.get("fixed_bandwidth_mbps", 100.0))
        original_bw = self.config.wan_bandwidth_mbps
        original_wan = self.config.wan_simulate
        self.config.wan_simulate = True
        self.config.wan_bandwidth_mbps = fixed_bw
        logger.info(
            "[Exp10] cache-fraction sweep at fixed bw=%.0f Mbps", fixed_bw,
        )
        try:
            self._run_cache_fraction_sweep()
        finally:
            self.config.wan_bandwidth_mbps = original_bw
            self.config.wan_simulate = original_wan

    def plot(self, csv_path: str, fig_dir: str):
        import os
        import pandas as pd
        from benchmark.plots.plot_hybrid import (
            plot_cache_fraction_comparison,
            plot_runtime_vs_cache_fraction,
        )
        from benchmark.plots.style import apply_style
        if not os.path.exists(csv_path):
            return
        df = pd.read_csv(csv_path)
        if df.empty:
            return
        os.makedirs(fig_dir, exist_ok=True)
        apply_style()
        plot_cache_fraction_comparison(df, fig_dir)
        plot_runtime_vs_cache_fraction(df, fig_dir)
