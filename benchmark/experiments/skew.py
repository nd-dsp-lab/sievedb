from __future__ import annotations

import logging
from typing import Dict, List, Optional

import pyarrow as pa
import pyarrow.compute as pc

from benchmark.datasets.tpch import TPCH_TABLES_1D
from benchmark.experiments.base import BaseExperiment
from benchmark.plots.plot_skew import plot_all
from benchmark.workloads.exp4_hybrid import (
    HYBRID_TEMPLATES,
    Exp4QueryTemplate,
    generate_hybrid_workload,
)

LINEITEM_TEMPLATES: list[Exp4QueryTemplate] = [
    t for t in HYBRID_TEMPLATES if t.table_name == "lineitem"
]
from sievedb.reorganizer.dag_builder import build_dag
from sievedb.reorganizer.partitioner import partition_table

logger = logging.getLogger(__name__)

class SkewExperiment(BaseExperiment):
    name = "Workload Skew"
    config_key = "experiment_skew"
    file_prefix = "exp5_skew"
    needs_base_ingest = False

    def _ingest_1d(self) -> tuple[Dict[str, str], Dict[str, Dict[str, float]]]:
        cluster = self.kwargs["cluster"]
        config = self.config

        root_cids: Dict[str, str] = {}
        global_ranges: Dict[str, Dict[str, float]] = {}
        touched_tables = {t.table_name for t in HYBRID_TEMPLATES}

        for table_name, table in self.tables.items():
            if table_name not in touched_tables:
                continue
            meta = TPCH_TABLES_1D.get(table_name)
            if meta is None:
                continue

            logger.info(
                "[Exp5] re-ingesting '%s' with 1D partition on %s",
                table_name, meta.partition_attrs,
            )
            shards = partition_table(table, meta.partition_attrs, config.target_shard_size)
            cid = build_dag(shards, cluster, config)
            root_cids[table_name] = cid

            ranges: Dict[str, float] = {}
            for attr in meta.partition_attrs:
                col = table.column(attr)
                lo = float(pc.min(col).as_py())
                hi = float(pc.max(col).as_py())
                ranges[attr] = (hi - lo) if hi > lo else 1.0
            global_ranges[table_name] = ranges

            logger.info(
                "[Exp5] '%s': %d shards (1D), root=%s",
                table_name, len(shards), cid,
            )

        return root_cids, global_ranges

    def run(self):
        self.log_header()

        original_root_cids = dict(self.engine.root_cids)
        original_global_ranges = dict(self.engine.global_ranges)

        new_root_cids, new_global_ranges = self._ingest_1d()
        self.engine.root_cids.update(new_root_cids)
        self.engine.global_ranges.update(new_global_ranges)
        logger.info("[Exp5] switched to 1D partitions for %s", list(new_root_cids.keys()))

        try:
            self._run_skew_sweep()
        finally:
            self.engine.root_cids = original_root_cids
            self.engine.global_ranges = original_global_ranges
            logger.info("[Exp5] restored original root CIDs")

    def _run_skew_sweep(self):
        zipf_alphas: List[float] = self.exp_config.get(
            "zipf_alphas", [1.0, 1.2, 1.5, 1.8, 2.0, 2.5]
        )
        fixed_bw: float = self.exp_config.get("fixed_bandwidth_mbps", 100.0)
        fixed_cache_frac: float = self.exp_config.get("fixed_cache_fraction", 0.20)
        modes: List[str] = self.exp_config.get(
            "modes", ["no_opt", "cache_only", "predicate_aware_sharding", "hybrid"]
        )
        eviction_policy: str = self.exp_config.get("eviction_policy", "lru")
        num_queries: int = self.get_param("num_queries", 200)
        num_reps: int = self.exp_config.get("num_reps", 1)
        quantize_bins: Optional[int] = self.exp_config.get("quantize_bins", None)

        warmup_cfg = self.bench_cfg.get("warmup", {}) or {}
        num_warmup: int = self.get_param(
            "num_warmup_queries", warmup_cfg.get("num_warmup_queries", 50)
        )
        warmup_seed: int = warmup_cfg.get("warmup_seed_offset", 10_000)

        cache_bytes = max(1024, int(self.total_data_bytes() * fixed_cache_frac))

        wl_cfg = self.exp_config.get("workload", {}) or {}
        drill_down_ratio = wl_cfg.get("drill_down_ratio", 0.40)
        cross_aggregate_ratio = wl_cfg.get("cross_aggregate_ratio", 0.20)
        exploratory_ratio = wl_cfg.get("exploratory_ratio", 0.40)
        exploratory_selectivity = tuple(wl_cfg.get("exploratory_selectivity", [0.05, 0.20]))
        drill_shift = tuple(wl_cfg.get("drill_shift", [0.0, 0.05]))

        original_bw = self.config.wan_bandwidth_mbps
        original_wan = self.config.wan_simulate
        self.config.wan_simulate = True
        self.config.wan_bandwidth_mbps = float(fixed_bw)

        shared_warmups: Dict[int, list] = {}
        shared_histories: Dict[int, list] = {}
        if num_warmup > 0:
            for ai, alpha in enumerate(zipf_alphas):
                queries, hist = generate_hybrid_workload(
                    self.tables,
                    num_queries=num_warmup,
                    seed=warmup_seed,
                    drill_down_ratio=drill_down_ratio,
                    cross_aggregate_ratio=cross_aggregate_ratio,
                    exploratory_ratio=exploratory_ratio,
                    zipf_alpha=alpha,
                    exploratory_selectivity=exploratory_selectivity,
                    drill_shift=drill_shift,
                    templates=LINEITEM_TEMPLATES,
                    return_history=True,
                    quantize_bins=quantize_bins,
                )
                shared_warmups[ai] = queries
                shared_histories[ai] = hist
            logger.info(
                "[Exp5] built %d alpha-specific warmup streams (%d queries each)",
                len(shared_histories), num_warmup,
            )

        non_noopt = [m for m in modes if m != "no_opt"]
        total_configs = (1 if "no_opt" in modes else 0) * len(zipf_alphas) \
                        + len(non_noopt) * len(zipf_alphas) * num_reps
        cfg_idx = 0

        try:
            for rep in range(num_reps):
                rep_seed = self.config.random_seed + rep * 100
                for mode in modes:
                    if mode == "no_opt" and rep > 0:
                        continue
                    uses_cache = mode not in ("no_opt", "predicate_aware_sharding")

                    for alpha_idx, alpha in enumerate(zipf_alphas):
                        cfg_idx += 1
                        shared_history = shared_histories.get(alpha_idx)
                        self.reset_caches()
                        if uses_cache:
                            self.engine.init_semantic_cache(cache_bytes, eviction_policy)
                            if num_warmup > 0:
                                self.config.wan_simulate = False
                                warmup_stream = shared_warmups[alpha_idx]
                                for wq in warmup_stream:
                                    self.engine.execute(
                                        sql=wq["sql"],
                                        table_name=wq["table_name"],
                                        mode=mode,
                                        query_id=wq["query_id"],
                                    )
                                self.engine.flush_admissions()
                                self.config.wan_simulate = True

                        logger.info(
                            "[Exp5 cfg %d/%d rep=%d] mode=%s, zipf_alpha=%.1f, "
                            "bw=%.0f Mbps, cache=%d MB, q_bins=%s",
                            cfg_idx, total_configs, rep, mode, alpha, fixed_bw,
                            cache_bytes // (1024 * 1024) if uses_cache else 0,
                            quantize_bins,
                        )

                        queries = generate_hybrid_workload(
                            self.tables,
                            num_queries=num_queries,
                            seed=rep_seed,
                            drill_down_ratio=drill_down_ratio,
                            cross_aggregate_ratio=cross_aggregate_ratio,
                            exploratory_ratio=exploratory_ratio,
                            zipf_alpha=alpha,
                            exploratory_selectivity=exploratory_selectivity,
                            drill_shift=drill_shift,
                            templates=LINEITEM_TEMPLATES,
                            initial_history=shared_history,
                            quantize_bins=quantize_bins,
                        )

                        hits = 0
                        for q in queries:
                            _, metrics = self.engine.execute(
                                sql=q["sql"],
                                table_name=q["table_name"],
                                mode=mode,
                                query_id=q["query_id"],
                                stream_id=0,
                                scale_factor=self.sf,
                            )
                            self.collector.record(
                                metrics,
                                extra={
                                    "experiment": "skew",
                                    "zipf_alpha": alpha,
                                    "bandwidth_mbps": fixed_bw,
                                    "cache_fraction": fixed_cache_frac,
                                    "cache_type": "semantic" if uses_cache else "none",
                                    "eviction_policy": eviction_policy if uses_cache else "none",
                                    "workload_class": q["workload_class"],
                                    "selectivity": 0,
                                    "rep": rep,
                                },
                            )
                            if metrics.cache_disposition in ("exact_hit",
                                                              "containment_hit",
                                                              "partial_hit"):
                                hits += 1

                        hit_rate = 100.0 * hits / max(1, num_queries)
                        logger.info(
                            "[Exp5 cfg %d/%d rep=%d] done — hit rate: %d/%d (%.0f%%)",
                            cfg_idx, total_configs, rep, hits, num_queries, hit_rate,
                        )

        finally:
            self.config.wan_bandwidth_mbps = original_bw
            self.config.wan_simulate = original_wan

    def plot(self, csv_path: str, fig_dir: str):
        plot_all(csv_path, fig_dir)
