from __future__ import annotations

import logging
from typing import Dict, List

import pyarrow as pa
import pyarrow.compute as pc

from benchmark.datasets.tpch import TPCH_TABLES_1D
from benchmark.experiments.base import BaseExperiment
from benchmark.plots.plot_hybrid import plot_all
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

def _rescale_fetch_ms(
    shard_latencies_ms: List[float],
    base_latency_ms: float,
    original_bw_mbps: float,
    new_bw_mbps: float,
    workers: int,
) -> float:
    if not shard_latencies_ms or workers <= 0:
        return 0.0
    ratio = original_bw_mbps / max(new_bw_mbps, 1e-9)
    new_lats = [
        base_latency_ms + (lat - base_latency_ms) * ratio
        for lat in shard_latencies_ms
    ]
    total = 0.0
    for i in range(0, len(new_lats), workers):
        total += max(new_lats[i:i + workers])
    return total

class HybridExperiment(BaseExperiment):
    name = "Hybrid Architecture"
    config_key = "experiment_hybrid"
    file_prefix = "exp4_hybrid"
    needs_base_ingest = False

    def _ingest_1d(self) -> tuple[Dict[str, str], Dict[str, Dict[str, float]]]:
        cluster = self.kwargs["cluster"]
        config = self.config

        root_cids: Dict[str, str] = {}
        global_ranges: Dict[str, Dict[str, float]] = {}

        touched_tables = {t.table_name for t in LINEITEM_TEMPLATES}

        for table_name, table in self.tables.items():
            if table_name not in touched_tables:
                continue
            meta = TPCH_TABLES_1D.get(table_name)
            if meta is None:
                continue

            logger.info(
                "[Exp4] re-ingesting '%s' with 1D partition on %s",
                table_name, meta.partition_attrs,
            )
            shards = partition_table(
                table, meta.partition_attrs, config.target_shard_size
            )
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
                "[Exp4] '%s': %d shards (1D), root=%s",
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
        logger.info(
            "[Exp4] switched to 1D partitions for %s",
            list(new_root_cids.keys()),
        )

        try:
            self._run_sweep()
        finally:
            self.engine.root_cids = original_root_cids
            self.engine.global_ranges = original_global_ranges
            logger.info("[Exp4] restored original root CIDs")

    def _run_sweep(self):
        sweep_type = self.exp_config.get("sweep_type", "cache_fraction")
        if sweep_type == "bandwidth":
            self._run_bandwidth_sweep()
        else:
            self._run_cache_fraction_sweep()

    def _workload_params(self):
        wl_cfg = self.exp_config.get("workload", {}) or {}
        return dict(
            drill_down_ratio=wl_cfg.get("drill_down_ratio", 0.50),
            cross_aggregate_ratio=wl_cfg.get("cross_aggregate_ratio", 0.15),
            exploratory_ratio=wl_cfg.get("exploratory_ratio", 0.35),
            zipf_alpha=wl_cfg.get("zipf_alpha", 1.0),
            exploratory_selectivity=tuple(
                wl_cfg.get("exploratory_selectivity", [0.05, 0.25])
            ),
            drill_shift=tuple(wl_cfg.get("drill_shift", [0.0, 0.05])),
        )

    def _build_stream(self, seed: int, n: int, initial_history=None, return_history=False):
        return generate_hybrid_workload(
            self.tables, num_queries=n, seed=seed,
            initial_history=initial_history,
            return_history=return_history,
            templates=LINEITEM_TEMPLATES,
            **self._workload_params(),
        )

    def _run_bandwidth_sweep(self):
        import copy

        bandwidths_mbps: List[float] = self.exp_config.get(
            "bandwidths_mbps", [100, 500, 1000, 5000, 10000]
        )
        fixed_cache_frac: float = self.exp_config.get(
            "fixed_cache_fraction", 0.15
        )
        modes: List[str] = self.exp_config.get(
            "modes", ["no_opt", "cache_only", "predicate_aware_sharding", "hybrid"]
        )
        eviction_policy: str = self.exp_config.get(
            "eviction_policy", "lru"
        )
        num_queries = self.get_param("num_queries", 150)

        warmup_cfg = self.bench_cfg.get("warmup", {}) or {}
        num_warmup = self.get_param("num_warmup_queries", warmup_cfg.get("num_warmup_queries", 50))
        warmup_seed = warmup_cfg.get("warmup_seed_offset", 10_000)
        measured_seed = int(self.config.random_seed)

        cache_bytes = max(1024, int(self.total_data_bytes() * fixed_cache_frac))
        original_bw = self.config.wan_bandwidth_mbps
        original_wan = self.config.wan_simulate

        shared_history = None
        if num_warmup > 0:
            _, shared_history = self._build_stream(
                warmup_seed, num_warmup, return_history=True
            )
            logger.info(
                "[Exp4-BW] built shared query history from %d warmup queries",
                num_warmup,
            )

        cacheless = [m for m in modes if m in ("no_opt", "predicate_aware_sharding")]
        cacheful = [m for m in modes if m not in cacheless]
        reps = int(self.exp_config.get("repetitions", 1))
        total_configs = (
            len(cacheless) * reps + len(cacheful) * len(bandwidths_mbps) * reps
        )
        cfg_idx = 0

        base_latency = float(self.config.wan_base_latency_ms)
        workers = int(self.config.ipfs_fetch_workers)

        def _record(metrics, bw, mode, q, uses_cache, rep):
            self.collector.record(
                metrics,
                extra={
                    "experiment": "hybrid",
                    "bandwidth_mbps": bw,
                    "cache_fraction": fixed_cache_frac,
                    "cache_type": "semantic" if uses_cache else "none",
                    "eviction_policy": eviction_policy if uses_cache else "none",
                    "workload_class": q["workload_class"],
                    "selectivity": 0,
                    "rep": rep,
                },
            )

        try:
            self.config.wan_simulate = True
            ref_bw = float(bandwidths_mbps[0])

            for rep in range(reps):
                rep_seed = measured_seed + rep

                for mode in cacheless:
                    cfg_idx += 1
                    self.reset_caches()
                    self.config.wan_bandwidth_mbps = ref_bw
                    logger.info(
                        "[Exp4-BW cfg %d/%d rep %d/%d] mode=%s (cacheless, "
                        "run once, replay across %d bw points)",
                        cfg_idx, total_configs, rep + 1, reps, mode,
                        len(bandwidths_mbps),
                    )
                    queries = self._build_stream(
                        rep_seed, num_queries,
                        initial_history=shared_history,
                    )
                    run_metrics = []
                    for q in queries:
                        _, m = self.engine.execute(
                            sql=q["sql"], table_name=q["table_name"],
                            mode=mode, query_id=q["query_id"],
                            stream_id=0, scale_factor=self.sf,
                        )
                        run_metrics.append((q, m))

                    for bw in bandwidths_mbps:
                        for q, m in run_metrics:
                            m_bw = copy.deepcopy(m)
                            m_bw.ipfs_fetch_time_ms = _rescale_fetch_ms(
                                m.shard_fetch_latencies_ms, base_latency,
                                ref_bw, float(bw), workers,
                            )
                            m_bw.e2e_latency_ms = (
                                m_bw.dag_traversal_time_ms
                                + m_bw.ipfs_fetch_time_ms
                                + m_bw.duckdb_exec_time_ms
                                + m_bw.decrypt_time_ms
                                + m_bw.z3_check_time_ms
                            )
                            _record(m_bw, bw, mode, q, uses_cache=False, rep=rep)

                for mode in cacheful:
                    for bw_idx, bw in enumerate(bandwidths_mbps):
                        cfg_idx += 1
                        self.config.wan_bandwidth_mbps = float(bw)
                        self.reset_caches()
                        self.engine.init_semantic_cache(cache_bytes, eviction_policy)

                        if num_warmup > 0:
                            self.config.wan_simulate = False
                            warmup_stream = self._build_stream(warmup_seed, num_warmup)
                            for wq in warmup_stream:
                                self.engine.execute(
                                    sql=wq["sql"], table_name=wq["table_name"],
                                    mode=mode, query_id=wq["query_id"],
                                )
                            self.engine.flush_admissions()
                            self.config.wan_simulate = True

                        logger.info(
                            "[Exp4-BW cfg %d/%d rep %d/%d] mode=%s, bw=%.0f Mbps, "
                            "cache=%d MB",
                            cfg_idx, total_configs, rep + 1, reps, mode, bw,
                            cache_bytes // (1024 * 1024),
                        )

                        queries = self._build_stream(
                            rep_seed, num_queries,
                            initial_history=shared_history,
                        )
                        hits = 0
                        for q in queries:
                            _, metrics = self.engine.execute(
                                sql=q["sql"], table_name=q["table_name"],
                                mode=mode, query_id=q["query_id"],
                                stream_id=0, scale_factor=self.sf,
                            )
                            _record(metrics, bw, mode, q, uses_cache=True, rep=rep)
                            if metrics.cache_disposition in (
                                "exact_hit", "containment_hit", "partial_hit"
                            ):
                                hits += 1

                        hit_rate = 100.0 * hits / max(1, num_queries)
                        logger.info(
                            "[Exp4-BW cfg %d/%d rep %d/%d] done — hit rate: "
                            "%d/%d (%.0f%%)",
                            cfg_idx, total_configs, rep + 1, reps, hits,
                            num_queries, hit_rate,
                        )
        finally:
            self.config.wan_bandwidth_mbps = original_bw
            self.config.wan_simulate = original_wan

    def _run_cache_fraction_sweep(self):
        cache_fractions: List[float] = self.exp_config.get(
            "cache_fractions", [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
        )
        modes: List[str] = self.exp_config.get(
            "modes", ["no_opt", "cache_only", "predicate_aware_sharding", "hybrid"]
        )
        eviction_policy: str = self.exp_config.get(
            "eviction_policy", "lru"
        )
        num_queries = self.get_param("num_queries", 300)

        warmup_cfg = self.bench_cfg.get("warmup", {}) or {}
        num_warmup = self.get_param("num_warmup_queries", warmup_cfg.get("num_warmup_queries", 30))
        warmup_seed = warmup_cfg.get("warmup_seed_offset", 10_000)

        cacheless_modes = {m for m in modes if m in ("no_opt", "predicate_aware_sharding")}
        cacheful_modes = [m for m in modes if m not in cacheless_modes]

        total_configs = len(cache_fractions) * len(cacheful_modes) \
            + len(cacheless_modes)
        cfg_idx = 0

        shared_history = None
        if num_warmup > 0:
            _, shared_history = self._build_stream(
                warmup_seed, num_warmup, return_history=True
            )
            logger.info(
                "[Exp4-CF] built shared query history from %d warmup queries",
                num_warmup,
            )

        for mode in cacheless_modes:
            cfg_idx += 1
            logger.info(
                "[Exp4 cfg %d/%d] mode=%s (cacheless)",
                cfg_idx, total_configs, mode,
            )
            self.reset_caches()

            queries = self._build_stream(
                self.config.random_seed, num_queries,
                initial_history=shared_history,
            )
            for q in queries:
                _, metrics = self.engine.execute(
                    sql=q["sql"],
                    table_name=q["table_name"],
                    mode=mode,
                    query_id=q["query_id"],
                    stream_id=0,
                    scale_factor=self.sf,
                )
                for frac in cache_fractions:
                    self.collector.record(
                        metrics,
                        extra={
                            "experiment": "hybrid",
                            "cache_fraction": frac,
                            "cache_type": "none",
                            "eviction_policy": "none",
                            "workload_class": q["workload_class"],
                            "selectivity": 0,
                        },
                    )

        for frac in cache_fractions:
            if frac <= 0.0:
                cache_bytes = 0
            else:
                cache_bytes = max(1024, int(self.total_data_bytes() * frac))

            for mode in cacheful_modes:
                cfg_idx += 1
                logger.info(
                    "[Exp4 cfg %d/%d] mode=%s, cache_fraction=%.2f (%d MB)",
                    cfg_idx, total_configs, mode, frac,
                    cache_bytes // (1024 * 1024),
                )

                self.reset_caches()
                if cache_bytes > 0:
                    self.engine.init_semantic_cache(
                        cache_bytes, eviction_policy
                    )
                    if num_warmup > 0:
                        warmup = self._build_stream(warmup_seed, num_warmup)
                        logger.info(
                            "  warmup: %d queries", len(warmup),
                        )
                        for wq in warmup:
                            self.engine.execute(
                                sql=wq["sql"],
                                table_name=wq["table_name"],
                                mode=mode,
                                query_id=wq["query_id"],
                            )
                        self.engine.flush_admissions()

                queries = self._build_stream(
                    self.config.random_seed, num_queries,
                    initial_history=shared_history,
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
                            "experiment": "hybrid",
                            "cache_fraction": frac,
                            "cache_type": (
                                "semantic" if cache_bytes > 0 else "none"
                            ),
                            "eviction_policy": (
                                eviction_policy if cache_bytes > 0 else "none"
                            ),
                            "workload_class": q["workload_class"],
                            "selectivity": 0,
                        },
                    )
                    if metrics.cache_disposition in ("exact_hit", "containment_hit", "partial_hit"):
                        hits += 1

                hit_rate = 100.0 * hits / max(1, num_queries)
                logger.info(
                    "[Exp4 cfg %d/%d] done — hit rate: %d/%d (%.0f%%)",
                    cfg_idx, total_configs, hits, num_queries, hit_rate,
                )
                self.reset_caches()

    def plot(self, csv_path: str, fig_dir: str):
        sweep_type = self.exp_config.get("sweep_type", "cache_fraction")
        if sweep_type == "bandwidth":
            from benchmark.plots.plot_hybrid import plot_bandwidth_all
            plot_bandwidth_all(csv_path, fig_dir)
        else:
            plot_all(csv_path, fig_dir)
