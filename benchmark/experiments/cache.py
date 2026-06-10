import logging

import pyarrow as pa

from benchmark.datasets.tpch import TPCH_TABLES_1D
from benchmark.experiments.base import BaseExperiment
from benchmark.workload import OLAP_AGGREGATION_QUERIES, generate_query_stream
from benchmark.plots.plot_cache import plot_all
from sievedb.reorganizer.partitioner import partition_table
from sievedb.reorganizer.dag_builder import build_dag

logger = logging.getLogger(__name__)

class CacheExperiment(BaseExperiment):
    name = "Semantic Cache vs. KV Cache"
    config_key = "experiment_cache"
    file_prefix = "exp2_cache"
    needs_base_ingest = False

    def _ingest_1d(self):
        cluster = self.kwargs["cluster"]
        config = self.config

        new_root_cids = {}
        new_global_ranges = {}

        for table_name, table in self.tables.items():
            meta = TPCH_TABLES_1D.get(table_name)
            if meta is None:
                continue

            logger.info(
                f"[Exp2] Re-ingesting '{table_name}' with 1D partition "
                f"on {meta.partition_attrs}"
            )
            shards = partition_table(
                table, meta.partition_attrs, config.target_shard_size
            )
            root_cid = build_dag(shards, cluster, config)
            new_root_cids[table_name] = root_cid

            ranges = {}
            for attr in meta.partition_attrs:
                col = table.column(attr)
                col_min = float(pa.compute.min(col).as_py())
                col_max = float(pa.compute.max(col).as_py())
                ranges[attr] = col_max - col_min if col_max > col_min else 1.0
            new_global_ranges[table_name] = ranges

            logger.info(
                f"[Exp2] '{table_name}': {len(shards)} shards (1D), "
                f"root={root_cid}"
            )

        return new_root_cids, new_global_ranges

    def run(self):
        self.log_header()

        original_root_cids = dict(self.engine.root_cids)
        original_global_ranges = dict(self.engine.global_ranges)

        new_root_cids, new_global_ranges = self._ingest_1d()
        self.engine.root_cids.update(new_root_cids)
        self.engine.global_ranges.update(new_global_ranges)

        logger.info(
            f"[Exp2] Switched to 1D partitions for "
            f"{list(new_root_cids.keys())}"
        )

        try:
            self._run_experiment()
        finally:
            self.engine.root_cids = original_root_cids
            self.engine.global_ranges = original_global_ranges
            logger.info("[Exp2] Restored original partition root CIDs")

    def _run_experiment(self):
        cache_fractions = self.exp_config.get("cache_fractions", [0.05, 0.10, 0.20, 0.50])
        cache_types = self.exp_config.get("cache_types", ["semantic", "kv"])
        overlap_ratio = self.get_param("overlap_ratio", 0.7)
        num_queries = self.get_param("num_queries", 500)
        cross_agg_ratio = self.exp_config.get("cross_aggregate_ratio", 0.6)
        kv_layer_fraction = self.exp_config.get(
            "kv_layer_fraction", self.config.kv_layer_fraction
        )

        self.config.partial_hit_min_coverage = self.exp_config.get(
            "partial_hit_min_coverage", self.config.partial_hit_min_coverage
        )

        total_configs = len(cache_fractions) * len(cache_types)
        total_queries_all = total_configs * num_queries
        queries_done = 0
        config_idx = 0

        for frac in cache_fractions:
            cache_bytes = int(self.total_data_bytes() * frac)

            for cache_type in cache_types:
                config_idx += 1
                logger.info(
                    f"[Exp2 config {config_idx}/{total_configs}] "
                    f"cache_type={cache_type}, fraction={frac:.0%}, "
                    f"budget={cache_bytes // (1024 * 1024)}MB"
                )

                if cache_type == "semantic":
                    self.engine.init_semantic_cache(
                        cache_bytes, "lru",
                        kv_layer_fraction=kv_layer_fraction,
                    )
                    mode = "hybrid"
                    logger.info(
                        f"  Two-layer cache: L1 KV="
                        f"{int(cache_bytes * kv_layer_fraction) // (1024 * 1024)}MB, "
                        f"L2 semantic="
                        f"{(cache_bytes - int(cache_bytes * kv_layer_fraction)) // (1024 * 1024)}MB"
                    )
                else:
                    self.engine.init_kv_cache(cache_bytes)
                    mode = "kv_cache"

                self.run_warmup(mode, templates=OLAP_AGGREGATION_QUERIES)

                hits = 0
                queries = generate_query_stream(
                    self.tables,
                    num_queries=num_queries,
                    seed=self.config.random_seed,
                    overlap_ratio=overlap_ratio,
                    templates=OLAP_AGGREGATION_QUERIES,
                    cross_aggregate_ratio=cross_agg_ratio,
                )
                logger.info(
                    f"  Running {num_queries} queries — "
                    f"overall {queries_done}/{total_queries_all} done "
                    f"({100 * queries_done // total_queries_all if total_queries_all else 0}%)"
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
                    self.collector.record(
                        metrics,
                        extra={
                            "experiment": "cache",
                            "cache_type": cache_type,
                            "cache_fraction": frac,
                            "eviction_policy": "lru",
                            "selectivity": 0,
                        },
                    )
                    queries_done += 1
                    if metrics.cache_disposition in ("full_hit", "partial_hit"):
                        hits += 1

                    if queries_done % 50 == 0:
                        hit_rate = 100 * hits / (q["query_id"] + 1)
                        logger.info(
                            f"  Progress: Q{q['query_id']+1}/{num_queries}, "
                            f"hit rate: {hits}/{q['query_id']+1} ({hit_rate:.0f}%) | "
                            f"overall: {queries_done}/{total_queries_all} "
                            f"({100 * queries_done // total_queries_all}%)"
                        )

                hit_rate = 100 * hits / num_queries if num_queries else 0
                logger.info(
                    f"[Exp2 config {config_idx}/{total_configs}] complete — "
                    f"final hit rate: {hits}/{num_queries} ({hit_rate:.0f}%)"
                )

                self.reset_caches()

    def plot(self, csv_path: str, fig_dir: str):
        plot_all(csv_path, fig_dir)
