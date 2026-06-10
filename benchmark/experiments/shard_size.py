import logging

from benchmark.experiments.base import BaseExperiment
from benchmark.workload import generate_selectivity_queries

logger = logging.getLogger(__name__)

class ShardSizeSweepExperiment(BaseExperiment):
    name = "Shard-Size Sweep"
    config_key = "experiment_shard_size"
    file_prefix = "exp8_shard_size"
    needs_base_ingest = False

    def run(self):
        self.log_header()

        sizes_kb = self.exp_config.get(
            "shard_sizes_kb", [256, 1024, 4096, 16384, 65536]
        )
        selectivities = self.exp_config.get(
            "selectivities", [0.01, 0.10, 1.0]
        )
        modes = self.exp_config.get("modes", ["predicate_aware_sharding"])
        repetitions = int(self.exp_config.get("repetitions", 3))
        discard_first = bool(self.exp_config.get("discard_first", True))
        total_runs = repetitions + (1 if discard_first else 0)

        dataset_obj = self.kwargs.get("dataset")
        cluster = self.kwargs.get("cluster")
        if dataset_obj is None or cluster is None:
            logger.error("ShardSizeSweep needs dataset and cluster kwargs.")
            return

        dataset_name = type(dataset_obj).__name__.lower().replace("dataset", "")
        overrides = self.exp_config.get("dataset_overrides", {}).get(dataset_name, {})
        table_name = overrides.get("table_name", self.exp_config.get("table_name", "lineitem"))
        attr = overrides.get("attr", self.exp_config.get("attr", "l_quantity"))

        if table_name not in self.tables:
            logger.warning(
                f"Table '{table_name}' not in current dataset; skipping {self.name}."
            )
            return

        if "partition_attrs" in self.exp_config:
            partition_attrs = self.exp_config["partition_attrs"]
        else:
            meta = dataset_obj.get_table_metadata().get(table_name)
            partition_attrs = meta.partition_attrs[:2] if meta else None

        queries = generate_selectivity_queries(
            self.tables, table_name, attr, selectivities,
            partition_attrs=partition_attrs,
        )

        blockchain = self.engine.blockchain if hasattr(self.engine, "blockchain") else None
        blockchain = self.kwargs.get("blockchain", blockchain)
        if blockchain is None:
            from sievedb.blockchain import BlockchainClient
            blockchain = BlockchainClient(self.config)

        table = self.tables[table_name]

        for kb in sizes_kb:
            self.config.target_shard_size = int(kb) * 1024
            logger.info(f"── Shard size = {kb} KB ──")
            logger.info(f"  Re-ingesting '{table_name}'...")
            root_cid, ingest_s = dataset_obj.ingest_table(
                table_name, table, cluster, blockchain, self.config,
            )
            self.engine.root_cids[table_name] = root_cid
            logger.info(f"  Ingested in {ingest_s:.1f}s, root={root_cid[:16]}...")

            self.engine.execute(
                sql=queries[0]["sql"],
                table_name=queries[0]["table_name"],
                mode="predicate_aware_sharding",
            )

            for mode in modes:
                for q in queries:
                    for rep in range(total_runs):
                        _, metrics = self.engine.execute(
                            sql=q["sql"],
                            table_name=q["table_name"],
                            mode=mode,
                            query_id=q["query_id"],
                            scale_factor=self.sf,
                        )
                        if discard_first and rep == 0:
                            continue
                        self.collector.record(
                            metrics,
                            extra={
                                "experiment": "shard_size",
                                "selectivity": q.get("selectivity", 0),
                                "shard_size_kb": int(kb),
                                "table_name": table_name,
                                "eviction_policy": "none",
                                "cache_fraction": 0,
                            },
                        )

    def plot(self, csv_path: str, fig_dir: str):
        import os
        from benchmark.plots.plot_shard_size import plot_all
        if not csv_path or not os.path.exists(csv_path):
            logger.warning(f"Skipping plot: CSV not found: {csv_path}")
            return
        plot_all(csv_path, fig_dir)
