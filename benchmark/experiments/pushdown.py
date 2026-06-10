import logging

from benchmark.experiments.base import BaseExperiment
from benchmark.workload import generate_selectivity_queries
from benchmark.plots.plot_pushdown import plot_all

logger = logging.getLogger(__name__)

class PushdownExperiment(BaseExperiment):
    name = "Pushdown Benefits"
    config_key = "experiment_pushdown"
    file_prefix = "exp1_pushdown"

    def run(self):
        self.log_header()

        selectivities = self.exp_config.get(
            "selectivities", [0.01, 0.05, 0.10, 0.25, 0.50, 1.0]
        )

        dataset_obj = self.kwargs.get("dataset")
        dataset_name = type(dataset_obj).__name__.lower().replace("dataset", "") if dataset_obj else ""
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
        elif dataset_obj is not None:
            meta = dataset_obj.get_table_metadata().get(table_name)
            partition_attrs = meta.partition_attrs[:2] if meta else None
        else:
            partition_attrs = None

        queries = generate_selectivity_queries(
            self.tables, table_name, attr, selectivities,
            partition_attrs=partition_attrs,
        )

        logger.info("  Warmup: populating DAG metadata cache...")
        self.engine.execute(
            sql=queries[0]["sql"],
            table_name=queries[0]["table_name"],
            mode="predicate_aware_sharding",
        )
        logger.info("  Warmup complete.")

        repetitions = int(self.exp_config.get("repetitions", 3))
        discard_first = bool(self.exp_config.get("discard_first", True))
        total_runs = repetitions + (1 if discard_first else 0)

        for mode in self.exp_config.get("modes", ["no_opt", "predicate_aware_sharding"]):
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
                            "experiment": "pushdown",
                            "selectivity": q.get("selectivity", 0),
                            "eviction_policy": "none",
                            "cache_fraction": 0,
                        },
                    )

    def plot(self, csv_path: str, fig_dir: str):
        pass

class PushdownSSBExperiment(PushdownExperiment):

    name = "Pushdown Benefits (SSB)"
    config_key = "experiment_pushdown_ssb"
    file_prefix = "exp1_pushdown_ssb"

    def run(self):
        table_name = self.exp_config.get("table_name", "lineorder")
        if table_name not in self.tables:
            logger.warning(
                f"Table '{table_name}' not in current dataset; skipping {self.name}."
            )
            return
        super().run()
