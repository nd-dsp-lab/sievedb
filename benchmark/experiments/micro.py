import logging

from benchmark.experiments.base import BaseExperiment
from benchmark.workload import generate_query_stream
from benchmark.plots.plot_micro import plot_all

logger = logging.getLogger(__name__)

class MicroExperiment(BaseExperiment):
    name = "Micro-benchmarks"
    config_key = "experiment_micro"
    file_prefix = "exp6_micro"

    def run(self):
        self.log_header()

        total_bytes = self.total_data_bytes()

        for n_entries in self.exp_config.get("n_cache_entries", [10, 50, 100, 200, 500]):
            self.engine.init_semantic_cache(total_bytes, "lru")

            queries = generate_query_stream(
                self.tables,
                num_queries=n_entries,
                seed=12345,
                overlap_ratio=0.0,
            )
            for q in queries:
                self.engine.execute(q["sql"], q["table_name"], mode="hybrid")

            test_q = generate_query_stream(
                self.tables, num_queries=1, seed=99999, overlap_ratio=0.5
            )[0]
            _, metrics = self.engine.execute(
                test_q["sql"],
                test_q["table_name"],
                mode="hybrid",
                scale_factor=self.sf,
            )
            self.collector.record(
                metrics,
                extra={
                    "experiment": "micro_z3",
                    "n_cache_entries": n_entries,
                    "eviction_policy": "lru",
                    "cache_fraction": 1.0,
                    "cache_type": "semantic",
                    "selectivity": 0,
                },
            )

            self.engine.semantic_cache = None

    def plot(self, csv_path: str, fig_dir: str):
        plot_all(csv_path, fig_dir)
