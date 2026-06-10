import logging
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional

import pyarrow as pa

from benchmark.metrics import MetricsCollector
from benchmark.workload import generate_query_stream
from sievedb.config import SieveDBConfig
from sievedb.engine.query_engine import HybridQueryEngine

logger = logging.getLogger(__name__)

class BaseExperiment(ABC):

    name: str
    config_key: str
    file_prefix: str
    needs_base_ingest: bool = True

    def __init__(
        self,
        engine: HybridQueryEngine,
        tables: Dict[str, pa.Table],
        collector: MetricsCollector,
        config: SieveDBConfig,
        sf: int,
        bench_cfg: Dict[str, Any],
        **kwargs,
    ):
        self.engine = engine
        self.tables = tables
        self.collector = collector
        self.config = config
        self.sf = sf
        self.bench_cfg = bench_cfg or {}
        self.kwargs = kwargs
        self._apply_engine_overrides()

    @property
    def scale_factor(self) -> int:
        return self.get_param("scale_factor", self.sf)

    @property
    def exp_config(self) -> Dict[str, Any]:
        return self.bench_cfg.get(self.config_key, {})

    @property
    def global_config(self) -> Dict[str, Any]:
        return self.bench_cfg.get("global", {})

    def _apply_engine_overrides(self):
        exp = self.exp_config
        if "target_shard_size_kb" in exp:
            self.config.target_shard_size = int(exp["target_shard_size_kb"] * 1024)
        if "dag_branching_factor" in exp:
            self.config.dag_branching_factor = exp["dag_branching_factor"]

    def get_param(self, key: str, default=None):
        exp = self.exp_config
        if key in exp:
            return exp[key]
        return self.global_config.get(key, default)

    def output_filename(self) -> str:
        return f"{self.file_prefix}_sf{self.sf}.csv"

    def run_warmup(self, mode: str, templates=None):
        warmup_cfg = self.bench_cfg.get("warmup", {})
        num_warmup = self.get_param("num_warmup_queries", warmup_cfg.get("num_warmup_queries", 30))
        warmup_overlap = warmup_cfg.get("warmup_overlap_ratio", 0.6)
        warmup_seed_offset = warmup_cfg.get("warmup_seed_offset", 10000)

        if num_warmup <= 0:
            return

        logger.info(
            f"  Warmup: running {num_warmup} queries (overlap={warmup_overlap})..."
        )
        warmup_queries = generate_query_stream(
            self.tables,
            num_queries=num_warmup,
            seed=warmup_seed_offset,
            overlap_ratio=warmup_overlap,
            templates=templates,
        )
        for i, q in enumerate(warmup_queries):
            self.engine.execute(
                sql=q["sql"],
                table_name=q["table_name"],
                mode=mode,
                query_id=i,
            )
            if (i + 1) % 10 == 0:
                logger.info(f"  Warmup progress: {i + 1}/{num_warmup}")
        self.engine.flush_admissions()
        logger.info("  Warmup complete.")

    def reset_caches(self):
        self.engine._admission_pool.shutdown(wait=True)
        from concurrent.futures import ThreadPoolExecutor
        self.engine._admission_pool = ThreadPoolExecutor(max_workers=4)

        self.engine.semantic_cache = None
        self.engine.kv_cache = None

    def total_data_bytes(self) -> int:
        return sum(t.nbytes for t in self.tables.values())

    def log_header(self):
        logger.info("=" * 60)
        logger.info(f"EXPERIMENT: {self.name}")
        logger.info("=" * 60)

    @abstractmethod
    def run(self):
        pass

    @abstractmethod
    def plot(self, csv_path: str, fig_dir: str):
        pass
