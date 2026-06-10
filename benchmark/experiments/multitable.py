import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

import duckdb

from benchmark.experiments.base import BaseExperiment
from benchmark.workload import generate_multitable_join_queries
from sievedb.engine.query_engine import QueryMetrics

logger = logging.getLogger(__name__)

TPCH_PAIR_SPECS: List[Dict] = [
    {
        "name": "lineitem_orders",
        "left":  {"table": "lineitem", "attrs": ["l_quantity", "l_extendedprice", "l_discount"]},
        "right": {"table": "orders",   "attrs": ["o_totalprice"]},
        "join_on": "l_orderkey = o_orderkey",
        "select": "COUNT(*) AS cnt, SUM(l_extendedprice) AS rev, AVG(o_totalprice) AS avg_op",
        "group_by": None,
    },
    {
        "name": "lineitem_partsupp",
        "left":  {"table": "lineitem", "attrs": ["l_extendedprice", "l_quantity", "l_discount"]},
        "right": {"table": "partsupp", "attrs": ["ps_supplycost", "ps_availqty"]},
        "join_on": "l_partkey = ps_partkey AND l_suppkey = ps_suppkey",
        "select": "COUNT(*) AS cnt, SUM(l_quantity * ps_supplycost) AS cost",
        "group_by": None,
    },
]

SSB_PAIR_SPECS: List[Dict] = [
    {
        "name": "lineorder_part",
        "left":  {"table": "lineorder", "attrs": ["lo_quantity", "lo_revenue", "lo_discount"]},
        "right": {"table": "part",      "attrs": ["p_retailprice", "p_size"]},
        "join_on": "lo_partkey = p_partkey",
        "select": "p_mfgr, SUM(lo_revenue) AS rev, COUNT(*) AS cnt",
        "group_by": "p_mfgr",
    },
    {
        "name": "lineorder_supplier",
        "left":  {"table": "lineorder", "attrs": ["lo_revenue", "lo_quantity", "lo_discount"]},
        "right": {"table": "supplier",  "attrs": ["s_acctbal"]},
        "join_on": "lo_suppkey = s_suppkey",
        "select": "COUNT(*) AS cnt, SUM(lo_revenue) AS rev",
        "group_by": None,
    },
]

def _combine_metrics(
    parts: List[QueryMetrics],
    join_exec_ms: float,
    query_id: int,
    sql: str,
    mode: str,
    scale_factor: int,
    result_rows: int,
) -> QueryMetrics:
    m = QueryMetrics(
        query_id=query_id,
        sql=sql,
        mode=mode,
        scale_factor=scale_factor,
    )
    for p in parts:
        m.shards_total += p.shards_total
        m.shards_pruned += p.shards_pruned
        m.shards_fetched += p.shards_fetched
        m.bytes_transferred += p.bytes_transferred

    m.dag_traversal_time_ms = max((p.dag_traversal_time_ms for p in parts), default=0.0)
    m.ipfs_fetch_time_ms    = max((p.ipfs_fetch_time_ms    for p in parts), default=0.0)
    m.duckdb_exec_time_ms   = max((p.duckdb_exec_time_ms   for p in parts), default=0.0)
    m.decrypt_time_ms       = max((p.decrypt_time_ms       for p in parts), default=0.0)
    m.z3_check_time_ms      = max((p.z3_check_time_ms      for p in parts), default=0.0)

    m.duckdb_exec_time_ms += join_exec_ms
    m.e2e_latency_ms = (
        m.dag_traversal_time_ms
        + m.ipfs_fetch_time_ms
        + m.duckdb_exec_time_ms
        + m.decrypt_time_ms
        + m.z3_check_time_ms
    )
    m.cache_disposition = "disabled"
    m.result_rows = result_rows
    if m.shards_total > 0:
        m.pruning_ratio = m.shards_pruned / m.shards_total
    return m

class MultiTablePushdownExperiment(BaseExperiment):

    name = "Multi-Table Pushdown"
    config_key = "experiment_multitable"
    file_prefix = "exp7_multitable"
    pair_specs: List[Dict] = TPCH_PAIR_SPECS

    def _resolve_pair_specs(self) -> List[Dict]:
        cfg = self.exp_config
        if "pair_specs" in cfg:
            return cfg["pair_specs"]
        if "pair_names" in cfg:
            wanted = set(cfg["pair_names"])
            return [p for p in self.pair_specs if p["name"] in wanted]
        return self.pair_specs

    def run(self):
        self.log_header()

        selectivities = self.exp_config.get(
            "selectivities", [0.01, 0.05, 0.10, 0.25, 0.50, 1.0]
        )
        n_per_bucket = int(self.exp_config.get("n_per_bucket", 5))
        seed = int(self.exp_config.get(
            "random_seed", self.global_config.get("random_seed", 42)
        ))
        modes = self.exp_config.get("modes", ["no_opt", "predicate_aware_sharding"])

        pair_specs = self._resolve_pair_specs()
        pair_specs = [
            p for p in pair_specs
            if p["left"]["table"] in self.tables and p["right"]["table"] in self.tables
        ]
        if not pair_specs:
            logger.warning("No applicable pair_specs for this dataset; skipping.")
            return

        queries = generate_multitable_join_queries(
            tables=self.tables,
            pair_specs=pair_specs,
            selectivities=selectivities,
            n_per_bucket=n_per_bucket,
            seed=seed,
        )
        logger.info(
            f"  Generated {len(queries)} multi-table queries "
            f"({len(pair_specs)} pairs × {len(selectivities)} sel × {n_per_bucket})"
        )

        warmed = set()
        for q in queries:
            for side, table in (("left_pred_sql", q["left_table"]),
                                ("right_pred_sql", q["right_table"])):
                if table in warmed:
                    continue
                self.engine.execute(
                    sql=q[side], table_name=table, mode="predicate_aware_sharding",
                )
                warmed.add(table)
        logger.info("  Warmup complete.")

        repetitions = int(self.exp_config.get("repetitions", 1))
        discard_first = bool(self.exp_config.get("discard_first", True))
        total_runs = repetitions + (1 if discard_first else 0)

        for mode in modes:
            for q in queries:
                for rep in range(total_runs):
                    combined = self._execute_join_query(q, mode)
                    if discard_first and rep == 0:
                        continue
                    self.collector.record(
                        combined,
                        extra={
                            "experiment": "multitable",
                            "selectivity": q["selectivity"],
                            "pair_name": q["pair_name"],
                            "left_table": q["left_table"],
                            "right_table": q["right_table"],
                            "left_attr": q["left_attr"],
                            "right_attr": q["right_attr"],
                            "n_tables": q["n_tables"],
                            "eviction_policy": "none",
                            "cache_fraction": 0,
                        },
                    )

    def _execute_join_query(self, q: Dict, mode: str) -> QueryMetrics:
        def _side(pred_sql: str, table: str):
            return self.engine.execute(
                sql=pred_sql, table_name=table, mode=mode,
                query_id=q["query_id"], scale_factor=self.sf,
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_left = pool.submit(_side, q["left_pred_sql"], q["left_table"])
            f_right = pool.submit(_side, q["right_pred_sql"], q["right_table"])
            left_arrow, left_metrics = f_left.result()
            right_arrow, right_metrics = f_right.result()

        duck = duckdb.connect()
        duck.register(q["left_table"], left_arrow)
        duck.register(q["right_table"], right_arrow)

        join_sql = (
            f"SELECT {q['select']} FROM {q['left_table']} "
            f"JOIN {q['right_table']} ON {q['join_on']}"
        )
        if q.get("group_by"):
            join_sql += f" GROUP BY {q['group_by']}"

        t0 = time.perf_counter()
        try:
            result = duck.execute(join_sql).fetch_arrow_table()
            result_rows = result.num_rows
        except Exception as exc:
            logger.warning(f"Join exec failed for q{q['query_id']}: {exc}")
            result_rows = 0
        join_exec_ms = (time.perf_counter() - t0) * 1000.0
        duck.close()

        return _combine_metrics(
            parts=[left_metrics, right_metrics],
            join_exec_ms=join_exec_ms,
            query_id=q["query_id"],
            sql=q["sql"],
            mode=mode,
            scale_factor=self.sf,
            result_rows=result_rows,
        )

    def plot(self, csv_path: str, fig_dir: str):
        import os
        from benchmark.plots.plot_multitable import plot_all
        if not csv_path or not os.path.exists(csv_path):
            import logging
            logging.getLogger(__name__).warning(
                f"Skipping plot: CSV not found: {csv_path}"
            )
            return
        plot_all(csv_path, fig_dir)

class MultiTablePushdownSSBExperiment(MultiTablePushdownExperiment):

    name = "Multi-Table Pushdown (SSB)"
    config_key = "experiment_multitable_ssb"
    file_prefix = "exp7_multitable_ssb"
    pair_specs: List[Dict] = SSB_PAIR_SPECS
