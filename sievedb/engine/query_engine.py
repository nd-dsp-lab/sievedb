import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from sievedb.blockchain import BlockchainClient
    from sievedb.wallet import SignedQueryRequest

import duckdb
import pyarrow as pa
import pyarrow.compute as pc

from sievedb.cache.kv_cache import KVCache
from sievedb.cache.semantic_cache import SemanticCache
from sievedb.cache.z3_checker import ContainmentResult
from sievedb.config import SieveDBConfig
from sievedb.crypto import ShardEncryptor
from sievedb.engine.plan import (
    PlanType,
    QueryPlan,
    apply_predicate_filter,
    build_plan,
    execute_merge,
)
from sievedb.engine.predicate import RangePredicate, parse_where_clause
from sievedb.ipfs_client import IPFSClient
from sievedb.reorganizer.dag_traversal import (
    TraversalMetrics,
    fetch_leaves,
    find_matching_leaves,
    traverse_dag,
    traverse_dag_metadata_only,
)

logger = logging.getLogger(__name__)

@dataclass
class QueryMetrics:
    query_id: int = 0
    stream_id: int = 0
    sql: str = ""
    mode: str = ""
    scale_factor: int = 1

    e2e_latency_ms: float = 0.0
    cache_disposition: str = "miss"
    z3_check_time_ms: float = 0.0

    shards_total: int = 0
    shards_pruned: int = 0
    shards_fetched: int = 0
    bytes_transferred: int = 0

    dag_traversal_time_ms: float = 0.0
    ipfs_fetch_time_ms: float = 0.0
    duckdb_exec_time_ms: float = 0.0
    decrypt_time_ms: float = 0.0

    cache_size_bytes: int = 0
    cache_entries: int = 0
    pruning_ratio: float = 0.0

    result_rows: int = 0
    shard_fetch_latencies_ms: List[float] = field(default_factory=list)

class HybridQueryEngine:

    def __init__(
        self,
        config: SieveDBConfig,
        ipfs: IPFSClient,
        root_cids: Dict[str, str],
        global_ranges: Optional[Dict[str, Dict[str, float]]] = None,
        blockchain: Optional["BlockchainClient"] = None,
    ):
        self.config = config
        self.ipfs = ipfs
        self.encryptor = ShardEncryptor(
            config.encryption_key, enabled=config.encryption_enabled,
        )
        self.root_cids = root_cids
        self.global_ranges = global_ranges or {}
        self.blockchain = blockchain

        self.semantic_cache: Optional[SemanticCache] = None
        self.kv_cache: Optional[KVCache] = None

        self._admission_pool = ThreadPoolExecutor(max_workers=4)

    def flush_admissions(self):
        self._admission_pool.shutdown(wait=True)
        self._admission_pool = ThreadPoolExecutor(max_workers=4)

    def init_semantic_cache(
        self,
        max_bytes: int,
        eviction_policy: str = "lru",
        kv_layer_fraction: Optional[float] = None,
    ):
        kv_fraction = (
            kv_layer_fraction if kv_layer_fraction is not None
            else self.config.kv_layer_fraction
        )
        kv_bytes = int(max_bytes * kv_fraction)
        sem_bytes = max_bytes - kv_bytes

        self.kv_cache = KVCache(max_bytes=kv_bytes)

        flat_ranges = {}
        for table_ranges in self.global_ranges.values():
            flat_ranges.update(table_ranges)

        self.semantic_cache = SemanticCache(
            max_bytes=sem_bytes,
            eviction_policy=eviction_policy,
            global_ranges=flat_ranges,
        )

    def init_kv_cache(self, max_bytes: int):
        self.kv_cache = KVCache(max_bytes=max_bytes)
        self.semantic_cache = None

    def execute(
        self,
        sql: str,
        table_name: str,
        mode: str = "hybrid",
        query_id: int = 0,
        stream_id: int = 0,
        scale_factor: int = 1,
        signed_request: Optional["SignedQueryRequest"] = None,
    ) -> Tuple[pa.Table, QueryMetrics]:
        if signed_request is not None:
            if self.blockchain is None:
                raise RuntimeError(
                    "signed_request given but engine has no blockchain client; "
                    "pass blockchain=... to HybridQueryEngine"
                )
            from sievedb.wallet import verify_signed_query
            from sievedb.engine.access_control import (
                rewrite_query_with_access_control,
            )
            if signed_request.sql != sql or signed_request.table_name != table_name:
                raise PermissionError(
                    "signed_request (sql, table_name) does not match the "
                    "(sql, table_name) being executed"
                )
            signer = verify_signed_query(signed_request)
            policies = self.blockchain.get_access_policies(table_name, signer)
            sql = rewrite_query_with_access_control(sql, table_name, policies)

        metrics = QueryMetrics(
            query_id=query_id,
            stream_id=stream_id,
            sql=sql,
            mode=mode,
            scale_factor=scale_factor,
        )

        start = time.perf_counter()

        query_pred = parse_where_clause(sql, table_name)

        if mode == "no_opt":
            result = self._execute_no_opt(table_name, sql, query_pred, metrics)
        elif mode == "cache_only":
            result = self._execute_cache_only(table_name, sql, query_pred, metrics)
        elif mode in ("predicate_aware_sharding", "pushdown_only"):
            result = self._execute_predicate_aware_sharding(table_name, sql, query_pred, metrics)
        elif mode == "hybrid":
            result = self._execute_hybrid(table_name, sql, query_pred, metrics)
        elif mode == "kv_cache":
            result = self._execute_kv_cache(table_name, sql, query_pred, metrics)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        wall_clock_ms = (time.perf_counter() - start) * 1000

        if self.config.wan_simulate:
            metrics.e2e_latency_ms = (
                metrics.dag_traversal_time_ms
                + metrics.ipfs_fetch_time_ms
                + metrics.duckdb_exec_time_ms
                + metrics.decrypt_time_ms
                + metrics.z3_check_time_ms
            )
        else:
            metrics.e2e_latency_ms = wall_clock_ms

        metrics.result_rows = result.num_rows if result is not None else 0

        if self.semantic_cache:
            metrics.cache_size_bytes = self.semantic_cache.size_bytes
            metrics.cache_entries = self.semantic_cache.num_entries

        if metrics.shards_total > 0:
            metrics.pruning_ratio = metrics.shards_pruned / metrics.shards_total

        logger.info(
            f"Q{query_id} [{mode}]: {metrics.e2e_latency_ms:.0f}ms, "
            f"cache={metrics.cache_disposition}, "
            f"fetched={metrics.shards_fetched}/{metrics.shards_total} shards, "
            f"rows={metrics.result_rows}"
        )

        return result, metrics

    def _execute_no_opt(
        self, table_name: str, sql: str, pred: RangePredicate, metrics: QueryMetrics
    ) -> pa.Table:
        metrics.cache_disposition = "disabled"

        root_cid = self.root_cids.get(table_name)
        if not root_cid:
            return pa.table({})

        empty_pred = {}
        tables, trav_metrics = traverse_dag(
            root_cid, empty_pred, self.ipfs, self.encryptor, self.config
        )

        trav_metrics.ipfs_fetch_time_ms += trav_metrics.dag_traversal_time_ms
        trav_metrics.dag_traversal_time_ms = 0.0
        self._copy_traversal_metrics(trav_metrics, metrics)

        if tables:
            combined = pa.concat_tables(tables)
            result = self._execute_sql(combined, sql, table_name, metrics)
            return result
        return pa.table({})

    def _execute_predicate_aware_sharding(
        self, table_name: str, sql: str, pred: RangePredicate, metrics: QueryMetrics
    ) -> pa.Table:
        metrics.cache_disposition = "disabled"

        root_cid = self.root_cids.get(table_name)
        if not root_cid:
            return pa.table({})

        tables, trav_metrics = traverse_dag(
            root_cid, pred.to_dict(), self.ipfs, self.encryptor, self.config
        )

        self._copy_traversal_metrics(trav_metrics, metrics)

        if tables:
            combined = pa.concat_tables(tables)
            result = self._execute_sql(combined, sql, table_name, metrics)
            return result
        return pa.table({})

    def _execute_cache_only(
        self, table_name: str, sql: str, pred: RangePredicate, metrics: QueryMetrics
    ) -> pa.Table:
        if not self.semantic_cache:
            return self._execute_no_opt(table_name, sql, pred, metrics)

        if self.kv_cache is not None:
            l1_cached = self.kv_cache.lookup(sql)
            if l1_cached is not None:
                metrics.cache_disposition = "exact_hit"
                return l1_cached

        cached_data, check_result = self.semantic_cache.lookup(pred, table_name)
        metrics.z3_check_time_ms = check_result.z3_time_ms

        if check_result.disposition == ContainmentResult.FULL_HIT:
            metrics.cache_disposition = "containment_hit"
            filtered = apply_predicate_filter(cached_data, pred)
            result = self._execute_sql(filtered, sql, table_name, metrics)
            if self.kv_cache is not None:
                self.kv_cache.admit(sql, result)
            return result

        else:
            metrics.cache_disposition = "miss"
            root_cid = self.root_cids.get(table_name)
            if not root_cid:
                return pa.table({})

            empty_pred = {}
            tables, trav_metrics = traverse_dag(
                root_cid, empty_pred, self.ipfs, self.encryptor, self.config
            )
            self._copy_traversal_metrics(trav_metrics, metrics)

            if tables:
                combined = pa.concat_tables(tables)
                result = self._execute_sql(combined, sql, table_name, metrics)
                self._admit_to_cache(
                    table_name, pred, combined,
                    fetch_cost=trav_metrics.ipfs_fetch_time_ms,
                    reuse_potential=pred.volume(
                        self.global_ranges.get(table_name, {})
                    ),
                )
                if self.kv_cache is not None:
                    self.kv_cache.admit(sql, result)
                return result
            return pa.table({})

    def _execute_hybrid(
        self, table_name: str, sql: str, pred: RangePredicate, metrics: QueryMetrics
    ) -> pa.Table:
        root_cid = self.root_cids.get(table_name)
        if not root_cid:
            return pa.table({})

        if self.kv_cache is not None:
            l1_cached = self.kv_cache.lookup(sql)
            if l1_cached is not None:
                metrics.cache_disposition = "exact_hit"
                return l1_cached

        cached_data = None
        residual_boxes = None

        if self.semantic_cache:
            cached_data, check_result = self.semantic_cache.lookup(pred, table_name)
            metrics.z3_check_time_ms = check_result.z3_time_ms

            if check_result.disposition == ContainmentResult.FULL_HIT:
                metrics.cache_disposition = "containment_hit"
                filtered = apply_predicate_filter(cached_data, pred)
                result = self._execute_sql(filtered, sql, table_name, metrics)
                if self.kv_cache is not None:
                    self.kv_cache.admit(sql, result)
                return result

            elif check_result.disposition == ContainmentResult.PARTIAL_HIT:
                if (
                    check_result.coverage_ratio >= self.config.partial_hit_min_coverage
                    and check_result.residual
                ):
                    metrics.cache_disposition = "partial_hit"
                    residual_boxes = check_result.residual
                else:
                    metrics.cache_disposition = "miss"
                    cached_data = None
            else:
                metrics.cache_disposition = "miss"
        else:
            metrics.cache_disposition = "disabled"

        pushdown_parts = []

        if residual_boxes:
            all_leaves = {}
            leaf_to_boxes = {}
            combined_trav = TraversalMetrics()

            for box_pred in residual_boxes:
                leaves, trav_metrics = find_matching_leaves(
                    root_cid, box_pred.to_dict(), self.ipfs
                )
                combined_trav.shards_total += trav_metrics.shards_total
                combined_trav.shards_pruned += trav_metrics.shards_pruned
                combined_trav.dag_traversal_time_ms += trav_metrics.dag_traversal_time_ms

                for leaf in leaves:
                    dcid = leaf["data_cid"]
                    all_leaves[dcid] = leaf
                    leaf_to_boxes.setdefault(dcid, []).append(box_pred)

            unique_total = combined_trav.shards_total
            unique_fetched = len(all_leaves)
            unique_pruned = unique_total - unique_fetched

            if all_leaves:
                shard_map, fetch_metrics = fetch_leaves(
                    list(all_leaves.values()),
                    self.ipfs, self.encryptor, self.config,
                )

                metrics.shards_total += unique_total
                metrics.shards_pruned += unique_pruned
                metrics.shards_fetched += fetch_metrics.shards_fetched
                metrics.bytes_transferred += fetch_metrics.bytes_transferred
                metrics.dag_traversal_time_ms += combined_trav.dag_traversal_time_ms
                metrics.ipfs_fetch_time_ms += fetch_metrics.ipfs_fetch_time_ms
                metrics.decrypt_time_ms += fetch_metrics.decrypt_time_ms
                metrics.shard_fetch_latencies_ms.extend(
                    fetch_metrics.shard_fetch_latencies_ms
                )

                for box_pred in residual_boxes:
                    box_tables = []
                    for dcid, leaf in all_leaves.items():
                        if box_pred in leaf_to_boxes.get(dcid, []):
                            box_tables.append(shard_map[dcid])
                    if box_tables:
                        combined = pa.concat_tables(box_tables)
                        filtered = apply_predicate_filter(combined, box_pred)
                        pushdown_parts.append((box_pred, filtered))
        else:
            tables, trav_metrics = traverse_dag(
                root_cid, pred.to_dict(),
                self.ipfs, self.encryptor, self.config
            )
            self._copy_traversal_metrics(trav_metrics, metrics)
            if tables:
                combined = pa.concat_tables(tables)
                pushdown_parts.append((pred, combined))

        pushdown_data = None
        if pushdown_parts:
            pushdown_tables = [data for _, data in pushdown_parts]
            pushdown_data = pa.concat_tables(pushdown_tables)

        if cached_data is not None and residual_boxes is not None:
            cache_filtered = apply_predicate_filter(cached_data, pred)
            if pushdown_data is not None:
                common = [c for c in cache_filtered.column_names
                          if c in pushdown_data.column_names]
                cache_filtered = cache_filtered.select(common)
                pushdown_data = pushdown_data.select(common)
            result = execute_merge(cache_filtered, pushdown_data, sql, table_name)
        elif pushdown_data is not None:
            result = self._execute_sql(pushdown_data, sql, table_name, metrics)
        else:
            result = pa.table({})

        if self.semantic_cache:
            total_fetch_ms = metrics.ipfs_fetch_time_ms
            n_parts = max(len(pushdown_parts), 1)
            for box_pred, box_data in pushdown_parts:
                self._admit_to_cache(
                    table_name, box_pred, box_data,
                    fetch_cost=total_fetch_ms / n_parts,
                    reuse_potential=box_pred.volume(
                        self.global_ranges.get(table_name, {})
                    ),
                )

        if self.kv_cache is not None:
            self.kv_cache.admit(sql, result)

        return result

    def _execute_kv_cache(
        self, table_name: str, sql: str, pred: RangePredicate, metrics: QueryMetrics
    ) -> pa.Table:
        if not self.kv_cache:
            return self._execute_predicate_aware_sharding(table_name, sql, pred, metrics)

        cached = self.kv_cache.lookup(sql)
        if cached is not None:
            metrics.cache_disposition = "exact_hit"
            return cached

        metrics.cache_disposition = "miss"

        root_cid = self.root_cids.get(table_name)
        if not root_cid:
            return pa.table({})

        tables, trav_metrics = traverse_dag(
            root_cid, pred.to_dict(), self.ipfs, self.encryptor, self.config
        )
        self._copy_traversal_metrics(trav_metrics, metrics)

        if tables:
            combined = pa.concat_tables(tables)
            result = self._execute_sql(combined, sql, table_name, metrics)
            self.kv_cache.admit(sql, result)
            return result
        return pa.table({})

    def _execute_sql(
        self, data: pa.Table, sql: str, table_name: str, metrics: QueryMetrics
    ) -> pa.Table:
        t0 = time.perf_counter()
        conn = duckdb.connect()
        conn.register(table_name, data)
        try:
            result = conn.execute(sql).fetch_arrow_table()
        except Exception as e:
            logger.warning(f"DuckDB exec failed: {e}")
            result = data
        finally:
            conn.close()
        metrics.duckdb_exec_time_ms += (time.perf_counter() - t0) * 1000
        return result

    @staticmethod
    def _compute_data_bounds(
        data: pa.Table, query_pred: RangePredicate
    ) -> RangePredicate:
        bounds = RangePredicate(table_name=query_pred.table_name)
        for attr in query_pred.ranges:
            if attr not in data.column_names:
                bounds.ranges[attr] = query_pred.ranges[attr]
                continue
            col = pc.cast(data.column(attr), pa.float64())
            col_min = pc.min(col).as_py()
            col_max = pc.max(col).as_py()
            if col_min is not None and col_max is not None:
                bounds.add_bound(attr, lower=float(col_min), upper=float(col_max))
            else:
                bounds.ranges[attr] = query_pred.ranges[attr]
        return bounds

    def _admit_to_cache(
        self, table_name: str, pred: RangePredicate, data: pa.Table,
        fetch_cost: float = 0.0, reuse_potential: float = 0.0,
    ):
        if not self.semantic_cache or data.num_rows == 0:
            return

        self.semantic_cache.admit(
            table_name=table_name,
            predicate=pred,
            data=data,
            fetch_cost=fetch_cost,
            reuse_potential=reuse_potential,
        )

    def _copy_traversal_metrics(
        self, trav: TraversalMetrics, metrics: QueryMetrics
    ):
        metrics.shards_total += trav.shards_total
        metrics.shards_pruned += trav.shards_pruned
        metrics.shards_fetched += trav.shards_fetched
        metrics.bytes_transferred += trav.bytes_transferred
        metrics.dag_traversal_time_ms += trav.dag_traversal_time_ms
        metrics.ipfs_fetch_time_ms += trav.ipfs_fetch_time_ms
        metrics.decrypt_time_ms += trav.decrypt_time_ms
        metrics.shard_fetch_latencies_ms.extend(trav.shard_fetch_latencies_ms)
