import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

from sievedb.config import SieveDBConfig
from sievedb.crypto import ShardEncryptor
from sievedb.ipfs_client import IPFSClient
from sievedb.reorganizer.partitioner import BoundingBox

logger = logging.getLogger(__name__)

@dataclass
class TraversalMetrics:
    shards_total: int = 0
    shards_pruned: int = 0
    shards_fetched: int = 0
    bytes_transferred: int = 0
    dag_traversal_time_ms: float = 0.0
    ipfs_fetch_time_ms: float = 0.0
    decrypt_time_ms: float = 0.0
    shard_fetch_latencies_ms: List[float] = field(default_factory=list)

def _ranges_overlap(
    node_ranges: Dict, predicate: Dict[str, Tuple[float, float]]
) -> bool:
    for attr, (p_lo, p_hi) in predicate.items():
        if attr in node_ranges:
            n_lo = node_ranges[attr]["min"]
            n_hi = node_ranges[attr]["max"]
            if p_lo > n_hi or p_hi < n_lo:
                return False
    return True

def _count_leaves(node: Dict, ipfs: IPFSClient) -> int:
    if node.get("type") == "leaf":
        return 1
    count = 0
    for child_cid in node.get("children", []):
        child = ipfs.dag_get(child_cid)
        count += _count_leaves(child, ipfs)
    return count

def traverse_dag(
    root_cid: str,
    predicate: Dict[str, Tuple[float, float]],
    ipfs: IPFSClient,
    encryptor: ShardEncryptor,
    config: SieveDBConfig,
) -> Tuple[List[pa.Table], TraversalMetrics]:
    metrics = TraversalMetrics()
    matching_leaves = []
    traversal_start = time.perf_counter()

    def _traverse(cid: str):
        node = ipfs.dag_get(cid)

        if node.get("type") == "leaf":
            metrics.shards_total += 1
            if _ranges_overlap(node["ranges"], predicate):
                matching_leaves.append(node)
            else:
                metrics.shards_pruned += 1
            return

        node_ranges = node.get("ranges", {})
        children = node.get("children", [])

        if not _ranges_overlap(node_ranges, predicate):
            subtree_leaves = _count_pruned_leaves(node, ipfs)
            metrics.shards_total += subtree_leaves
            metrics.shards_pruned += subtree_leaves
            return

        with ThreadPoolExecutor(max_workers=config.dag_traversal_workers) as pool:
            child_futures = []
            for child_cid in children:
                child_futures.append(pool.submit(_check_and_traverse, child_cid))
            for fut in as_completed(child_futures):
                fut.result()

    def _check_and_traverse(cid: str):
        node = ipfs.dag_get(cid)
        node_ranges = node.get("ranges", {})

        if not _ranges_overlap(node_ranges, predicate):
            if node.get("type") == "leaf":
                metrics.shards_total += 1
                metrics.shards_pruned += 1
            else:
                subtree_leaves = _count_pruned_leaves(node, ipfs)
                metrics.shards_total += subtree_leaves
                metrics.shards_pruned += subtree_leaves
            return

        if node.get("type") == "leaf":
            metrics.shards_total += 1
            matching_leaves.append(node)
            return

        for child_cid in node.get("children", []):
            _check_and_traverse(child_cid)

    def _count_pruned_leaves(node: Dict, ipfs_client: IPFSClient) -> int:
        if node.get("type") == "leaf":
            return 1
        count = 0
        for child_cid in node.get("children", []):
            child = ipfs_client.dag_get(child_cid)
            count += _count_pruned_leaves(child, ipfs_client)
        return count

    _traverse(root_cid)

    metrics.dag_traversal_time_ms = (time.perf_counter() - traversal_start) * 1000

    tables = []
    fetch_start = time.perf_counter()

    def _fetch_and_decrypt(leaf: Dict) -> Tuple[pa.Table, float]:
        data_cid = leaf["data_cid"]
        t0 = time.perf_counter()
        encrypted_data = ipfs.cat(data_cid)

        if config.wan_simulate:
            transfer_ms = (len(encrypted_data) * 8) / (config.wan_bandwidth_mbps * 1_000_000) * 1000
            fetch_ms = config.wan_base_latency_ms + transfer_ms
        else:
            fetch_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        parquet_bytes = encryptor.decrypt(encrypted_data)
        decrypt_ms = (time.perf_counter() - t1) * 1000

        reader = pq.ParquetFile(pa.BufferReader(parquet_bytes))
        table = reader.read()

        return table, fetch_ms, decrypt_ms, len(encrypted_data)

    with ThreadPoolExecutor(max_workers=config.ipfs_fetch_workers) as pool:
        futures = {pool.submit(_fetch_and_decrypt, leaf): leaf for leaf in matching_leaves}
        for fut in as_completed(futures):
            table, fetch_ms, decrypt_ms, nbytes = fut.result()
            tables.append(table)
            metrics.shards_fetched += 1
            metrics.bytes_transferred += nbytes
            metrics.shard_fetch_latencies_ms.append(fetch_ms)
            metrics.decrypt_time_ms += decrypt_ms

    if config.wan_simulate and metrics.shard_fetch_latencies_ms:
        w = config.ipfs_fetch_workers
        latencies = metrics.shard_fetch_latencies_ms
        total = 0.0
        for i in range(0, len(latencies), w):
            batch = latencies[i:i + w]
            total += max(batch)
        metrics.ipfs_fetch_time_ms = total
    else:
        metrics.ipfs_fetch_time_ms = (time.perf_counter() - fetch_start) * 1000

    logger.info(
        f"DAG traversal: {metrics.shards_fetched}/{metrics.shards_total} shards fetched, "
        f"{metrics.shards_pruned} pruned, "
        f"{metrics.bytes_transferred / 1024:.0f} KB transferred, "
        f"traversal={metrics.dag_traversal_time_ms:.0f}ms, "
        f"fetch={metrics.ipfs_fetch_time_ms:.0f}ms"
    )

    return tables, metrics

def find_matching_leaves(
    root_cid: str,
    predicate: Dict[str, Tuple[float, float]],
    ipfs: IPFSClient,
) -> Tuple[List[Dict], TraversalMetrics]:
    metrics = TraversalMetrics()
    matching_leaves = []
    traversal_start = time.perf_counter()

    def _walk(cid: str):
        node = ipfs.dag_get(cid)
        node_ranges = node.get("ranges", {})

        if not _ranges_overlap(node_ranges, predicate):
            if node.get("type") == "leaf":
                metrics.shards_total += 1
                metrics.shards_pruned += 1
            else:
                subtree_leaves = _count_pruned_leaves_fast(node, ipfs)
                metrics.shards_total += subtree_leaves
                metrics.shards_pruned += subtree_leaves
            return

        if node.get("type") == "leaf":
            metrics.shards_total += 1
            matching_leaves.append(node)
            return

        for child_cid in node.get("children", []):
            _walk(child_cid)

    def _count_pruned_leaves_fast(node: Dict, ipfs_client: IPFSClient) -> int:
        if node.get("type") == "leaf":
            return 1
        count = 0
        for child_cid in node.get("children", []):
            child = ipfs_client.dag_get(child_cid)
            count += _count_pruned_leaves_fast(child, ipfs_client)
        return count

    _walk(root_cid)
    metrics.dag_traversal_time_ms = (time.perf_counter() - traversal_start) * 1000
    return matching_leaves, metrics

def fetch_leaves(
    leaves: List[Dict],
    ipfs: IPFSClient,
    encryptor: ShardEncryptor,
    config: SieveDBConfig,
) -> Tuple[Dict[str, pa.Table], TraversalMetrics]:
    metrics = TraversalMetrics()
    shard_map: Dict[str, pa.Table] = {}
    fetch_start = time.perf_counter()

    def _fetch_and_decrypt(leaf: Dict) -> Tuple[str, pa.Table, float, float, int]:
        data_cid = leaf["data_cid"]
        t0 = time.perf_counter()
        encrypted_data = ipfs.cat(data_cid)

        if config.wan_simulate:
            transfer_ms = (len(encrypted_data) * 8) / (config.wan_bandwidth_mbps * 1_000_000) * 1000
            fetch_ms = config.wan_base_latency_ms + transfer_ms
        else:
            fetch_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        parquet_bytes = encryptor.decrypt(encrypted_data)
        decrypt_ms = (time.perf_counter() - t1) * 1000

        reader = pq.ParquetFile(pa.BufferReader(parquet_bytes))
        table = reader.read()

        return data_cid, table, fetch_ms, decrypt_ms, len(encrypted_data)

    with ThreadPoolExecutor(max_workers=config.ipfs_fetch_workers) as pool:
        futures = {pool.submit(_fetch_and_decrypt, leaf): leaf for leaf in leaves}
        for fut in as_completed(futures):
            data_cid, table, fetch_ms, decrypt_ms, nbytes = fut.result()
            shard_map[data_cid] = table
            metrics.shards_fetched += 1
            metrics.bytes_transferred += nbytes
            metrics.shard_fetch_latencies_ms.append(fetch_ms)
            metrics.decrypt_time_ms += decrypt_ms

    if config.wan_simulate and metrics.shard_fetch_latencies_ms:
        w = config.ipfs_fetch_workers
        latencies = metrics.shard_fetch_latencies_ms
        total = 0.0
        for i in range(0, len(latencies), w):
            batch = latencies[i:i + w]
            total += max(batch)
        metrics.ipfs_fetch_time_ms = total
    else:
        metrics.ipfs_fetch_time_ms = (time.perf_counter() - fetch_start) * 1000

    logger.info(
        f"Shard fetch: {metrics.shards_fetched} shards, "
        f"{metrics.bytes_transferred / 1024:.0f} KB transferred, "
        f"fetch={metrics.ipfs_fetch_time_ms:.0f}ms"
    )

    return shard_map, metrics

def traverse_dag_metadata_only(
    root_cid: str,
    predicate: Dict[str, Tuple[float, float]],
    ipfs: IPFSClient,
) -> int:
    count = 0

    def _count(cid: str):
        nonlocal count
        node = ipfs.dag_get(cid)
        node_ranges = node.get("ranges", {})

        if not _ranges_overlap(node_ranges, predicate):
            return

        if node.get("type") == "leaf":
            count += 1
            return

        for child_cid in node.get("children", []):
            _count(child_cid)

    _count(root_cid)
    return count
