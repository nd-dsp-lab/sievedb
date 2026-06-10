import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

import pyarrow as pa
import pyarrow.parquet as pq

from sievedb.config import SieveDBConfig
from sievedb.crypto import ShardEncryptor
from sievedb.ipfs_client import IPFSClient, IPFSCluster
from sievedb.reorganizer.partitioner import Shard

logger = logging.getLogger(__name__)

def _serialize_shard(shard: Shard, compression: str = "snappy") -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(shard.data, sink, compression=compression)
    return sink.getvalue().to_pybytes()

def _merge_ranges(children_ranges: List[Dict]) -> Dict:
    merged = {}
    for child_ranges in children_ranges:
        for attr, bounds in child_ranges.items():
            lo = bounds["min"]
            hi = bounds["max"]
            if attr not in merged:
                merged[attr] = {"min": lo, "max": hi}
            else:
                merged[attr]["min"] = min(merged[attr]["min"], lo)
                merged[attr]["max"] = max(merged[attr]["max"], hi)
    return merged

def _upload_shard(
    shard: Shard,
    provider_idx: int,
    cluster: IPFSCluster,
    encryptor: ShardEncryptor,
    compression: str,
) -> Dict:
    parquet_bytes = _serialize_shard(shard, compression)

    encrypted = encryptor.encrypt(parquet_bytes)

    data_cid = cluster.distribute_shard(encrypted, provider_idx)

    leaf = {
        "type": "leaf",
        "data_cid": data_cid,
        "ranges": shard.bbox.to_dict(),
        "rows": shard.num_rows,
        "size_bytes": len(encrypted),
        "shard_id": shard.shard_id,
    }

    return leaf

def build_dag(
    shards: List[Shard],
    cluster: IPFSCluster,
    config: SieveDBConfig,
) -> str:
    encryptor = ShardEncryptor(
        config.encryption_key, enabled=config.encryption_enabled,
    )
    branching_factor = config.dag_branching_factor

    logger.info(
        f"Building Merkle DAG: {len(shards)} shards, "
        f"branching factor {branching_factor}"
    )

    start_time = time.perf_counter()

    leaf_cids = []
    leaf_nodes = []

    with ThreadPoolExecutor(max_workers=config.ipfs_upload_workers) as executor:
        futures = {}
        for i, shard in enumerate(shards):
            provider_idx = i % len(cluster.nodes)
            fut = executor.submit(
                _upload_shard, shard, provider_idx, cluster, encryptor,
                config.parquet_compression,
            )
            futures[fut] = i

        for fut in as_completed(futures):
            idx = futures[fut]
            leaf = fut.result()
            leaf_cid = cluster.primary.dag_put(leaf)
            leaf_cids.append((idx, leaf_cid, leaf))

    leaf_cids.sort(key=lambda x: x[0])
    cids = [c for _, c, _ in leaf_cids]
    nodes = [n for _, _, n in leaf_cids]

    upload_time = time.perf_counter() - start_time
    logger.info(f"Uploaded {len(shards)} shards in {upload_time:.1f}s")

    level = 0
    while len(cids) > 1:
        next_cids = []
        level += 1

        for group_start in range(0, len(cids), branching_factor):
            group_cids = cids[group_start : group_start + branching_factor]
            group_nodes = nodes[group_start : group_start + branching_factor]

            children_ranges = [n["ranges"] for n in group_nodes]
            agg_ranges = _merge_ranges(children_ranges)

            internal = {
                "type": "internal",
                "children": group_cids,
                "ranges": agg_ranges,
                "level": level,
            }

            internal_cid = cluster.primary.dag_put(internal)
            next_cids.append((internal_cid, internal))

        cids = [c for c, _ in next_cids]
        nodes = [n for _, n in next_cids]
        logger.info(f"DAG level {level}: {len(cids)} nodes")

    root_cid = cids[0]
    total_time = time.perf_counter() - start_time
    logger.info(f"Merkle DAG built: root={root_cid}, depth={level}, time={total_time:.1f}s")

    return root_cid

def get_dag_stats(root_cid: str, ipfs: IPFSClient) -> Dict:
    stats = {
        "depth": 0,
        "internal_nodes": 0,
        "leaf_nodes": 0,
        "total_data_bytes": 0,
        "metadata_bytes": 0,
    }

    def _traverse(cid, depth):
        node = ipfs.dag_get(cid)
        stats["depth"] = max(stats["depth"], depth)

        if node.get("type") == "leaf":
            stats["leaf_nodes"] += 1
            stats["total_data_bytes"] += node.get("size_bytes", 0)
        else:
            stats["internal_nodes"] += 1
            for child_cid in node.get("children", []):
                _traverse(child_cid, depth + 1)

    _traverse(root_cid, 0)
    return stats
