from dataclasses import dataclass, field
from typing import List

@dataclass
class SieveDBConfig:
    ipfs_api_urls: List[str] = field(default_factory=lambda: [
        "http://localhost:16001",
        "http://localhost:16002",
        "http://localhost:16003",
        "http://localhost:16004",
        "http://localhost:16005",
        "http://localhost:16006",
        "http://localhost:16007",
        "http://localhost:16008",
    ])
    ipfs_primary_url: str = "http://localhost:16001"

    blockchain_rpc_url: str = ""
    contract_address: str = ""
    deployer_private_key: str = ""

    target_shard_size: int = 256 * 1024
    dag_branching_factor: int = 4
    parquet_compression: str = "snappy"

    cache_max_bytes: int = 100 * 1024 * 1024
    cache_eviction_policy: str = "lru"
    kv_layer_fraction: float = 0.1

    encryption_key: bytes = b'\x00' * 32
    encryption_enabled: bool = True

    wan_simulate: bool = False
    wan_base_latency_ms: float = 100.0
    wan_bandwidth_mbps: float = 100.0

    ipfs_fetch_workers: int = 4
    ipfs_upload_workers: int = 4
    dag_traversal_workers: int = 4

    partial_hit_min_coverage: float = 0.30

    tpch_scale_factors: List[int] = field(default_factory=lambda: [1, 10, 100])
    num_query_streams: int = 5
    queries_per_stream: int = 100
    random_seed: int = 42

DEFAULT_CONFIG = SieveDBConfig()
