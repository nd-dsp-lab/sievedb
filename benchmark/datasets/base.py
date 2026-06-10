import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Tuple

import pyarrow as pa

from sievedb.blockchain import BlockchainClient
from sievedb.config import SieveDBConfig
from sievedb.ipfs_client import IPFSCluster
from sievedb.reorganizer.dag_builder import build_dag
from sievedb.reorganizer.partitioner import partition_table

logger = logging.getLogger(__name__)

@dataclass
class TableMetadata:

    partition_attrs: List[str]
    schema: str

class DatasetProvider(ABC):

    @abstractmethod
    def generate(self, scale_factor: int) -> Dict[str, pa.Table]:
        pass

    @abstractmethod
    def get_table_metadata(self) -> Dict[str, TableMetadata]:
        pass

    def compute_global_ranges(
        self, tables: Dict[str, pa.Table]
    ) -> Dict[str, Dict[str, float]]:
        metadata = self.get_table_metadata()
        global_ranges: Dict[str, Dict[str, float]] = {}
        for table_name, meta in metadata.items():
            if table_name not in tables:
                continue
            table = tables[table_name]
            ranges = {}
            for attr in meta.partition_attrs:
                col = table.column(attr)
                col_min = float(pa.compute.min(col).as_py())
                col_max = float(pa.compute.max(col).as_py())
                ranges[attr] = col_max - col_min if col_max > col_min else 1.0
            global_ranges[table_name] = ranges
        return global_ranges

    def ingest_table(
        self,
        table_name: str,
        table: pa.Table,
        cluster: IPFSCluster,
        blockchain: BlockchainClient,
        config: SieveDBConfig,
    ) -> Tuple[str, float]:
        meta = self.get_table_metadata()[table_name]
        start = time.perf_counter()

        shards = partition_table(table, meta.partition_attrs, config.target_shard_size)
        root_cid = build_dag(shards, cluster, config)

        if blockchain.table_exists(table_name):
            attr_keys = ["", "root"] + list(meta.partition_attrs)
            blockchain.batch_update_root_cids(
                table_name=table_name,
                attr_keys=attr_keys,
                new_cids=[root_cid] * len(attr_keys),
            )
            logger.info(
                f"Batched on-chain update for '{table_name}': "
                f"{len(attr_keys)} attr keys in 1 tx"
            )
        else:
            blockchain.register_table(
                table_name=table_name,
                root_cid=root_cid,
                schema=meta.schema,
                partition_attrs=meta.partition_attrs,
            )

        elapsed = time.perf_counter() - start
        logger.info(
            f"Ingested '{table_name}': {len(shards)} shards, "
            f"root={root_cid}, time={elapsed:.1f}s"
        )
        return root_cid, elapsed

    def ingest_all(
        self,
        tables: Dict[str, pa.Table],
        cluster: IPFSCluster,
        blockchain: BlockchainClient,
        config: SieveDBConfig,
    ) -> Dict[str, str]:
        metadata = self.get_table_metadata()
        root_cids: Dict[str, str] = {}
        for table_name, table in tables.items():
            if table_name not in metadata:
                continue
            root_cid, _ = self.ingest_table(
                table_name, table, cluster, blockchain, config
            )
            root_cids[table_name] = root_cid
        return root_cids
