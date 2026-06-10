from __future__ import annotations

import hashlib
import logging
import os
import threading
from typing import Any, Dict, List

import cbor2

logger = logging.getLogger(__name__)

class LocalDiskBackend:

    def __init__(self, root_dir: str = "/tmp/sievedb_enclavedb"):
        self.root_dir = root_dir
        os.makedirs(root_dir, exist_ok=True)
        self._dag_cache: Dict[str, Dict[str, Any]] = {}
        self._dag_cache_lock = threading.Lock()
        self._dag_cache_hits = 0
        self._dag_cache_misses = 0
        logger.info(f"LocalDiskBackend root: {root_dir}")

    def add(self, data: bytes, pin: bool = True) -> str:
        cid = "local-" + hashlib.sha256(data).hexdigest()[:46]
        path = os.path.join(self.root_dir, cid)
        if not os.path.exists(path):
            with open(path, "wb") as f:
                f.write(data)
        return cid

    def cat(self, cid: str) -> bytes:
        path = os.path.join(self.root_dir, cid)
        with open(path, "rb") as f:
            return f.read()

    def dag_put(self, obj: Dict[str, Any], pin: bool = True) -> str:
        data = cbor2.dumps(obj)
        cid = "local-cbor-" + hashlib.sha256(data).hexdigest()[:40]
        path = os.path.join(self.root_dir, cid)
        if not os.path.exists(path):
            with open(path, "wb") as f:
                f.write(data)
        return cid

    def dag_get(self, cid: str) -> Dict[str, Any]:
        with self._dag_cache_lock:
            cached = self._dag_cache.get(cid)
            if cached is not None:
                self._dag_cache_hits += 1
                return cached
        with open(os.path.join(self.root_dir, cid), "rb") as f:
            node = cbor2.loads(f.read())
        with self._dag_cache_lock:
            self._dag_cache[cid] = node
            self._dag_cache_misses += 1
        return node

    def clear_dag_cache(self) -> None:
        with self._dag_cache_lock:
            self._dag_cache.clear()
            self._dag_cache_hits = 0
            self._dag_cache_misses = 0

    def dag_cache_stats(self) -> Dict[str, int]:
        with self._dag_cache_lock:
            return {
                "hits": self._dag_cache_hits,
                "misses": self._dag_cache_misses,
                "entries": len(self._dag_cache),
            }

    def pin_add(self, cid: str) -> None:
        return

    def node_id(self) -> Dict[str, Any]:
        return {"ID": "local-disk-backend", "Addresses": []}

    def swarm_peers(self) -> List[Dict]:
        return []

    def swarm_connect(self, multiaddr: str) -> bool:
        return True

    def is_healthy(self) -> bool:
        return os.path.isdir(self.root_dir)

class LocalDiskCluster:

    def __init__(self, root_dir: str = "/tmp/sievedb_enclavedb"):
        self.primary = LocalDiskBackend(root_dir)
        self.nodes = [self.primary]

    def distribute_shard(self, data: bytes, provider_idx: int, pin: bool = True) -> str:
        return self.primary.add(data, pin=pin)
