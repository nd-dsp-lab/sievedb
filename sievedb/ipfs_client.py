import json
import threading
import time
import logging
from typing import Any, Dict, List, Optional

import cbor2
import requests
from requests.adapters import HTTPAdapter
from requests.exceptions import ConnectionError as RequestsConnectionError, Timeout as RequestsTimeout

logger = logging.getLogger(__name__)

class IPFSClient:

    def __init__(
        self,
        api_url: str = "http://localhost:5001",
        timeout: int = 300,
        pool_maxsize: int = 128,
    ):
        self.api_url = api_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        adapter = HTTPAdapter(pool_connections=1, pool_maxsize=pool_maxsize)
        self._session.mount("http://", adapter)
        self._session.mount("https://", adapter)

        self._dag_cache: Dict[str, Dict[str, Any]] = {}
        self._dag_cache_lock = threading.Lock()
        self._dag_cache_hits = 0
        self._dag_cache_misses = 0

    def _post(self, endpoint: str, _retries: int = 5, _backoff: float = 1.0, _timeout: Optional[int] = None, **kwargs) -> requests.Response:
        url = f"{self.api_url}/api/v0/{endpoint}"
        timeout = _timeout if _timeout is not None else self.timeout
        for attempt in range(_retries):
            try:
                resp = self._session.post(url, timeout=timeout, **kwargs)
                resp.raise_for_status()
                return resp
            except (RequestsConnectionError, RequestsTimeout) as exc:
                if attempt == _retries - 1:
                    raise
                wait = _backoff * (2 ** attempt)
                logger.warning(f"Transient error on {url} (attempt {attempt + 1}/{_retries}), retrying in {wait:.1f}s: {exc}")
                time.sleep(wait)

    def add(self, data: bytes, pin: bool = True) -> str:
        params = {"pin": str(pin).lower(), "cid-version": "1"}
        files = {"file": ("shard.bin", data)}
        upload_timeout = min(60, self.timeout)
        resp = self._post("add", params=params, files=files, _timeout=upload_timeout)
        result = resp.json()
        return result["Hash"]

    def cat(self, cid: str) -> bytes:
        resp = self._post("cat", params={"arg": cid})
        return resp.content

    def dag_put(self, obj: Dict[str, Any], pin: bool = True) -> str:
        cbor_data = cbor2.dumps(obj)
        params = {
            "store-codec": "dag-cbor",
            "input-codec": "dag-cbor",
            "pin": str(pin).lower(),
        }
        files = {"file": ("node.cbor", cbor_data)}
        resp = self._post("dag/put", params=params, files=files)
        result = resp.json()
        return result["Cid"]["/"]

    def dag_get(self, cid: str) -> Dict[str, Any]:
        with self._dag_cache_lock:
            cached = self._dag_cache.get(cid)
            if cached is not None:
                self._dag_cache_hits += 1
                return cached

        resp = self._post("dag/get", params={"arg": cid})
        node = resp.json()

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
        self._post("pin/add", params={"arg": cid})

    def node_id(self) -> Dict[str, Any]:
        resp = self._post("id")
        return resp.json()

    def swarm_peers(self) -> List[Dict]:
        resp = self._post("swarm/peers")
        return resp.json().get("Peers", []) or []

    def swarm_connect(self, multiaddr: str) -> bool:
        try:
            self._post("swarm/connect", params={"arg": multiaddr})
            return True
        except requests.RequestException:
            return False

    def is_healthy(self) -> bool:
        try:
            self.node_id()
            return True
        except requests.RequestException:
            return False

class IPFSCluster:

    def __init__(self, api_urls: List[str]):
        self.nodes = [IPFSClient(url) for url in api_urls]
        self.primary = self.nodes[0]

    def wait_for_ready(self, retries: int = 30, delay: float = 2.0) -> None:
        for node in self.nodes:
            for attempt in range(retries):
                if node.is_healthy():
                    peer_id = node.node_id()["ID"]
                    logger.info(f"IPFS node {node.api_url} ready (peer: {peer_id})")
                    break
                logger.info(
                    f"Waiting for {node.api_url} (attempt {attempt + 1}/{retries})"
                )
                time.sleep(delay)
            else:
                raise RuntimeError(f"IPFS node {node.api_url} not ready")

    def connect_peers(self, base_ip: str = "172.25.0.10") -> None:
        bootstrap = self.nodes[0]
        bootstrap_id = bootstrap.node_id()["ID"]

        ip_parts = base_ip.rsplit(".", 1)
        ip_prefix = ip_parts[0]
        ip_start = int(ip_parts[1])

        for i, node in enumerate(self.nodes[1:], start=1):
            node_info = node.node_id()
            node_id = node_info["ID"]

            bootstrap_addr = f"/ip4/{base_ip}/tcp/4001/p2p/{bootstrap_id}"
            success = node.swarm_connect(bootstrap_addr)

            if not success:
                node_ip = f"{ip_prefix}.{ip_start + i}"
                node_addr = f"/ip4/{node_ip}/tcp/4001/p2p/{node_id}"
                success = bootstrap.swarm_connect(node_addr)

            if success:
                logger.info(f"{node.api_url} connected to bootstrap")
            else:
                logger.warning(f"{node.api_url} failed to connect to bootstrap")

    def distribute_shard(self, data: bytes, provider_idx: int, pin: bool = True) -> str:
        node = self.nodes[provider_idx % len(self.nodes)]
        cid = node.add(data, pin=pin)
        return cid

    def fetch_shard(self, cid: str) -> bytes:
        return self.primary.cat(cid)

    def fetch_shard_timed(self, cid: str) -> tuple:
        start = time.perf_counter()
        data = self.primary.cat(cid)
        elapsed_ms = (time.perf_counter() - start) * 1000
        return data, elapsed_ms
