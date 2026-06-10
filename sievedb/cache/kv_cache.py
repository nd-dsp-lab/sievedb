import hashlib
import logging
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import pyarrow as pa

logger = logging.getLogger(__name__)

@dataclass
class KVEntry:
    sql_hash: str
    sql: str
    data: pa.Table
    size_bytes: int

class KVCache:

    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self._entries: OrderedDict[str, KVEntry] = OrderedDict()
        self._size: int = 0

        self.total_lookups = 0
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _hash_sql(sql: str) -> str:
        normalized = " ".join(sql.lower().split())
        return hashlib.sha256(normalized.encode()).hexdigest()[:16]

    def lookup(self, sql: str) -> Optional[pa.Table]:
        self.total_lookups += 1
        key = self._hash_sql(sql)

        if key in self._entries:
            self.hits += 1
            self._entries.move_to_end(key)
            return self._entries[key].data
        else:
            self.misses += 1
            return None

    def admit(self, sql: str, data: pa.Table) -> None:
        key = self._hash_sql(sql)

        if key in self._entries:
            return

        size_bytes = data.nbytes

        while self._size + size_bytes > self.max_bytes and self._entries:
            _, oldest = self._entries.popitem(last=False)
            self._size -= oldest.size_bytes

        if self._size + size_bytes <= self.max_bytes:
            self._entries[key] = KVEntry(
                sql_hash=key, sql=sql, data=data, size_bytes=size_bytes
            )
            self._size += size_bytes

    @property
    def hit_rate(self) -> float:
        if self.total_lookups == 0:
            return 0.0
        return self.hits / self.total_lookups

    def get_stats(self) -> Dict:
        return {
            "total_lookups": self.total_lookups,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hit_rate,
            "size_bytes": self._size,
            "num_entries": len(self._entries),
            "policy": "kv_lru",
        }

    def reset_stats(self):
        self.total_lookups = 0
        self.hits = 0
        self.misses = 0
