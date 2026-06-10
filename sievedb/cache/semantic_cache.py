import hashlib
import logging
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import pyarrow as pa
import pyarrow.ipc as ipc

from sievedb.cache.eviction import (
    CacheEntry,
    EvictionPolicy,
    LRUEviction,
)
from sievedb.cache.z3_checker import (
    CheckResult,
    ContainmentResult,
    batch_check_containment,
    check_containment,
)
from sievedb.engine.predicate import RangePredicate

logger = logging.getLogger(__name__)

def _compress_table(table: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    options = ipc.IpcWriteOptions(compression="lz4")
    writer = ipc.new_stream(sink, table.schema, options=options)
    writer.write_table(table)
    writer.close()
    return bytes(sink.getvalue())

def _decompress_table(data: bytes) -> pa.Table:
    reader = ipc.open_stream(data)
    return reader.read_all()

_COLUMN_PLAN_CACHE: Dict[str, Tuple[List[str], Dict[str, Any]]] = {}

def _prune_columns(table: pa.Table, predicate: RangePredicate) -> pa.Table:
    import pyarrow.compute as pc

    table_name = predicate.table_name or ""
    schema_sig = table_name + "|" + ",".join(
        f"{f.name}:{f.type}" for f in table.schema
    )

    if schema_sig not in _COLUMN_PLAN_CACHE:
        keep: List[str] = []

        for name in table.column_names:
            field_type = table.schema.field(name).type

            if pa.types.is_decimal(field_type) or pa.types.is_floating(field_type):
                keep.append(name)
            elif pa.types.is_integer(field_type):
                keep.append(name)
            elif pa.types.is_string(field_type) or pa.types.is_large_string(field_type):
                n_unique = pc.count_distinct(table.column(name)).as_py()
                if n_unique <= 100:
                    keep.append(name)

        _COLUMN_PLAN_CACHE[schema_sig] = keep

    keep = _COLUMN_PLAN_CACHE[schema_sig]

    final_keep = list(keep)
    for name in predicate.ranges:
        if name not in final_keep and name in table.column_names:
            final_keep.append(name)

    if not final_keep:
        return table

    return table.select(final_keep)

def _predicate_key(table_name: str, pred: RangePredicate) -> str:
    parts = [table_name]
    for attr in sorted(pred.ranges.keys()):
        lo, hi = pred.ranges[attr]
        parts.append(f"{attr}:{lo}:{hi}")
    raw = "|".join(parts)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]

class SemanticCache:

    def __init__(
        self,
        max_bytes: int,
        eviction_policy: str = "lru",
        global_ranges: Optional[Dict[str, float]] = None,
        max_entry_fraction: float = 0.25,
    ):
        self.max_bytes = max_bytes
        self.policy_name = eviction_policy
        self.global_ranges = global_ranges or {}
        self.max_entry_bytes = int(max_bytes * max_entry_fraction)

        if eviction_policy == "lru":
            self._policy: EvictionPolicy = LRUEviction(max_bytes)
        else:
            raise ValueError(f"Unknown eviction policy: {eviction_policy}")

        self._lock = threading.Lock()

        self.total_lookups = 0
        self.full_hits = 0
        self.partial_hits = 0
        self.misses = 0

    def lookup(
        self, query_pred: RangePredicate, table_name: str
    ) -> Tuple[Optional[pa.Table], CheckResult]:
        self.total_lookups += 1

        with self._lock:
            entries = self._policy.get_entries()

            relevant = [
                (key, entry.predicate)
                for key, entry in entries.items()
                if entry.table_name == table_name
            ]

            if not relevant:
                self.misses += 1
                return None, CheckResult(disposition=ContainmentResult.MISS)

            best_key_idx, result = batch_check_containment(
                query_pred,
                [(i, pred) for i, (key, pred) in enumerate(relevant)],
            )

            if result.disposition == ContainmentResult.FULL_HIT:
                self.full_hits += 1
                best_key = relevant[best_key_idx][0]
                self._policy.access(best_key)
                compressed_data = entries[best_key].data
            elif result.disposition == ContainmentResult.PARTIAL_HIT and best_key_idx is not None:
                self.partial_hits += 1
                best_key = relevant[best_key_idx][0]
                self._policy.access(best_key)
                compressed_data = entries[best_key].data
            else:
                self.misses += 1
                return None, result

        table = _decompress_table(compressed_data)
        return table, result

    def admit(
        self,
        table_name: str,
        predicate: RangePredicate,
        data: pa.Table,
        fetch_cost: float = 0.0,
        reuse_potential: float = 0.0,
    ) -> None:
        key = _predicate_key(table_name, predicate)

        from sievedb.engine.plan import apply_predicate_filter
        data = apply_predicate_filter(data, predicate)

        pruned = _prune_columns(data, predicate)

        compressed = _compress_table(pruned)
        size_bytes = len(compressed)

        if size_bytes > self.max_entry_bytes:
            logger.debug(
                f"Skipping admission of {key}: {size_bytes} bytes "
                f"exceeds max_entry_bytes={self.max_entry_bytes}"
            )
            return

        with self._lock:
            entries = self._policy.get_entries()

            if key in entries:
                return

            removable_keys = []
            for existing_key, existing in entries.items():
                if existing.table_name != table_name:
                    continue
                if existing.predicate.contains(predicate):
                    return
                if predicate.contains(existing.predicate):
                    removable_keys.append(existing_key)

            for removable_key in removable_keys:
                self._policy.remove(removable_key)

            entry = CacheEntry(
                key=key,
                data=compressed,
                predicate=predicate,
                table_name=table_name,
                size_bytes=size_bytes,
            )

            evicted = self._policy.admit(entry)
            if evicted:
                logger.debug(f"Evicted {len(evicted)} entries to admit {key}")

    @property
    def hit_rate(self) -> float:
        if self.total_lookups == 0:
            return 0.0
        return (self.full_hits + self.partial_hits) / self.total_lookups

    @property
    def size_bytes(self) -> int:
        return self._policy.current_size()

    @property
    def num_entries(self) -> int:
        return len(self._policy.get_entries())

    def get_stats(self) -> Dict:
        return {
            "total_lookups": self.total_lookups,
            "full_hits": self.full_hits,
            "partial_hits": self.partial_hits,
            "misses": self.misses,
            "hit_rate": self.hit_rate,
            "size_bytes": self.size_bytes,
            "num_entries": self.num_entries,
            "policy": self.policy_name,
        }

    def reset_stats(self):
        self.total_lookups = 0
        self.full_hits = 0
        self.partial_hits = 0
        self.misses = 0
