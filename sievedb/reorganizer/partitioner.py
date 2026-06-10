import logging
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

@dataclass
class BoundingBox:
    ranges: Dict[str, Tuple[float, float]]

    def overlaps(self, predicate: Dict[str, Tuple[float, float]]) -> bool:
        for attr, (p_lo, p_hi) in predicate.items():
            if attr not in self.ranges:
                continue
            b_lo, b_hi = self.ranges[attr]
            if p_lo > b_hi or p_hi < b_lo:
                return False
        return True

    def to_dict(self) -> Dict:
        return {attr: {"min": lo, "max": hi} for attr, (lo, hi) in self.ranges.items()}

    @classmethod
    def from_dict(cls, d: Dict) -> "BoundingBox":
        ranges = {attr: (v["min"], v["max"]) for attr, v in d.items()}
        return cls(ranges=ranges)

@dataclass
class Shard:
    data: pa.Table
    bbox: BoundingBox
    shard_id: int = 0

    @property
    def num_rows(self) -> int:
        return self.data.num_rows

    def serialized_size(self) -> int:
        sink = pa.BufferOutputStream()
        pq.write_table(self.data, sink, compression="snappy")
        return sink.getvalue().size

def estimate_row_size(table: pa.Table, sample_size: int = 5000) -> float:
    n = min(sample_size, table.num_rows)
    sample = table.slice(0, n)
    sink = pa.BufferOutputStream()
    pq.write_table(sample, sink, compression="snappy")
    total_bytes = sink.getvalue().size
    data_bytes = max(total_bytes - 4096, total_bytes * 0.9)
    return data_bytes / n

def _compute_global_ranges(
    table: pa.Table, attrs: List[str]
) -> Dict[str, float]:
    global_ranges = {}
    for attr in attrs:
        col = table.column(attr)
        col_min = float(pa.compute.min(col).as_py())
        col_max = float(pa.compute.max(col).as_py())
        r = col_max - col_min
        global_ranges[attr] = r if r > 0 else 1.0
    return global_ranges

def _compute_bbox(table: pa.Table, attrs: List[str]) -> BoundingBox:
    ranges = {}
    for attr in attrs:
        col = table.column(attr)
        ranges[attr] = (
            float(pa.compute.min(col).as_py()),
            float(pa.compute.max(col).as_py()),
        )
    return BoundingBox(ranges=ranges)

def _select_split_attr(
    table: pa.Table,
    attrs: List[str],
    global_ranges: Dict[str, float],
) -> str:
    best_attr = attrs[0]
    best_score = -1.0
    for attr in attrs:
        col = table.column(attr)
        lo = float(pa.compute.min(col).as_py())
        hi = float(pa.compute.max(col).as_py())
        score = (hi - lo) / global_ranges[attr]
        if score > best_score:
            best_score = score
            best_attr = attr
    return best_attr

def _recurse(
    data: pa.Table,
    attrs: List[str],
    global_ranges: Dict[str, float],
    n_target: int,
    shard_counter: List[int],
) -> List[Shard]:
    if data.num_rows <= n_target:
        sid = shard_counter[0]
        shard_counter[0] += 1
        return [Shard(data=data, bbox=_compute_bbox(data, attrs), shard_id=sid)]

    split_attr = _select_split_attr(data, attrs, global_ranges)

    col = data.column(split_attr)
    col_f64 = pa.compute.cast(col, pa.float64())
    col_np = col_f64.to_numpy()
    median_val = float(np.median(col_np))

    median_scalar = pa.scalar(median_val, pa.float64())
    mask_left = pa.compute.less_equal(col_f64, median_scalar)
    mask_right = pa.compute.greater(col_f64, median_scalar)

    left = data.filter(mask_left)
    right = data.filter(mask_right)

    if left.num_rows == 0 or right.num_rows == 0:
        mid = data.num_rows // 2
        left = data.slice(0, mid)
        right = data.slice(mid)

    left_shards = _recurse(left, attrs, global_ranges, n_target, shard_counter)
    del left
    right_shards = _recurse(right, attrs, global_ranges, n_target, shard_counter)
    del right

    return left_shards + right_shards

def partition_table(
    table: pa.Table,
    partition_attrs: List[str],
    target_shard_size: int = 256 * 1024,
) -> List[Shard]:
    logger.info(
        f"Partitioning table ({table.num_rows} rows, {len(partition_attrs)} attrs)"
    )

    row_size = estimate_row_size(table)
    n_target = max(1, int(target_shard_size / row_size))
    logger.info(
        f"Estimated row size: {row_size:.1f} bytes, "
        f"target rows/shard: {n_target}"
    )

    global_ranges = _compute_global_ranges(table, partition_attrs)

    shard_counter = [0]
    shards = _recurse(table, partition_attrs, global_ranges, n_target, shard_counter)

    logger.info(f"Produced {len(shards)} shards")
    return shards
