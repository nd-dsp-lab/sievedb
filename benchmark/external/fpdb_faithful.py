#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import logging
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import duckdb
import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

HIT_PARA = 0.05

@dataclass
class SegmentMetadata:
    hit_num: int = 0
    value: float = 0.0
    size_bytes: int = 0

    def value2(self) -> float:
        return HIT_PARA * self.hit_num + self.value

    def add_value(self, w: float) -> None:
        self.value += w

SegmentKey = Tuple[str, str, int]

class WFBRSegmentCache:

    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self.cur_bytes = 0
        self.cached: Dict[SegmentKey, pa.Array] = {}
        self.meta: Dict[SegmentKey, SegmentMetadata] = {}
        self.hits = 0
        self.misses = 0
        self.bytes_saved = 0
        self.bytes_paid = 0
        self._lock = threading.Lock()

    def _get_meta(self, key: SegmentKey, size_hint: int = 0) -> SegmentMetadata:
        m = self.meta.get(key)
        if m is None:
            m = SegmentMetadata(size_bytes=size_hint)
            self.meta[key] = m
        elif size_hint and not m.size_bytes:
            m.size_bytes = size_hint
        return m

    def on_weight(self, key: SegmentKey, weight: float, size_hint: int = 0) -> None:
        with self._lock:
            self._get_meta(key, size_hint).add_value(weight)

    def lookup(self, key: SegmentKey) -> Optional[pa.Array]:
        with self._lock:
            arr = self.cached.get(key)
            m = self._get_meta(key)
            if arr is not None:
                m.hit_num += 1
                self.hits += 1
                self.bytes_saved += m.size_bytes
            else:
                self.misses += 1
            return arr

    def admit(self, key: SegmentKey, arr: pa.Array, size_bytes: int) -> None:
        with self._lock:
            if size_bytes > self.max_bytes:
                return
            m = self._get_meta(key, size_bytes)
            m.size_bytes = size_bytes
            new_val = m.value2()
            while self.cur_bytes + size_bytes > self.max_bytes and self.cached:
                lk = min(self.cached.keys(), key=lambda k: self.meta[k].value2())
                if self.meta[lk].value2() >= new_val:
                    return
                ls = self.meta[lk].size_bytes
                del self.cached[lk]
                self.cur_bytes -= ls
            if self.cur_bytes + size_bytes <= self.max_bytes:
                self.cached[key] = arr
                self.cur_bytes += size_bytes
                self.bytes_paid += size_bytes

    def hit_ratio(self) -> float:
        n = self.hits + self.misses
        return self.hits / n if n else 0.0

class FPDBFaithful:

    def __init__(self, parquet_uri: str, cache_max_bytes: int,
                 parallelism: int = 16, region: str = "us-east-1",
                 local_parquet: Optional[str] = None):
        self.parquet_uri = parquet_uri
        self.parallelism = parallelism
        if local_parquet:
            self.fs = pafs.LocalFileSystem()
            self.parquet_path = local_parquet
            logger.info(f"LOCAL Parquet mode: {local_parquet}")
        else:
            self.fs = pafs.S3FileSystem(region=region)
            self.parquet_path = parquet_uri
            logger.info(f"S3 Parquet mode: s3://{parquet_uri} (region={region})")
        self.cache = WFBRSegmentCache(cache_max_bytes)
        self.parquet_file = pq.ParquetFile(self.parquet_path, filesystem=self.fs)
        self.n_rg = self.parquet_file.metadata.num_row_groups
        self.col_names = [self.parquet_file.schema_arrow.field(i).name
                          for i in range(len(self.parquet_file.schema_arrow))]
        logger.info(f"Parquet: {self.n_rg} row groups, {len(self.col_names)} cols")
        self._build_meta()

    def _build_meta(self) -> None:
        self.rg_stats: List[Dict[str, Optional[Tuple]]] = []
        self.rg_col_size: List[Dict[str, int]] = []
        for rg in range(self.n_rg):
            rgm = self.parquet_file.metadata.row_group(rg)
            st, sz = {}, {}
            for ci, c in enumerate(self.col_names):
                cm = rgm.column(ci)
                sz[c] = cm.total_compressed_size
                try:
                    s = cm.statistics
                    st[c] = (s.min, s.max) if (s and s.has_min_max) else None
                except Exception:
                    st[c] = None
            self.rg_stats.append(st)
            self.rg_col_size.append(sz)

    def _prune_rgs(self, fcol: str, flo: float, fhi: float) -> List[int]:
        survive = []
        for rg in range(self.n_rg):
            s = self.rg_stats[rg].get(fcol)
            if s is None:
                survive.append(rg); continue
            try:
                lo, hi = float(s[0]), float(s[1])
            except (TypeError, ValueError):
                survive.append(rg); continue
            if hi < flo or lo > fhi:
                continue
            survive.append(rg)
        return survive

    def _parse_sql(self, sql: str) -> Tuple[List[str], Optional[Tuple[str, float, float]]]:
        m = re.search(
            r"WHERE\s+(\w+)\s+BETWEEN\s+([\-\d.]+)\s+AND\s+([\-\d.]+)",
            sql, re.IGNORECASE,
        )
        filt = (m.group(1).lower(), float(m.group(2)), float(m.group(3))) if m else None
        cols = set(re.findall(r"l_\w+", sql.lower()))
        return list(cols), filt

    def _fetch_segment(self, col: str, rg: int) -> pa.Array:
        tbl = self.parquet_file.read_row_group(rg, columns=[col])
        return tbl.column(col)

    def execute(self, sql: str) -> Tuple[int, int, float, float, List[int]]:
        t_total = time.perf_counter()
        cols, filt = self._parse_sql(sql)
        if not cols:
            cols = self.col_names
        if filt:
            survive_rgs = self._prune_rgs(filt[0], filt[1], filt[2])
        else:
            survive_rgs = list(range(self.n_rg))

        for rg in survive_rgs:
            for c in cols:
                sz = self.rg_col_size[rg].get(c, 0)
                if sz > 0:
                    self.cache.on_weight((self.parquet_uri, c, rg), 1.0 / sz, sz)

        segments: Dict[Tuple[str, int], pa.Array] = {}
        missing: List[Tuple[str, int, int]] = []
        for rg in survive_rgs:
            for c in cols:
                sz = self.rg_col_size[rg].get(c, 0)
                if sz == 0:
                    continue
                arr = self.cache.lookup((self.parquet_uri, c, rg))
                if arr is not None:
                    segments[(c, rg)] = arr
                else:
                    missing.append((c, rg, sz))

        bytes_fetched = sum(sz for _, _, sz in missing)
        if missing:
            with ThreadPoolExecutor(max_workers=self.parallelism) as pool:
                futs = {pool.submit(self._fetch_segment, c, rg): (c, rg, sz)
                        for c, rg, sz in missing}
                for fut in as_completed(futs):
                    c, rg, sz = futs[fut]
                    arr = fut.result()
                    segments[(c, rg)] = arr
                    arrow_nbytes = arr.nbytes
                    self.cache.admit((self.parquet_uri, c, rg), arr, arrow_nbytes)

        missed_seg_sizes = [sz for _, _, sz in missing]

        per_rg = []
        for rg in survive_rgs:
            arrays, names = [], []
            for c in cols:
                if (c, rg) in segments:
                    arrays.append(segments[(c, rg)])
                    names.append(c)
            if arrays:
                per_rg.append(pa.table(arrays, names=names))
        if not per_rg:
            return 0, bytes_fetched, (time.perf_counter() - t_total) * 1000, 0.0, missed_seg_sizes
        full_tbl = pa.concat_tables(per_rg, promote_options="default")

        t_exec = time.perf_counter()
        conn = duckdb.connect()
        m = re.search(r"FROM\s+(\w+)", sql, re.IGNORECASE)
        tname = m.group(1).lower() if m else "tbl"
        conn.register(tname, full_tbl)
        rows = conn.execute(sql).fetchall()
        conn.close()
        exec_ms = (time.perf_counter() - t_exec) * 1000

        return (len(rows), bytes_fetched,
                (time.perf_counter() - t_total) * 1000, exec_ms, missed_seg_sizes)

def _wan_sim_ms(missed_seg_sizes: List[int], bw_mbps: float,
                base_latency_ms: float, parallelism: int) -> float:
    if bw_mbps <= 0 or not missed_seg_sizes:
        return 0.0
    per_seg_ms = [base_latency_ms + (sz * 8) / (bw_mbps * 1000.0)
                  for sz in missed_seg_sizes]
    W = max(parallelism, 1)
    total = 0.0
    for i in range(0, len(per_seg_ms), W):
        total += max(per_seg_ms[i:i + W])
    return total

def _tc_apply(iface: str, bw_mbps: float, latency_ms: float) -> None:
    cmds = [
        f"sudo -n modprobe ifb",
        f"sudo -n ip link set ifb0 up",
        f"sudo -n tc qdisc del dev {iface} ingress 2>/dev/null || true",
        f"sudo -n tc qdisc del dev ifb0 root 2>/dev/null || true",
        f"sudo -n tc qdisc add dev {iface} handle ffff: ingress",
        f"sudo -n tc filter add dev {iface} parent ffff: matchall "
        f"action mirred egress redirect dev ifb0",
        f"sudo -n tc qdisc add dev ifb0 root handle 1: netem "
        f"delay {latency_ms / 2:.0f}ms",
        f"sudo -n tc qdisc add dev ifb0 parent 1:1 handle 10: tbf "
        f"rate {bw_mbps:.0f}mbit burst 32kbit latency 400ms",
    ]
    for c in cmds:
        subprocess.run(c, shell=True, check=False)

def _tc_clear(iface: str) -> None:
    for c in [f"sudo -n tc qdisc del dev {iface} ingress 2>/dev/null || true",
              f"sudo -n tc qdisc del dev ifb0 root 2>/dev/null || true"]:
        subprocess.run(c, shell=True, check=False)

def _build_workload(num_queries: int, seed: int, sf: int, num_warmup: int = 50):
    from benchmark.datasets.tpch import TPCHDataset
    from benchmark.workloads.exp4_hybrid import HYBRID_TEMPLATES, generate_hybrid_workload
    templates = [t for t in HYBRID_TEMPLATES if t.table_name == "lineitem"]
    ds = TPCHDataset()
    tables = ds.generate(sf, only_tables=["lineitem"])
    wl_params = dict(
        templates=templates,
        drill_down_ratio=0.60, cross_aggregate_ratio=0.20,
        exploratory_ratio=0.20, zipf_alpha=1.0,
        exploratory_selectivity=(0.05, 0.20), drill_shift=(0.0, 0.05),
    )
    warmup_queries, hist = generate_hybrid_workload(
        tables, num_queries=num_warmup, seed=10_000,
        return_history=True, **wl_params,
    )
    queries = generate_hybrid_workload(
        tables, num_queries=num_queries, seed=seed,
        initial_history=hist, **wl_params,
    )
    del tables
    return warmup_queries, queries

def run(sf: int, bucket: str, object_key: str, region: str,
        out_csv: str, num_queries: int = 50, seed: int = 42,
        bandwidths_mbps: Optional[List[float]] = None,
        base_latency_ms: float = 100.0,
        cape_cache_mb: float = 222.0,
        parallelism: int = 16,
        tc_iface: str = "",
        local_parquet: Optional[str] = None,
        rtt_list_ms: Optional[List[float]] = None) -> int:

    warmup_queries, queries = _build_workload(num_queries, seed, sf)
    logger.info(f"Workload: {len(warmup_queries)} warmup + {len(queries)} measured")

    parquet_uri = local_parquet if local_parquet else f"{bucket}/{object_key}"

    fieldnames = [
        "query_id", "stream_id", "sql", "mode", "scale_factor",
        "e2e_latency_ms", "cache_disposition",
        "shards_total", "shards_pruned", "shards_fetched",
        "bytes_transferred", "duckdb_exec_time_ms",
        "result_rows", "experiment", "system",
        "bandwidth_mbps", "encryption_enabled", "workload_class",
    ]
    bw_cells = bandwidths_mbps if bandwidths_mbps else [0.0]
    rtts = rtt_list_ms if rtt_list_ms else [base_latency_ms]
    rows_by_rtt: Dict[float, List[Dict]] = {r: [] for r in rtts}

    for bw in bw_cells:
        exe = FPDBFaithful(parquet_uri, int(cape_cache_mb * 1024 * 1024),
                          parallelism=parallelism, region=region,
                          local_parquet=local_parquet)
        logger.info(f"--- BW={bw} Mbps cell: cache {cape_cache_mb:.0f}MB; "
                    f"warmup {len(warmup_queries)} queries (RTTs={rtts}) ---")
        for wq in warmup_queries:
            try:
                exe.execute(wq["sql"])
            except Exception as e:
                logger.warning(f"warmup {wq['query_id']}: {e}")
                continue
        logger.info(f"Warmup done: cache {exe.cache.cur_bytes/1e6:.0f}MB "
                    f"({len(exe.cache.cached)} segs); measured pass starts")

        for q in queries:
            try:
                nrows, bytes_fetched, _total_ms, exec_ms, missed_sizes = \
                    exe.execute(q["sql"])
            except Exception as e:
                logger.error(f"Q{q['query_id']} failed: {e}")
                continue
            wan_per_rtt = {r: _wan_sim_ms(missed_sizes, bw, r, parallelism)
                          for r in rtts}
            for r in rtts:
                elapsed_ms = exec_ms + wan_per_rtt[r]
                rows_by_rtt[r].append({
                    "query_id": q["query_id"], "stream_id": 0, "sql": q["sql"],
                    "mode": "fpdb", "scale_factor": sf,
                    "e2e_latency_ms": f"{elapsed_ms:.3f}",
                    "cache_disposition": f"hit={exe.cache.hit_ratio()*100:.0f}%",
                    "shards_total": 0, "shards_pruned": 0,
                    "shards_fetched": len(exe.cache.cached),
                    "bytes_transferred": bytes_fetched,
                    "duckdb_exec_time_ms": f"{exec_ms:.3f}",
                    "result_rows": nrows, "experiment": "comparison", "system": "fpdb",
                    "bandwidth_mbps": bw, "encryption_enabled": False,
                    "workload_class": q.get("workload_class", ""),
                })
            wan_str = " ".join(f"{r}ms={wan_per_rtt[r]:.0f}" for r in rtts)
            logger.info(
                f"BW={bw} Q{q['query_id']}: exec={exec_ms:.0f}ms "
                f"wan[{wan_str}] bytes={bytes_fetched//1024}KB "
                f"rows={nrows} hit={exe.cache.hit_ratio()*100:.0f}%"
            )

        logger.info(
            f"BW={bw} cell done: hits={exe.cache.hits} misses={exe.cache.misses} "
            f"hit_ratio={exe.cache.hit_ratio()*100:.1f}% "
            f"saved={exe.cache.bytes_saved/1e6:.0f}MB "
            f"paid={exe.cache.bytes_paid/1e6:.0f}MB"
        )

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    base, ext = os.path.splitext(out_csv)
    for r, rows in rows_by_rtt.items():
        path = out_csv if len(rtts) == 1 else f"{base}_{int(r)}ms{ext}"
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        logger.info(f"Saved {len(rows)} records to {path}")
    return 0

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sf", type=int, default=10)
    p.add_argument("--bucket", default="sievedb-fpdb-edbt2027")
    p.add_argument("--object-key", default="lineitem.parquet")
    p.add_argument("--region", default="us-east-1")
    p.add_argument("--out", required=True)
    p.add_argument("--num-queries", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bandwidths-mbps", default="")
    p.add_argument("--base-latency-ms", type=float, default=100.0)
    p.add_argument("--cape-cache-mb", type=float, default=222.0)
    p.add_argument("--parallelism", type=int, default=16)
    p.add_argument("--tc-iface", default="")
    p.add_argument("--local-parquet", default=None,
                   help="Use local Parquet instead of S3 (for smoke test)")
    p.add_argument("--rtt-list-ms", default="",
                   help="Comma-separated RTT values (ms) to evaluate from same "
                        "fetch data. Output written to <out>_<rtt>ms.csv per "
                        "value. Empty = single RTT from --base-latency-ms.")
    args = p.parse_args()
    bws = [float(x) for x in args.bandwidths_mbps.split(",") if x.strip()] or None
    rtts = [float(x) for x in args.rtt_list_ms.split(",") if x.strip()] or None
    return run(
        args.sf, args.bucket, args.object_key, args.region, args.out,
        args.num_queries, args.seed, bws, args.base_latency_ms,
        args.cape_cache_mb, args.parallelism, args.tc_iface,
        local_parquet=args.local_parquet, rtt_list_ms=rtts,
    )

if __name__ == "__main__":
    sys.exit(main())
