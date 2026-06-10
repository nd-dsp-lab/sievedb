from __future__ import annotations

import logging
from typing import Dict

import pyarrow as pa
import pyarrow.compute as pc

from benchmark.datasets.tpch import TPCH_TABLES_1D
from benchmark.experiments.base import BaseExperiment
from benchmark.workloads.exp4_hybrid import (
    HYBRID_TEMPLATES,
    Exp4QueryTemplate,
    generate_hybrid_workload,
)
from sievedb.local_backend import LocalDiskCluster
from sievedb.reorganizer.dag_builder import build_dag
from sievedb.reorganizer.partitioner import partition_table

LINEITEM_TEMPLATES = [t for t in HYBRID_TEMPLATES if t.table_name == "lineitem"]

logger = logging.getLogger(__name__)

class ComparisonExperiment(BaseExperiment):

    name = "Cross-System Comparison (Web3DB only)"
    config_key = "experiment_comparison"
    file_prefix = "exp11_comparison"
    needs_base_ingest = False

    def _ingest_1d_plaintext(self) -> tuple[Dict[str, str], Dict[str, Dict[str, float]]]:
        cluster = self.kwargs["cluster"]
        config = self.config

        prior_enc = config.encryption_enabled
        config.encryption_enabled = False
        try:
            root_cids: Dict[str, str] = {}
            global_ranges: Dict[str, Dict[str, float]] = {}
            touched_tables = {t.table_name for t in LINEITEM_TEMPLATES}

            for table_name, table in self.tables.items():
                if table_name not in touched_tables:
                    continue
                meta = TPCH_TABLES_1D.get(table_name)
                if meta is None:
                    continue

                logger.info(
                    "[Exp11/Web3DB] re-ingesting '%s' with 1D partition on %s "
                    "(encryption_enabled=False)",
                    table_name, meta.partition_attrs,
                )
                shards = partition_table(
                    table, meta.partition_attrs, config.target_shard_size,
                )
                cid = build_dag(shards, cluster, config)
                root_cids[table_name] = cid

                ranges: Dict[str, float] = {}
                for attr in meta.partition_attrs:
                    col = table.column(attr)
                    lo = float(pc.min(col).as_py())
                    hi = float(pc.max(col).as_py())
                    ranges[attr] = (hi - lo) if hi > lo else 1.0
                global_ranges[table_name] = ranges
        finally:
            config.encryption_enabled = prior_enc

        return root_cids, global_ranges

    def run(self):
        self.log_header()

        run_web3db = self.exp_config.get("run_web3db", True)
        run_enclavedb = self.exp_config.get("run_enclavedb", True)

        if run_web3db:
            original_root_cids = dict(self.engine.root_cids)
            original_global_ranges = dict(self.engine.global_ranges)
            original_enc = self.config.encryption_enabled

            new_root_cids, new_global_ranges = self._ingest_1d_plaintext()
            self.engine.root_cids.update(new_root_cids)
            self.engine.global_ranges.update(new_global_ranges)

            self.config.encryption_enabled = False
            self.engine.encryptor.enabled = False

            logger.info("[Exp11] switched to Web3DB mode (plaintext ingest + decrypt off)")

            try:
                self._run_web3db()
            finally:
                self.engine.root_cids = original_root_cids
                self.engine.global_ranges = original_global_ranges
                self.config.encryption_enabled = original_enc
                self.engine.encryptor.enabled = original_enc
                logger.info("[Exp11] restored encryption state + root CIDs (post Web3DB)")
        else:
            logger.info("[Exp11] run_web3db=False -- skipping Web3DB inline run "
                        "(use extract_exp11_from_exp9.py to derive web3db rows)")

        if run_enclavedb:
            self._run_enclavedb_full()
        else:
            logger.info("[Exp11] run_enclavedb=False -- skipping EnclaveDB inline run")

    def _run_web3db(self):
        num_queries: int = self.get_param("num_queries", 50)
        warmup_cfg = self.bench_cfg.get("warmup", {}) or {}
        num_warmup: int = self.get_param(
            "num_warmup_queries", warmup_cfg.get("num_warmup_queries", 0),
        )
        warmup_seed: int = warmup_cfg.get("warmup_seed_offset", 10_000)
        fixed_bw: float = self.exp_config.get("fixed_bandwidth_mbps", 100.0)

        wl = self.exp_config.get("workload", {}) or {}
        wl_params = dict(
            drill_down_ratio=wl.get("drill_down_ratio", 0.60),
            cross_aggregate_ratio=wl.get("cross_aggregate_ratio", 0.20),
            exploratory_ratio=wl.get("exploratory_ratio", 0.20),
            zipf_alpha=wl.get("zipf_alpha", 1.0),
            exploratory_selectivity=tuple(wl.get("exploratory_selectivity", [0.05, 0.20])),
            drill_shift=tuple(wl.get("drill_shift", [0.0, 0.05])),
        )

        original_bw = self.config.wan_bandwidth_mbps
        original_wan = self.config.wan_simulate
        self.config.wan_simulate = True
        self.config.wan_bandwidth_mbps = float(fixed_bw)

        try:
            shared_history = None
            if num_warmup > 0:
                _, shared_history = generate_hybrid_workload(
                    self.tables, num_queries=num_warmup, seed=warmup_seed,
                    templates=LINEITEM_TEMPLATES,
                    return_history=True,
                    **wl_params,
                )
                self.config.wan_simulate = False
                for wq in shared_history:
                    pass
                self.config.wan_simulate = True

            self.reset_caches()
            logger.info(
                "[Exp11/Web3DB] running no_opt at bw=%.0f Mbps, encryption=OFF",
                fixed_bw,
            )
            queries = generate_hybrid_workload(
                self.tables, num_queries=num_queries,
                seed=self.config.random_seed,
                templates=LINEITEM_TEMPLATES,
                initial_history=shared_history,
                **wl_params,
            )

            for q in queries:
                _, metrics = self.engine.execute(
                    sql=q["sql"],
                    table_name=q["table_name"],
                    mode="no_opt",
                    query_id=q["query_id"],
                    stream_id=0,
                    scale_factor=self.sf,
                )
                self.collector.record(
                    metrics,
                    extra={
                        "experiment": "comparison",
                        "system": "web3db",
                        "bandwidth_mbps": fixed_bw,
                        "encryption_enabled": False,
                        "workload_class": q["workload_class"],
                    },
                )
            logger.info("[Exp11/Web3DB] done.")
        finally:
            self.config.wan_bandwidth_mbps = original_bw
            self.config.wan_simulate = original_wan

    def _run_enclavedb_full(self):
        import shutil
        import tempfile

        tmp_root = tempfile.mkdtemp(prefix="sievedb_enclavedb_")
        local_cluster = LocalDiskCluster(root_dir=tmp_root)
        original_ipfs = self.engine.ipfs
        original_root_cids = dict(self.engine.root_cids)
        original_global_ranges = dict(self.engine.global_ranges)
        original_wan = self.config.wan_simulate
        original_enc = self.config.encryption_enabled
        self.config.encryption_enabled = True
        self.engine.encryptor.enabled = True

        logger.info("[Exp11/EnclaveDB] local-disk re-ingest at %s (encryption=ON)", tmp_root)
        try:
            new_root_cids, new_global_ranges = self._ingest_1d_local(local_cluster)
            self.engine.root_cids.update(new_root_cids)
            self.engine.global_ranges.update(new_global_ranges)
            self.engine.ipfs = local_cluster.primary

            self.config.wan_simulate = False

            self._run_enclavedb()
        finally:
            self.engine.ipfs = original_ipfs
            self.engine.root_cids = original_root_cids
            self.engine.global_ranges = original_global_ranges
            self.config.wan_simulate = original_wan
            self.config.encryption_enabled = original_enc
            self.engine.encryptor.enabled = original_enc
            shutil.rmtree(tmp_root, ignore_errors=True)
            logger.info("[Exp11/EnclaveDB] restored ipfs cluster + cleaned %s", tmp_root)

    def _ingest_1d_local(self, local_cluster):
        config = self.config
        root_cids: Dict[str, str] = {}
        global_ranges: Dict[str, Dict[str, float]] = {}
        touched_tables = {t.table_name for t in LINEITEM_TEMPLATES}
        for table_name, table in self.tables.items():
            if table_name not in touched_tables:
                continue
            meta = TPCH_TABLES_1D.get(table_name)
            if meta is None:
                continue
            logger.info(
                "[Exp11/EnclaveDB] re-ingesting '%s' onto local disk", table_name,
            )
            shards = partition_table(
                table, meta.partition_attrs, config.target_shard_size,
            )
            cid = build_dag(shards, local_cluster, config)
            root_cids[table_name] = cid
            ranges: Dict[str, float] = {}
            for attr in meta.partition_attrs:
                col = table.column(attr)
                lo = float(pc.min(col).as_py())
                hi = float(pc.max(col).as_py())
                ranges[attr] = (hi - lo) if hi > lo else 1.0
            global_ranges[table_name] = ranges
        return root_cids, global_ranges

    def _run_enclavedb(self):
        num_queries: int = self.get_param("num_queries", 50)
        wl = self.exp_config.get("workload", {}) or {}
        wl_params = dict(
            drill_down_ratio=wl.get("drill_down_ratio", 0.60),
            cross_aggregate_ratio=wl.get("cross_aggregate_ratio", 0.20),
            exploratory_ratio=wl.get("exploratory_ratio", 0.20),
            zipf_alpha=wl.get("zipf_alpha", 1.0),
            exploratory_selectivity=tuple(wl.get("exploratory_selectivity", [0.05, 0.20])),
            drill_shift=tuple(wl.get("drill_shift", [0.0, 0.05])),
        )

        self.reset_caches()
        logger.info("[Exp11/EnclaveDB] running no_opt on local disk, encryption=ON, WAN=off")
        queries = generate_hybrid_workload(
            self.tables, num_queries=num_queries,
            seed=self.config.random_seed,
            templates=LINEITEM_TEMPLATES,
            **wl_params,
        )

        for q in queries:
            _, metrics = self.engine.execute(
                sql=q["sql"],
                table_name=q["table_name"],
                mode="no_opt",
                query_id=q["query_id"],
                stream_id=0,
                scale_factor=self.sf,
            )
            self.collector.record(
                metrics,
                extra={
                    "experiment": "comparison",
                    "system": "enclavedb",
                    "bandwidth_mbps": 0.0,
                    "encryption_enabled": True,
                    "workload_class": q["workload_class"],
                },
            )
        logger.info("[Exp11/EnclaveDB] done.")

    def plot(self, csv_path: str, fig_dir: str):
        from benchmark.plots.plot_comparison import plot_all
        plot_all(csv_path, fig_dir)
