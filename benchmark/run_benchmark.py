#!/usr/bin/env python3

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict

import yaml

from benchmark.datasets import DATASET_REGISTRY
from benchmark.experiments import EXPERIMENT_REGISTRY
from benchmark.infra import setup_infrastructure, load_contract_address
from benchmark.metrics import MetricsCollector, create_run_dir, save_run_metadata
from sievedb.config import SieveDBConfig
from sievedb.engine.query_engine import HybridQueryEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

RESULTS_BASE = "benchmark/results"

def load_benchmark_config(path: str) -> Dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        logger.warning(f"Config file {path} not found, using defaults.")
        return {}
    with open(config_path) as f:
        return yaml.safe_load(f) or {}

def apply_yaml_to_config(config: SieveDBConfig, bench_cfg: Dict[str, Any]):
    engine_cfg = bench_cfg.get("engine", {})
    cache_cfg = bench_cfg.get("cache", {})
    wan_cfg = bench_cfg.get("wan_simulation", {})

    if "target_shard_size_kb" in engine_cfg:
        config.target_shard_size = int(engine_cfg["target_shard_size_kb"] * 1024)

    for attr in (
        "dag_branching_factor", "parquet_compression",
        "ipfs_fetch_workers", "ipfs_upload_workers", "dag_traversal_workers",
    ):
        if attr in engine_cfg:
            setattr(config, attr, engine_cfg[attr])

    config.wan_simulate = bool(wan_cfg.get("enabled", False))
    if "base_latency_ms" in wan_cfg:
        config.wan_base_latency_ms = float(wan_cfg["base_latency_ms"])
    if "bandwidth_mbps" in wan_cfg:
        config.wan_bandwidth_mbps = float(wan_cfg["bandwidth_mbps"])

    if "max_mb" in cache_cfg:
        config.cache_max_bytes = int(cache_cfg["max_mb"] * 1024 * 1024)

    cache_attr_map = {
        "eviction_policy": "cache_eviction_policy",
    }
    for yaml_key, config_attr in cache_attr_map.items():
        if yaml_key in cache_cfg:
            setattr(config, config_attr, cache_cfg[yaml_key])

    if config.wan_simulate:
        logger.info(
            f"WAN simulation ON: base_latency={config.wan_base_latency_ms}ms, "
            f"bandwidth={config.wan_bandwidth_mbps}Mbps"
        )

def resolve_experiments(args_experiments: str, bench_cfg: Dict) -> list:
    if args_experiments != "all":
        return args_experiments.split(",")

    experiments = []
    for name, cls in EXPERIMENT_REGISTRY.items():
        if bench_cfg.get(cls.config_key, {}).get("enabled", 1):
            experiments.append(name)
    return experiments

def _run_single_dataset(
    dataset_name: str,
    experiments: list,
    sf: int,
    config,
    bench_cfg: dict,
    cluster,
    blockchain,
    multi_dataset: bool,
    run_dir,
    only_tables: list = None,
) -> dict:
    dataset_cls = DATASET_REGISTRY[dataset_name]
    dataset = dataset_cls()

    logger.info(f"Generating {dataset_name} SF={sf} data...")
    try:
        tables = dataset.generate(sf, only_tables=only_tables)
    except TypeError:
        tables = dataset.generate(sf)
    global_ranges = dataset.compute_global_ranges(tables)

    exp_classes = [EXPERIMENT_REGISTRY[e] for e in experiments if e in EXPERIMENT_REGISTRY]
    if any(getattr(cls, "needs_base_ingest", True) for cls in exp_classes):
        logger.info("Ingesting tables into IPFS + blockchain...")
        root_cids = dataset.ingest_all(tables, cluster, blockchain, config)
        logger.info(f"Root CIDs: {root_cids}")
    else:
        logger.info("Skipping base ingest (all experiments use their own 1D re-ingest).")
        root_cids = {}

    engine = HybridQueryEngine(
        config=config,
        ipfs=cluster.primary,
        root_cids=root_cids,
        global_ranges=global_ranges,
    )
    collector = MetricsCollector(output_dir=str(run_dir))

    csv_paths = {}
    for exp_name in experiments:
        exp_cls = EXPERIMENT_REGISTRY.get(exp_name)
        if exp_cls is None:
            logger.warning(
                f"Unknown experiment '{exp_name}'. "
                f"Available: {', '.join(EXPERIMENT_REGISTRY)}"
            )
            continue

        experiment = exp_cls(
            engine=engine,
            tables=tables,
            collector=collector,
            config=config,
            sf=sf,
            bench_cfg=bench_cfg,
            global_ranges=global_ranges,
            dataset=dataset,
            cluster=cluster,
            blockchain=blockchain,
        )

        experiment.run()

        if multi_dataset:
            filename = f"{experiment.file_prefix}_{dataset_name}_sf{sf}.csv"
        else:
            filename = experiment.output_filename()

        collector.save(filename)
        collector.clear()
        csv_path = str(run_dir / filename)
        import os
        if not os.path.exists(csv_path):
            logger.info(f"  No data produced for '{exp_name}' on dataset '{dataset_name}'; skipping plot.")
            continue
        csv_paths[exp_name] = csv_path

        if multi_dataset and exp_name in ("pushdown", "pushdown_ssb"):
            logger.info(
                f"  Skipping per-dataset plot for '{exp_name}' "
                f"(combined plot will be generated after all datasets)."
            )
        else:
            logger.info(f"Generating plots for {experiment.name}...")
            experiment.plot(csv_path, str(run_dir))

    return csv_paths

def main():
    parser = argparse.ArgumentParser(description="SieveDB Benchmark Runner")
    parser.add_argument("--sf", type=int, default=None,
                        help="Scale factor (overrides config)")
    parser.add_argument("--experiments", type=str, default="all",
                        help="Comma-separated: pushdown,cache,eviction,hybrid,micro,all")
    parser.add_argument("--dataset", type=str, default="tpch",
                        help=f"Dataset provider: {', '.join(DATASET_REGISTRY)}, all")
    parser.add_argument("--contract-address", type=str, default=None,
                        help="Deployed TableRegistry contract address")
    parser.add_argument("--queries", type=int, default=None,
                        help="Total number of queries (overrides config)")
    parser.add_argument("--config", type=str, default="benchmark/benchmark_config.yaml",
                        help="Path to benchmark YAML config file")
    parser.add_argument("--shard-size-kb", type=int, default=None,
                        help="Override target shard size (KB) for ingestion. "
                             "Applies to all experiments in this run. Use to keep "
                             "exp1 and exp7 on the same shard granularity for fair "
                             "comparison.")
    parser.add_argument("--hybrid-sweep-type", type=str, default=None,
                        choices=["bandwidth", "cache_fraction"],
                        help="Override experiment_hybrid.sweep_type. Used by "
                             "exp9 scalability runner to pin to a single "
                             "bandwidth + cache (sweep_type=cache_fraction "
                             "with single value).")
    parser.add_argument("--no-encryption", action="store_true",
                        help="Disable AES-256-GCM shard encryption (Web3DB "
                             "baseline mode for exp11 cross-system comparison; "
                             "do NOT use for MtDB/SieveDB runs).")
    parser.add_argument("--only-tables", type=str, default=None,
                        help="Comma-separated table names to load (others "
                             "generated by dbgen but not materialised). Cuts "
                             "peak RAM at high SF. Used by exp9 SF=100 to "
                             "fit lineitem-only ingest in memory.")
    args = parser.parse_args()

    bench_cfg = load_benchmark_config(args.config)
    global_cfg = bench_cfg.get("global", {})

    config = SieveDBConfig()
    apply_yaml_to_config(config, bench_cfg)

    if args.queries is not None:
        for k, v in bench_cfg.items():
            if isinstance(v, dict) and k.startswith("experiment_"):
                v["num_queries"] = args.queries
        logger.info(f"CLI override: num_queries = {args.queries} (all experiments).")

    if args.hybrid_sweep_type is not None:
        hyb = bench_cfg.setdefault("experiment_hybrid", {})
        hyb["sweep_type"] = args.hybrid_sweep_type
        if args.hybrid_sweep_type == "cache_fraction":
            hyb["cache_fractions"] = [hyb.get("fixed_cache_fraction", 0.20)]
        logger.info(
            f"CLI override: hybrid sweep_type = {args.hybrid_sweep_type}, "
            f"cache_fractions = {hyb.get('cache_fractions')}"
        )

    if args.no_encryption:
        config.encryption_enabled = False
        logger.info("CLI override: encryption_enabled = False (Web3DB mode).")

    if args.shard_size_kb is not None:
        config.target_shard_size = int(args.shard_size_kb * 1024)
        for k, v in bench_cfg.items():
            if isinstance(v, dict) and "target_shard_size_kb" in v:
                v.pop("target_shard_size_kb")
        logger.info(
            f"CLI override: target_shard_size = {args.shard_size_kb} KB "
            f"({config.target_shard_size} bytes); per-experiment overrides cleared."
        )

    sf = args.sf if args.sf is not None else global_cfg.get("scale_factor", 1)
    config.random_seed = global_cfg.get("random_seed", 42)

    if args.contract_address:
        config.contract_address = args.contract_address
    elif global_cfg.get("contract_address"):
        config.contract_address = global_cfg["contract_address"]
    else:
        config.contract_address = load_contract_address()

    if not config.contract_address:
        logger.error(
            "No contract address found. Deploy the contract first or set it in the config."
        )
        sys.exit(1)

    experiments = resolve_experiments(args.experiments, bench_cfg)

    if args.dataset == "all":
        dataset_names = list(DATASET_REGISTRY.keys())
    elif args.dataset in DATASET_REGISTRY:
        dataset_names = [args.dataset]
    else:
        logger.error(
            f"Unknown dataset '{args.dataset}'. "
            f"Available: {', '.join(DATASET_REGISTRY)}, all"
        )
        sys.exit(1)

    multi_dataset = len(dataset_names) > 1

    cluster, blockchain = setup_infrastructure(config)

    run_dir = create_run_dir(RESULTS_BASE)
    save_run_metadata(run_dir, bench_cfg, cli_args={
        "sf": sf,
        "experiments": experiments,
        "dataset": args.dataset,
        "config": args.config,
        "shard_size_kb": args.shard_size_kb,
        "contract_address": args.contract_address,
    })

    pushdown_csv_paths = {}
    multitable_csv_paths = {}
    for dataset_name in dataset_names:
        logger.info(f"{'=' * 60}")
        logger.info(f"DATASET: {dataset_name.upper()}")
        logger.info(f"{'=' * 60}")
        only_tables = (
            [t.strip() for t in args.only_tables.split(",") if t.strip()]
            if args.only_tables else None
        )
        csv_paths = _run_single_dataset(
            dataset_name=dataset_name,
            experiments=experiments,
            sf=sf,
            config=config,
            bench_cfg=bench_cfg,
            cluster=cluster,
            blockchain=blockchain,
            multi_dataset=multi_dataset,
            run_dir=run_dir,
            only_tables=only_tables,
        )
        for key in ("pushdown", "pushdown_ssb"):
            if key in csv_paths and csv_paths[key]:
                pushdown_csv_paths[dataset_name] = csv_paths[key]
        for key in ("multitable", "multitable_ssb"):
            if key in csv_paths and csv_paths[key]:
                multitable_csv_paths[dataset_name] = csv_paths[key]

    if multi_dataset and pushdown_csv_paths:
        from benchmark.plots.plot_pushdown import plot_combined
        logger.info("Generating combined pushdown plot across datasets...")
        plot_combined(pushdown_csv_paths, str(run_dir))

    if multi_dataset and len(multitable_csv_paths) > 1:
        from benchmark.plots.plot_multitable import (
            plot_combined as mt_plot_combined,
            plot_combined_breakdown as mt_plot_breakdown,
        )
        logger.info("Generating combined multitable plot across datasets...")
        mt_plot_combined(multitable_csv_paths, str(run_dir))
        logger.info("Generating combined multitable breakdown plot...")
        mt_plot_breakdown(multitable_csv_paths, str(run_dir))

    logger.info("All experiments complete.")

if __name__ == "__main__":
    main()
