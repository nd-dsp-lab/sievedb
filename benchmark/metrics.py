import csv
import json
import logging
import os
import subprocess
from datetime import datetime
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

from sievedb.engine.query_engine import QueryMetrics

logger = logging.getLogger(__name__)

METRICS_FIELDS = [
    "query_id", "stream_id", "sql", "mode", "scale_factor",
    "e2e_latency_ms", "cache_disposition", "z3_check_time_ms",
    "shards_total", "shards_pruned", "shards_fetched",
    "bytes_transferred", "dag_traversal_time_ms",
    "ipfs_fetch_time_ms", "duckdb_exec_time_ms", "decrypt_time_ms",
    "cache_size_bytes", "cache_entries", "pruning_ratio",
    "result_rows",
]

def _git_commit_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"

def create_run_dir(base_dir: str = "benchmark/results") -> Path:
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = base / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    latest = base / "latest"
    if latest.is_symlink() or latest.exists():
        latest.unlink()
    latest.symlink_to(run_dir.name)

    logger.info(f"Results directory: {run_dir}")
    return run_dir

def save_run_metadata(
    run_dir: Path,
    bench_cfg: Dict[str, Any],
    cli_args: Optional[Dict[str, Any]] = None,
):
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "git_commit": _git_commit_hash(),
        "benchmark_config": bench_cfg,
    }
    if cli_args:
        metadata["cli_args"] = cli_args
    path = run_dir / "metadata.json"
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    logger.info(f"Saved run metadata to {path}")

class MetricsCollector:

    def __init__(self, output_dir: str = "benchmark/results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._records: List[Dict] = []

    def record(self, metrics: QueryMetrics, extra: Dict = None):
        record = {}
        for f in METRICS_FIELDS:
            record[f] = getattr(metrics, f, "")
        if extra:
            record.update(extra)
        self._records.append(record)

    def save(self, filename: str):
        filepath = self.output_dir / filename
        if not self._records:
            logger.warning("No metrics to save")
            return

        all_fields = list(self._records[0].keys())
        with open(filepath, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_fields)
            writer.writeheader()
            writer.writerows(self._records)

        logger.info(f"Saved {len(self._records)} records to {filepath}")

    def clear(self):
        self._records.clear()

    @property
    def records(self) -> List[Dict]:
        return self._records

def load_metrics(filepath: str) -> List[Dict]:
    records = []
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key in row:
                if key in ("sql", "mode", "cache_disposition"):
                    continue
                try:
                    if "." in str(row[key]):
                        row[key] = float(row[key])
                    else:
                        row[key] = int(row[key])
                except (ValueError, TypeError):
                    pass
            records.append(row)
    return records
