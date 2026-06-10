#!/usr/bin/env python3

from __future__ import annotations

import argparse
import datetime
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_BASE = REPO_ROOT / "benchmark" / "results"
RESET_SH = REPO_ROOT / "reset.sh"

def _run(cmd: List[str], cwd: Path = REPO_ROOT, check: bool = True,
         log_path: Path = None) -> int:
    logger.info(f"$ {' '.join(cmd)}")
    if log_path is None:
        rc = subprocess.run(cmd, cwd=str(cwd)).returncode
    else:
        with open(log_path, "ab") as f:
            proc = subprocess.Popen(cmd, cwd=str(cwd),
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT)
            for line in proc.stdout:
                f.write(line)
                sys.stdout.buffer.write(line)
                sys.stdout.flush()
            rc = proc.wait()
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc

def _latest_run_dir(after: datetime.datetime, exclude: Path = None) -> Path:
    candidates = []
    for d in RESULTS_BASE.iterdir():
        if d.is_symlink() or not d.is_dir():
            continue
        if exclude is not None and d.resolve() == exclude.resolve():
            continue
        try:
            mtime = datetime.datetime.fromtimestamp(d.stat().st_mtime)
        except OSError:
            continue
        if mtime >= after:
            candidates.append((mtime, d))
    if not candidates:
        raise RuntimeError(f"No run dir found after {after}")
    return sorted(candidates)[-1][1]

def main() -> int:
    parser = argparse.ArgumentParser(description="SieveDB scalability orchestrator (exp9)")
    parser.add_argument("--sfs", type=str, default="1,4,10",
                        help="Comma-separated scale factors (default: 1,4,10)")
    parser.add_argument("--dataset", type=str, default="tpch",
                        help="Dataset provider (default: tpch)")
    parser.add_argument("--config", type=str,
                        default="benchmark/benchmark_config.yaml",
                        help="YAML config")
    parser.add_argument("--no-reset", action="store_true",
                        help="Skip reset.sh between SFs (faster but DAGs may "
                             "accumulate; only safe for fresh runs)")
    parser.add_argument("--shard-size-kb", type=int, default=None,
                        help="Override shard size for all SFs.")
    parser.add_argument("--queries", type=int, default=None,
                        help="Override num_queries for hybrid (per SF). "
                             "Use a small value (e.g. 50) for fast scalability runs.")
    parser.add_argument("--only-tables", type=str, default=None,
                        help="Comma-separated tables to materialise (passed "
                             "through to run_benchmark). Cuts peak RAM at "
                             "high SF; supplier alone is unused by hybrid "
                             "templates. For SF=100, prefer 'lineitem' to "
                             "fit in memory while still exercising the "
                             "dominant hybrid query path.")
    args = parser.parse_args()

    try:
        sfs = sorted({int(x) for x in args.sfs.split(",") if x.strip()})
    except ValueError:
        logger.error(f"Invalid --sfs '{args.sfs}'; expected comma-separated ints.")
        return 1
    if not sfs:
        logger.error("No SFs to run.")
        return 1

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = RESULTS_BASE / f"{timestamp}_exp9_scalability"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Aggregate output dir: {out_dir}")

    csv_paths: Dict[int, str] = {}
    started_at = datetime.datetime.now()

    for i, sf in enumerate(sfs):
        logger.info("=" * 60)
        logger.info(f"SF = {sf}  ({i + 1}/{len(sfs)})")
        logger.info("=" * 60)

        per_sf_log = out_dir / f"sf{sf}.log"
        try:
            if not args.no_reset:
                _run([str(RESET_SH)], log_path=per_sf_log)

            cmd = [
                sys.executable, "-m", "benchmark.run_benchmark",
                "--sf", str(sf),
                "--experiments", "hybrid",
                "--dataset", args.dataset,
                "--config", args.config,
                "--hybrid-sweep-type", "cache_fraction",
            ]
            if args.shard_size_kb is not None:
                cmd += ["--shard-size-kb", str(args.shard_size_kb)]
            if args.queries is not None:
                cmd += ["--queries", str(args.queries)]
            if args.only_tables is not None:
                cmd += ["--only-tables", args.only_tables]

            run_started = datetime.datetime.now()
            _run(cmd, log_path=per_sf_log)

            run_dir = _latest_run_dir(
                run_started - datetime.timedelta(seconds=10),
                exclude=out_dir,
            )
            src = run_dir / f"exp4_hybrid_sf{sf}.csv"
            if not src.exists():
                matches = list(run_dir.glob("exp4_hybrid*.csv"))
                if not matches:
                    logger.error(
                        f"SF={sf}: no exp4_hybrid CSV in {run_dir}; skipping."
                    )
                    continue
                src = matches[0]

            dst = out_dir / f"exp4_hybrid_sf{sf}.csv"
            shutil.copy2(src, dst)
            csv_paths[sf] = str(dst)
            logger.info(f"SF={sf}: captured {src.name} → {dst}")
        except Exception as exc:
            logger.error(f"SF={sf} failed: {exc}; continuing with remaining SFs.")
            continue

    if csv_paths:
        from benchmark.plots.plot_scalability import plot_all
        logger.info(f"Generating cross-SF scalability plots from {len(csv_paths)} SFs...")
        plot_all(csv_paths, output_dir=str(out_dir))
    else:
        logger.error("No SFs produced CSVs; skipping plots.")

    metadata = {
        "experiment": "scalability",
        "exp_number": 9,
        "timestamp_start": started_at.isoformat(),
        "timestamp_end": datetime.datetime.now().isoformat(),
        "sfs": sfs,
        "dataset": args.dataset,
        "shard_size_kb": args.shard_size_kb,
        "csv_paths": csv_paths,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    logger.info(f"Done. Outputs in {out_dir}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
