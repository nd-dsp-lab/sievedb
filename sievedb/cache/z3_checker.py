import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple
import math

from z3 import Real, Solver, And, Or, Not, sat, unsat, unknown

from sievedb.engine.predicate import RangePredicate

logger = logging.getLogger(__name__)

class ContainmentResult(Enum):
    FULL_HIT = "full_hit"
    PARTIAL_HIT = "partial_hit"
    MISS = "miss"

@dataclass
class CheckResult:
    disposition: ContainmentResult
    residual: Optional[List[RangePredicate]] = None
    coverage_ratio: float = 0.0
    z3_time_ms: float = 0.0

def check_containment(
    query_pred: RangePredicate,
    cached_pred: RangePredicate,
) -> CheckResult:
    start = time.perf_counter()

    all_attrs = set(query_pred.ranges.keys()) | set(cached_pred.ranges.keys())

    if not all_attrs:
        elapsed = (time.perf_counter() - start) * 1000
        return CheckResult(
            disposition=ContainmentResult.FULL_HIT,
            z3_time_ms=elapsed,
            coverage_ratio=1.0,
        )

    z3_vars = {attr: Real(attr) for attr in all_attrs}

    pn_constraints = []
    for attr in all_attrs:
        lo, hi = query_pred.get_bound(attr)
        x = z3_vars[attr]
        if lo != -math.inf:
            pn_constraints.append(x >= lo)
        if hi != math.inf:
            pn_constraints.append(x <= hi)

    not_pc_parts = []
    for attr in all_attrs:
        lo, hi = cached_pred.get_bound(attr)
        x = z3_vars[attr]
        if lo != -math.inf:
            not_pc_parts.append(x < lo)
        if hi != math.inf:
            not_pc_parts.append(x > hi)

    if not not_pc_parts:
        elapsed = (time.perf_counter() - start) * 1000
        return CheckResult(
            disposition=ContainmentResult.FULL_HIT,
            z3_time_ms=elapsed,
            coverage_ratio=1.0,
        )

    solver = Solver()
    solver.set("timeout", 5000)

    if pn_constraints:
        solver.add(And(pn_constraints))
    solver.add(Or(not_pc_parts))

    result = solver.check()
    elapsed = (time.perf_counter() - start) * 1000

    if result == unsat:
        return CheckResult(
            disposition=ContainmentResult.FULL_HIT,
            z3_time_ms=elapsed,
            coverage_ratio=1.0,
        )

    if not query_pred.overlaps(cached_pred):
        return CheckResult(
            disposition=ContainmentResult.MISS,
            z3_time_ms=elapsed,
            coverage_ratio=0.0,
        )

    residual_boxes = query_pred.compute_residual_boxes(cached_pred)
    coverage = _compute_coverage(query_pred, cached_pred)

    return CheckResult(
        disposition=ContainmentResult.PARTIAL_HIT,
        residual=residual_boxes,
        z3_time_ms=elapsed,
        coverage_ratio=coverage,
    )

def _compute_coverage(
    query: RangePredicate, cached: RangePredicate
) -> float:
    coverage = 1.0

    for attr, (q_lo, q_hi) in query.ranges.items():
        c_lo, c_hi = cached.get_bound(attr)

        LARGE = 1e9
        eff_q_lo = max(q_lo, -LARGE) if q_lo != -math.inf else -LARGE
        eff_q_hi = min(q_hi, LARGE) if q_hi != math.inf else LARGE
        eff_c_lo = max(c_lo, -LARGE) if c_lo != -math.inf else -LARGE
        eff_c_hi = min(c_hi, LARGE) if c_hi != math.inf else LARGE

        q_range = eff_q_hi - eff_q_lo
        if q_range <= 0:
            continue

        overlap_lo = max(eff_q_lo, eff_c_lo)
        overlap_hi = min(eff_q_hi, eff_c_hi)
        overlap = max(0.0, overlap_hi - overlap_lo)

        coverage *= overlap / q_range

    return coverage

def batch_check_containment(
    query_pred: RangePredicate,
    cached_entries: list,
) -> Tuple[Optional[int], CheckResult]:
    best_idx = None
    best_result = CheckResult(disposition=ContainmentResult.MISS, z3_time_ms=0.0)
    total_z3_time = 0.0

    for idx, cached_pred in cached_entries:
        result = check_containment(query_pred, cached_pred)
        total_z3_time += result.z3_time_ms

        if result.disposition == ContainmentResult.FULL_HIT:
            result.z3_time_ms = total_z3_time
            return idx, result

        if result.coverage_ratio > best_result.coverage_ratio:
            best_idx = idx
            best_result = result

    best_result.z3_time_ms = total_z3_time

    if best_idx is not None and best_result.disposition == ContainmentResult.MISS:
        best_idx = None

    return best_idx, best_result
