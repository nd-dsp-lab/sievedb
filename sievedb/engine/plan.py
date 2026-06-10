import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import duckdb
import pyarrow as pa

from sievedb.engine.predicate import RangePredicate

logger = logging.getLogger(__name__)

class PlanType(Enum):
    CACHE_ONLY = "cache_only"
    PREDICATE_AWARE_SHARDING = "predicate_aware_sharding"
    SEPARABLE = "separable"
    FULL_FETCH = "full_fetch"

PUSHDOWN_ONLY_LEGACY = "pushdown_only"

@dataclass
class QueryPlan:
    plan_type: PlanType
    original_sql: str
    table_name: str

    cached_data: Optional[pa.Table] = None
    cache_predicate: Optional[RangePredicate] = None

    pushdown_predicate: Optional[RangePredicate] = None
    residual_predicate: Optional[RangePredicate] = None

    query_predicate: Optional[RangePredicate] = None

    cache_result: Optional[pa.Table] = None
    pushdown_result: Optional[pa.Table] = None
    final_result: Optional[pa.Table] = None

def build_plan(
    sql: str,
    table_name: str,
    query_pred: RangePredicate,
    cached_data: Optional[pa.Table],
    cache_pred: Optional[RangePredicate],
    residual_pred: Optional[RangePredicate],
    mode: str,
) -> QueryPlan:
    plan = QueryPlan(
        original_sql=sql,
        table_name=table_name,
        query_predicate=query_pred,
    )

    if mode == "no_opt":
        plan.plan_type = PlanType.FULL_FETCH
        plan.pushdown_predicate = None
        return plan

    if mode in ("predicate_aware_sharding", PUSHDOWN_ONLY_LEGACY):
        plan.plan_type = PlanType.PREDICATE_AWARE_SHARDING
        plan.pushdown_predicate = query_pred
        return plan

    if mode == "cache_only":
        if cached_data is not None and residual_pred is None:
            plan.plan_type = PlanType.CACHE_ONLY
            plan.cached_data = cached_data
            plan.cache_predicate = cache_pred
        elif cached_data is not None and residual_pred is not None:
            plan.plan_type = PlanType.SEPARABLE
            plan.cached_data = cached_data
            plan.cache_predicate = cache_pred
            plan.pushdown_predicate = residual_pred
        else:
            plan.plan_type = PlanType.FULL_FETCH
        return plan

    if cached_data is not None and residual_pred is None:
        plan.plan_type = PlanType.CACHE_ONLY
        plan.cached_data = cached_data
        plan.cache_predicate = cache_pred
    elif cached_data is not None and residual_pred is not None:
        plan.plan_type = PlanType.SEPARABLE
        plan.cached_data = cached_data
        plan.cache_predicate = cache_pred
        plan.residual_predicate = residual_pred
        plan.pushdown_predicate = residual_pred
    else:
        plan.plan_type = PlanType.PREDICATE_AWARE_SHARDING
        plan.pushdown_predicate = query_pred

    return plan

def execute_merge(
    cached_result: Optional[pa.Table],
    pushdown_result: Optional[pa.Table],
    original_sql: str,
    table_name: str,
) -> pa.Table:
    conn = duckdb.connect()

    parts = []

    if (cached_result is not None
            and cached_result.num_rows > 0
            and cached_result.num_columns > 0):
        conn.register("cached_part", cached_result)
        parts.append("SELECT * FROM cached_part")

    if (pushdown_result is not None
            and pushdown_result.num_rows > 0
            and pushdown_result.num_columns > 0):
        conn.register("pushdown_part", pushdown_result)
        parts.append("SELECT * FROM pushdown_part")

    if not parts:
        conn.close()
        return pa.table({})

    union_sql = " UNION ALL ".join(parts)
    conn.execute(f"CREATE TEMPORARY VIEW {table_name} AS {union_sql}")

    try:
        result = conn.execute(original_sql).fetch_arrow_table()
    except Exception as e:
        logger.warning(f"Merge query failed ({e}), falling back to simple union")
        result = conn.execute(f"SELECT * FROM {table_name}").fetch_arrow_table()
    finally:
        conn.close()

    return result

def apply_predicate_filter(
    data: pa.Table,
    predicate: RangePredicate,
) -> pa.Table:
    import pyarrow.compute as pc
    import math

    mask = None
    for attr, (lo, hi) in predicate.ranges.items():
        if attr not in data.column_names:
            continue
        col = data.column(attr)
        col_f64 = pc.cast(col, pa.float64())
        if lo != -math.inf:
            attr_mask = pc.greater_equal(col_f64, pa.scalar(lo, pa.float64()))
            mask = attr_mask if mask is None else pc.and_(mask, attr_mask)
        if hi != math.inf:
            attr_mask = pc.less_equal(col_f64, pa.scalar(hi, pa.float64()))
            mask = attr_mask if mask is None else pc.and_(mask, attr_mask)

    if mask is None:
        return data
    return data.filter(mask)
