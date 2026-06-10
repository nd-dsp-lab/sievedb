from __future__ import annotations

import logging
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

logger = logging.getLogger(__name__)

@dataclass
class Exp4QueryTemplate:
    name: str
    sql_template: str
    table_name: str
    param_attr: str
    predicate: str
    query_type: str = "aggregation"

HYBRID_TEMPLATES: List[Exp4QueryTemplate] = [
    Exp4QueryTemplate(
        name="lineitem_qty_rev_by_flag",
        sql_template=(
            "SELECT l_returnflag, l_linestatus, "
            "SUM(l_extendedprice * (1 - l_discount)) AS revenue, "
            "COUNT(*) AS cnt FROM lineitem "
            "WHERE l_quantity BETWEEN {lo} AND {hi} "
            "GROUP BY l_returnflag, l_linestatus"
        ),
        table_name="lineitem", param_attr="l_quantity", predicate="between",
    ),
    Exp4QueryTemplate(
        name="lineitem_qty_by_shipmode",
        sql_template=(
            "SELECT l_shipmode, SUM(l_quantity) AS total_qty, "
            "AVG(l_extendedprice) AS avg_price, COUNT(*) AS cnt "
            "FROM lineitem WHERE l_quantity BETWEEN {lo} AND {hi} "
            "GROUP BY l_shipmode"
        ),
        table_name="lineitem", param_attr="l_quantity", predicate="between",
    ),

    Exp4QueryTemplate(
        name="lineitem_price_by_status",
        sql_template=(
            "SELECT l_linestatus, "
            "SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS charge, "
            "COUNT(*) AS cnt FROM lineitem "
            "WHERE l_extendedprice BETWEEN {lo} AND {hi} "
            "GROUP BY l_linestatus"
        ),
        table_name="lineitem", param_attr="l_extendedprice", predicate="between",
    ),
    Exp4QueryTemplate(
        name="lineitem_price_summary",
        sql_template=(
            "SELECT COUNT(*) AS cnt, AVG(l_extendedprice) AS avg_price, "
            "SUM(l_extendedprice) AS total FROM lineitem "
            "WHERE l_extendedprice BETWEEN {lo} AND {hi}"
        ),
        table_name="lineitem", param_attr="l_extendedprice", predicate="between",
    ),

    Exp4QueryTemplate(
        name="orders_revenue_by_priority",
        sql_template=(
            "SELECT o_orderpriority, COUNT(*) AS cnt, "
            "SUM(o_totalprice) AS total, AVG(o_totalprice) AS avg_val "
            "FROM orders WHERE o_totalprice BETWEEN {lo} AND {hi} "
            "GROUP BY o_orderpriority"
        ),
        table_name="orders", param_attr="o_totalprice", predicate="between",
    ),
    Exp4QueryTemplate(
        name="orders_stats_by_status",
        sql_template=(
            "SELECT o_orderstatus, MIN(o_totalprice) AS min_p, "
            "MAX(o_totalprice) AS max_p, AVG(o_totalprice) AS avg_p, "
            "COUNT(*) AS cnt FROM orders "
            "WHERE o_totalprice BETWEEN {lo} AND {hi} "
            "GROUP BY o_orderstatus"
        ),
        table_name="orders", param_attr="o_totalprice", predicate="between",
    ),

    Exp4QueryTemplate(
        name="customer_balance_by_segment",
        sql_template=(
            "SELECT c_mktsegment, COUNT(*) AS cnt, "
            "AVG(c_acctbal) AS avg_bal, SUM(c_acctbal) AS total "
            "FROM customer WHERE c_acctbal BETWEEN {lo} AND {hi} "
            "GROUP BY c_mktsegment"
        ),
        table_name="customer", param_attr="c_acctbal", predicate="between",
    ),
    Exp4QueryTemplate(
        name="customer_balance_by_nation",
        sql_template=(
            "SELECT c_nationkey, COUNT(*) AS cnt, "
            "SUM(c_acctbal) AS total_bal "
            "FROM customer WHERE c_acctbal BETWEEN {lo} AND {hi} "
            "GROUP BY c_nationkey"
        ),
        table_name="customer", param_attr="c_acctbal", predicate="between",
    ),

    Exp4QueryTemplate(
        name="part_price_by_mfgr",
        sql_template=(
            "SELECT p_mfgr, COUNT(*) AS cnt, "
            "AVG(p_retailprice) AS avg_price "
            "FROM part WHERE p_retailprice BETWEEN {lo} AND {hi} "
            "GROUP BY p_mfgr"
        ),
        table_name="part", param_attr="p_retailprice", predicate="between",
    ),
    Exp4QueryTemplate(
        name="part_price_by_brand",
        sql_template=(
            "SELECT p_brand, COUNT(*) AS cnt, "
            "SUM(p_retailprice) AS total_price "
            "FROM part WHERE p_retailprice BETWEEN {lo} AND {hi} "
            "GROUP BY p_brand"
        ),
        table_name="part", param_attr="p_retailprice", predicate="between",
    ),

    Exp4QueryTemplate(
        name="partsupp_inventory_value",
        sql_template=(
            "SELECT SUM(ps_supplycost * ps_availqty) AS inv_value, "
            "AVG(ps_supplycost) AS avg_cost, COUNT(*) AS cnt "
            "FROM partsupp WHERE ps_supplycost BETWEEN {lo} AND {hi}"
        ),
        table_name="partsupp", param_attr="ps_supplycost", predicate="between",
    ),
    Exp4QueryTemplate(
        name="partsupp_cost_summary",
        sql_template=(
            "SELECT COUNT(*) AS cnt, AVG(ps_supplycost) AS avg_cost, "
            "AVG(ps_availqty) AS avg_qty "
            "FROM partsupp WHERE ps_supplycost BETWEEN {lo} AND {hi}"
        ),
        table_name="partsupp", param_attr="ps_supplycost", predicate="between",
    ),
]

def _get_attr_range(
    tables: Dict[str, pa.Table], table: str, attr: str
) -> Tuple[float, float]:
    col = tables[table].column(attr)
    return (float(pc.min(col).as_py()), float(pc.max(col).as_py()))

def _sibling_key(t: Exp4QueryTemplate) -> Tuple[str, str]:
    return (t.table_name, t.param_attr)

def _zipf_index(n: int, alpha: float, rng: np.random.Generator) -> int:
    if n <= 1:
        return 0
    ranks = np.arange(1, n + 1, dtype=float)
    weights = 1.0 / np.power(ranks, alpha)
    weights /= weights.sum()
    return int(rng.choice(n, p=weights))

def generate_hybrid_workload(
    tables: Dict[str, pa.Table],
    num_queries: int = 300,
    seed: int = 42,
    *,
    drill_down_ratio: float = 0.50,
    cross_aggregate_ratio: float = 0.15,
    exploratory_ratio: float = 0.35,
    zipf_alpha: float = 1.0,
    exploratory_selectivity: Tuple[float, float] = (0.05, 0.25),
    drill_shift: Tuple[float, float] = (0.00, 0.05),
    history_per_space: int = 5,
    templates: Optional[List[Exp4QueryTemplate]] = None,
    initial_history: Optional[Dict] = None,
    return_history: bool = False,
    quantize_bins: Optional[int] = None,
) -> "List[Dict] | Tuple[List[Dict], Dict]":
    templates = templates or HYBRID_TEMPLATES

    ratios = np.array(
        [drill_down_ratio, cross_aggregate_ratio, exploratory_ratio],
        dtype=float,
    )
    if ratios.sum() <= 0:
        raise ValueError("All workload ratios are zero")
    ratios = ratios / ratios.sum()
    mode_names = ["drill_down", "cross_aggregate", "exploratory"]

    rng_py = random.Random(seed)
    rng_np = np.random.default_rng(seed)

    sibling_groups: Dict[Tuple[str, str], List[Exp4QueryTemplate]] = defaultdict(list)
    for t in templates:
        sibling_groups[_sibling_key(t)].append(t)

    sib_keys = list(sibling_groups.keys())
    n_groups = len(sib_keys)

    ranks = np.arange(1, n_groups + 1, dtype=float)
    group_weights = 1.0 / np.power(ranks, zipf_alpha)
    group_weights /= group_weights.sum()

    history: Dict[Tuple[str, str], List[Tuple[Optional[float], Optional[float]]]] = \
        defaultdict(list)
    if initial_history:
        for k, v in initial_history.items():
            history[k] = list(v[-history_per_space:])

    attr_ranges: Dict[Tuple[str, str], Tuple[float, float]] = {}
    for key in sib_keys:
        table, attr = key
        attr_ranges[key] = _get_attr_range(tables, table, attr)

    stream: List[Dict] = []

    for q_idx in range(num_queries):
        gi = int(rng_np.choice(n_groups, p=group_weights))
        sib_key = sib_keys[gi]
        attr_min, attr_max = attr_ranges[sib_key]
        attr_rng = max(attr_max - attr_min, 1e-9)

        roll = rng_py.random()
        if roll < ratios[0]:
            wclass = "drill_down"
        elif roll < ratios[0] + ratios[1]:
            wclass = "cross_aggregate"
        else:
            wclass = "exploratory"

        hist = history[sib_key]
        if wclass != "exploratory" and not hist:
            wclass = "exploratory"

        if wclass in ("drill_down", "cross_aggregate"):
            hi_idx = _zipf_index(len(hist), 1.5, rng_np)
            prev_lo, prev_hi = hist[-(hi_idx + 1)]
        else:
            prev_lo = prev_hi = None

        siblings = sibling_groups[sib_key]
        if wclass == "cross_aggregate" and len(siblings) >= 2:
            template = rng_py.choice(siblings)
        else:
            template = rng_py.choice(siblings)

        params: Dict[str, float] = {}

        if template.predicate == "between":
            sel_lo, sel_hi = exploratory_selectivity
            sel = rng_py.uniform(sel_lo, sel_hi)
            width = sel * attr_rng

            if wclass == "cross_aggregate" and prev_lo is not None and prev_hi is not None:
                lo, hi = prev_lo, prev_hi
            elif wclass == "drill_down" and prev_lo is not None and prev_hi is not None:
                prev_width = prev_hi - prev_lo
                shrink = rng_py.uniform(0.3, 0.7)
                new_width = max(prev_width * shrink, attr_rng * 0.01)
                inner_start = rng_py.uniform(prev_lo, max(prev_lo, prev_hi - new_width))
                lo = inner_start
                hi = lo + new_width
            else:
                lo = attr_min + rng_py.uniform(0, max(0, attr_rng - width))
                hi = lo + width
            if quantize_bins and quantize_bins > 1:
                step = attr_rng / quantize_bins
                lo = attr_min + round((lo - attr_min) / step) * step
                hi = attr_min + round((hi - attr_min) / step) * step
                if hi <= lo:
                    hi = lo + step
            params["lo"] = round(lo, 2)
            params["hi"] = round(hi, 2)
            hist_entry: Tuple[Optional[float], Optional[float]] = (
                params["lo"], params["hi"],
            )

        elif template.predicate == "lo":
            if wclass == "cross_aggregate" and prev_lo is not None:
                lo = prev_lo
            elif wclass == "drill_down" and prev_lo is not None:
                shift = rng_py.uniform(*drill_shift) * attr_rng
                lo = min(attr_max, prev_lo + shift)
            else:
                sel_lo, sel_hi = exploratory_selectivity
                sel = rng_py.uniform(sel_lo, sel_hi)
                lo = attr_min + (1.0 - sel) * attr_rng
            if quantize_bins and quantize_bins > 1:
                step = attr_rng / quantize_bins
                lo = attr_min + round((lo - attr_min) / step) * step
            params["lo"] = round(lo, 2)
            hist_entry = (params["lo"], None)

        else:
            if wclass == "cross_aggregate" and prev_hi is not None:
                hi = prev_hi
            elif wclass == "drill_down" and prev_hi is not None:
                shift = rng_py.uniform(*drill_shift) * attr_rng
                hi = max(attr_min, prev_hi - shift)
            else:
                sel_lo, sel_hi = exploratory_selectivity
                sel = rng_py.uniform(sel_lo, sel_hi)
                hi = attr_min + sel * attr_rng
            if quantize_bins and quantize_bins > 1:
                step = attr_rng / quantize_bins
                hi = attr_min + round((hi - attr_min) / step) * step
            params["hi"] = round(hi, 2)
            hist_entry = (None, params["hi"])

        sql = template.sql_template.format(**params)

        hist.append(hist_entry)
        if len(hist) > history_per_space:
            hist.pop(0)

        stream.append({
            "query_id": q_idx,
            "sql": sql,
            "table_name": template.table_name,
            "template_name": template.name,
            "query_type": template.query_type,
            "workload_class": wclass,
            "params": params,
        })

    counts: Dict[str, int] = defaultdict(int)
    for q in stream:
        counts[q["workload_class"]] += 1
    logger.info(
        "[exp4-workload] %d queries: drill=%d, cross-agg=%d, exploratory=%d",
        num_queries, counts["drill_down"],
        counts["cross_aggregate"], counts["exploratory"],
    )

    if return_history:
        return stream, {k: list(v) for k, v in history.items()}
    return stream
