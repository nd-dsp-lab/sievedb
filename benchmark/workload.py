import logging
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa

from benchmark.datasets.tpch import TPCH_TABLES

logger = logging.getLogger(__name__)

@dataclass
class QueryTemplate:
    name: str
    sql_template: str
    table_name: str
    param_attrs: List[str]
    query_type: str

SINGLE_TABLE_SCANS = [
    QueryTemplate(
        name="lineitem_quantity_price",
        sql_template=(
            "SELECT * FROM lineitem "
            "WHERE l_quantity > {l_quantity_lo} "
            "AND l_extendedprice < {l_extendedprice_hi}"
        ),
        table_name="lineitem",
        param_attrs=["l_quantity", "l_extendedprice"],
        query_type="scan",
    ),
    QueryTemplate(
        name="lineitem_discount_tax",
        sql_template=(
            "SELECT * FROM lineitem "
            "WHERE l_discount > {l_discount_lo} "
            "AND l_tax < {l_tax_hi}"
        ),
        table_name="lineitem",
        param_attrs=["l_discount", "l_tax"],
        query_type="scan",
    ),
    QueryTemplate(
        name="orders_price",
        sql_template=(
            "SELECT * FROM orders "
            "WHERE o_totalprice > {o_totalprice_lo}"
        ),
        table_name="orders",
        param_attrs=["o_totalprice"],
        query_type="scan",
    ),
    QueryTemplate(
        name="customer_balance",
        sql_template=(
            "SELECT * FROM customer "
            "WHERE c_acctbal > {c_acctbal_lo}"
        ),
        table_name="customer",
        param_attrs=["c_acctbal"],
        query_type="scan",
    ),
    QueryTemplate(
        name="part_size_price",
        sql_template=(
            "SELECT * FROM part "
            "WHERE p_size > {p_size_lo} AND p_retailprice < {p_retailprice_hi}"
        ),
        table_name="part",
        param_attrs=["p_size", "p_retailprice"],
        query_type="scan",
    ),
]

AGGREGATION_QUERIES = [
    QueryTemplate(
        name="lineitem_sum_quantity",
        sql_template=(
            "SELECT SUM(l_quantity), AVG(l_extendedprice), COUNT(*) "
            "FROM lineitem "
            "WHERE l_quantity > {l_quantity_lo} "
            "AND l_extendedprice < {l_extendedprice_hi}"
        ),
        table_name="lineitem",
        param_attrs=["l_quantity", "l_extendedprice"],
        query_type="aggregation",
    ),
    QueryTemplate(
        name="orders_avg_price",
        sql_template=(
            "SELECT AVG(o_totalprice), COUNT(*) "
            "FROM orders "
            "WHERE o_totalprice > {o_totalprice_lo}"
        ),
        table_name="orders",
        param_attrs=["o_totalprice"],
        query_type="aggregation",
    ),
    QueryTemplate(
        name="partsupp_cost_agg",
        sql_template=(
            "SELECT SUM(ps_supplycost), AVG(ps_availqty) "
            "FROM partsupp "
            "WHERE ps_supplycost > {ps_supplycost_lo} "
            "AND ps_availqty > {ps_availqty_lo}"
        ),
        table_name="partsupp",
        param_attrs=["ps_supplycost", "ps_availqty"],
        query_type="aggregation",
    ),
]

OLAP_AGGREGATION_QUERIES = [
    QueryTemplate(
        name="lineitem_revenue_by_flag",
        sql_template=(
            "SELECT l_returnflag, l_linestatus, "
            "SUM(l_extendedprice * (1 - l_discount)) AS revenue, "
            "SUM(l_quantity) AS total_qty, COUNT(*) AS cnt "
            "FROM lineitem "
            "WHERE l_quantity > {l_quantity_lo} "
            "GROUP BY l_returnflag, l_linestatus "
            "ORDER BY l_returnflag, l_linestatus"
        ),
        table_name="lineitem",
        param_attrs=["l_quantity"],
        query_type="aggregation",
    ),
    QueryTemplate(
        name="lineitem_charge_by_status",
        sql_template=(
            "SELECT l_linestatus, "
            "SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS charge, "
            "AVG(l_quantity) AS avg_qty, COUNT(*) AS cnt "
            "FROM lineitem "
            "WHERE l_extendedprice < {l_extendedprice_hi} "
            "GROUP BY l_linestatus"
        ),
        table_name="lineitem",
        param_attrs=["l_extendedprice"],
        query_type="aggregation",
    ),
    QueryTemplate(
        name="lineitem_discount_by_shipmode",
        sql_template=(
            "SELECT l_shipmode, "
            "SUM(l_extendedprice * l_discount) AS discount_amt, "
            "AVG(l_discount) AS avg_discount, COUNT(*) AS cnt "
            "FROM lineitem "
            "WHERE l_discount > {l_discount_lo} "
            "GROUP BY l_shipmode "
            "ORDER BY discount_amt DESC"
        ),
        table_name="lineitem",
        param_attrs=["l_discount"],
        query_type="aggregation",
    ),
    QueryTemplate(
        name="orders_revenue_by_priority",
        sql_template=(
            "SELECT o_orderpriority, COUNT(*) AS order_cnt, "
            "SUM(o_totalprice) AS total_revenue, "
            "AVG(o_totalprice) AS avg_order_value "
            "FROM orders "
            "WHERE o_totalprice > {o_totalprice_lo} "
            "GROUP BY o_orderpriority "
            "ORDER BY total_revenue DESC"
        ),
        table_name="orders",
        param_attrs=["o_totalprice"],
        query_type="aggregation",
    ),
    QueryTemplate(
        name="orders_stats_by_status",
        sql_template=(
            "SELECT o_orderstatus, COUNT(*) AS cnt, "
            "SUM(o_totalprice) AS total, "
            "MIN(o_totalprice) AS min_price, MAX(o_totalprice) AS max_price "
            "FROM orders "
            "WHERE o_totalprice > {o_totalprice_lo} "
            "GROUP BY o_orderstatus"
        ),
        table_name="orders",
        param_attrs=["o_totalprice"],
        query_type="aggregation",
    ),
    QueryTemplate(
        name="customer_balance_by_segment",
        sql_template=(
            "SELECT c_mktsegment, COUNT(*) AS cnt, "
            "AVG(c_acctbal) AS avg_balance, SUM(c_acctbal) AS total_balance "
            "FROM customer "
            "WHERE c_acctbal > {c_acctbal_lo} "
            "GROUP BY c_mktsegment "
            "ORDER BY total_balance DESC"
        ),
        table_name="customer",
        param_attrs=["c_acctbal"],
        query_type="aggregation",
    ),
    QueryTemplate(
        name="part_price_by_mfgr",
        sql_template=(
            "SELECT p_mfgr, COUNT(*) AS cnt, "
            "AVG(p_retailprice) AS avg_price, SUM(p_retailprice) AS total_price "
            "FROM part "
            "WHERE p_retailprice < {p_retailprice_hi} "
            "GROUP BY p_mfgr "
            "ORDER BY avg_price DESC"
        ),
        table_name="part",
        param_attrs=["p_retailprice"],
        query_type="aggregation",
    ),
    QueryTemplate(
        name="partsupp_inventory_value",
        sql_template=(
            "SELECT SUM(ps_supplycost * ps_availqty) AS inventory_value, "
            "AVG(ps_supplycost) AS avg_cost, "
            "COUNT(*) AS cnt, MAX(ps_availqty) AS max_qty "
            "FROM partsupp "
            "WHERE ps_supplycost > {ps_supplycost_lo} "
        ),
        table_name="partsupp",
        param_attrs=["ps_supplycost"],
        query_type="aggregation",
    ),

    QueryTemplate(
        name="lineitem_count_by_status",
        sql_template=(
            "SELECT l_linestatus, COUNT(*) AS cnt, "
            "AVG(l_quantity) AS avg_qty "
            "FROM lineitem "
            "WHERE l_quantity > {l_quantity_lo} "
            "GROUP BY l_linestatus"
        ),
        table_name="lineitem",
        param_attrs=["l_quantity"],
        query_type="aggregation",
    ),
    QueryTemplate(
        name="lineitem_qty_stats",
        sql_template=(
            "SELECT MIN(l_quantity) AS min_q, MAX(l_quantity) AS max_q, "
            "SUM(l_quantity) AS sum_q, COUNT(*) AS cnt "
            "FROM lineitem "
            "WHERE l_quantity > {l_quantity_lo}"
        ),
        table_name="lineitem",
        param_attrs=["l_quantity"],
        query_type="aggregation",
    ),

    QueryTemplate(
        name="lineitem_price_by_flag",
        sql_template=(
            "SELECT l_returnflag, COUNT(*) AS cnt, "
            "SUM(l_extendedprice) AS total_price, "
            "AVG(l_extendedprice) AS avg_price "
            "FROM lineitem "
            "WHERE l_extendedprice < {l_extendedprice_hi} "
            "GROUP BY l_returnflag"
        ),
        table_name="lineitem",
        param_attrs=["l_extendedprice"],
        query_type="aggregation",
    ),

    QueryTemplate(
        name="lineitem_discount_summary",
        sql_template=(
            "SELECT MIN(l_discount) AS min_d, MAX(l_discount) AS max_d, "
            "AVG(l_discount) AS avg_d, COUNT(*) AS cnt "
            "FROM lineitem "
            "WHERE l_discount > {l_discount_lo}"
        ),
        table_name="lineitem",
        param_attrs=["l_discount"],
        query_type="aggregation",
    ),

    QueryTemplate(
        name="customer_balance_summary",
        sql_template=(
            "SELECT COUNT(*) AS cnt, MIN(c_acctbal) AS min_bal, "
            "MAX(c_acctbal) AS max_bal, AVG(c_acctbal) AS avg_bal "
            "FROM customer "
            "WHERE c_acctbal > {c_acctbal_lo}"
        ),
        table_name="customer",
        param_attrs=["c_acctbal"],
        query_type="aggregation",
    ),

    QueryTemplate(
        name="part_brand_price_summary",
        sql_template=(
            "SELECT p_brand, COUNT(*) AS cnt, "
            "AVG(p_retailprice) AS avg_price "
            "FROM part "
            "WHERE p_retailprice < {p_retailprice_hi} "
            "GROUP BY p_brand "
            "ORDER BY avg_price DESC"
        ),
        table_name="part",
        param_attrs=["p_retailprice"],
        query_type="aggregation",
    ),

    QueryTemplate(
        name="partsupp_cost_summary",
        sql_template=(
            "SELECT COUNT(*) AS cnt, "
            "AVG(ps_supplycost) AS avg_cost, "
            "AVG(ps_availqty) AS avg_qty "
            "FROM partsupp "
            "WHERE ps_supplycost > {ps_supplycost_lo}"
        ),
        table_name="partsupp",
        param_attrs=["ps_supplycost"],
        query_type="aggregation",
    ),

    QueryTemplate(
        name="lineitem_revenue_summary",
        sql_template=(
            "SELECT SUM(l_extendedprice) AS total_price, "
            "SUM(l_extendedprice * (1 - l_discount)) AS net_revenue, "
            "COUNT(*) AS cnt "
            "FROM lineitem "
            "WHERE l_quantity > {l_quantity_lo}"
        ),
        table_name="lineitem",
        param_attrs=["l_quantity"],
        query_type="aggregation",
    ),
    QueryTemplate(
        name="lineitem_shipmode_qty",
        sql_template=(
            "SELECT l_shipmode, SUM(l_quantity) AS total_qty, "
            "COUNT(*) AS cnt "
            "FROM lineitem "
            "WHERE l_quantity > {l_quantity_lo} "
            "GROUP BY l_shipmode "
            "ORDER BY total_qty DESC"
        ),
        table_name="lineitem",
        param_attrs=["l_quantity"],
        query_type="aggregation",
    ),

    QueryTemplate(
        name="lineitem_price_stats",
        sql_template=(
            "SELECT MIN(l_extendedprice) AS min_price, "
            "MAX(l_extendedprice) AS max_price, "
            "AVG(l_extendedprice) AS avg_price, COUNT(*) AS cnt "
            "FROM lineitem "
            "WHERE l_extendedprice < {l_extendedprice_hi}"
        ),
        table_name="lineitem",
        param_attrs=["l_extendedprice"],
        query_type="aggregation",
    ),

    QueryTemplate(
        name="lineitem_discount_by_flag",
        sql_template=(
            "SELECT l_returnflag, "
            "SUM(l_extendedprice * l_discount) AS discount_amt, "
            "COUNT(*) AS cnt "
            "FROM lineitem "
            "WHERE l_discount > {l_discount_lo} "
            "GROUP BY l_returnflag"
        ),
        table_name="lineitem",
        param_attrs=["l_discount"],
        query_type="aggregation",
    ),

    QueryTemplate(
        name="orders_price_histogram",
        sql_template=(
            "SELECT o_orderstatus, "
            "MIN(o_totalprice) AS min_val, "
            "MAX(o_totalprice) AS max_val, "
            "AVG(o_totalprice) AS avg_val, COUNT(*) AS cnt "
            "FROM orders "
            "WHERE o_totalprice > {o_totalprice_lo} "
            "GROUP BY o_orderstatus "
            "ORDER BY avg_val DESC"
        ),
        table_name="orders",
        param_attrs=["o_totalprice"],
        query_type="aggregation",
    ),

    QueryTemplate(
        name="customer_nation_balance",
        sql_template=(
            "SELECT c_nationkey, COUNT(*) AS cnt, "
            "SUM(c_acctbal) AS total_bal, AVG(c_acctbal) AS avg_bal "
            "FROM customer "
            "WHERE c_acctbal > {c_acctbal_lo} "
            "GROUP BY c_nationkey "
            "ORDER BY total_bal DESC"
        ),
        table_name="customer",
        param_attrs=["c_acctbal"],
        query_type="aggregation",
    ),
]

ALL_TEMPLATES = SINGLE_TABLE_SCANS + AGGREGATION_QUERIES

def _get_attr_range(
    tables: Dict[str, pa.Table], table_name: str, attr: str
) -> Tuple[float, float]:
    table = tables[table_name]
    col = table.column(attr)
    return float(pa.compute.min(col).as_py()), float(pa.compute.max(col).as_py())

def _zipfian_sample(n: int, alpha: float = 1.0, size: int = 1) -> np.ndarray:
    ranks = np.arange(1, n + 1)
    weights = 1.0 / np.power(ranks, alpha)
    weights /= weights.sum()
    indices = np.random.choice(n, size=size, p=weights)
    return indices / n

def generate_query_stream(
    tables: Dict[str, pa.Table],
    num_queries: int = 100,
    seed: int = 42,
    overlap_ratio: float = 0.4,
    zipf_alpha: float = 1.0,
    templates: Optional[List[QueryTemplate]] = None,
    cross_aggregate_ratio: float = 0.5,
) -> List[Dict]:
    if templates is None:
        templates = ALL_TEMPLATES

    rng = random.Random(seed)
    np.random.seed(seed)

    def _sibling_key(t: QueryTemplate):
        return (t.table_name, frozenset(t.param_attrs))

    sibling_index: Dict = defaultdict(list)
    for t in templates:
        sibling_index[_sibling_key(t)].append(t)

    sib_groups = list(sibling_index.values())
    sib_keys_ordered = list(sibling_index.keys())
    n_groups = len(sib_groups)
    group_ranks = np.arange(1, n_groups + 1, dtype=float)
    group_weights = 1.0 / np.power(group_ranks, zipf_alpha)
    group_weights /= group_weights.sum()
    group_indices = np.arange(n_groups)

    queries = []
    recent_params_history: Dict[Any, List[Dict]] = defaultdict(list)
    _MAX_HISTORY = 5

    for q_idx in range(num_queries):
        group_idx = int(np.random.choice(group_indices, p=group_weights))
        template = rng.choice(sib_groups[group_idx])
        sib_key = _sibling_key(template)

        history = recent_params_history[sib_key]

        use_overlap = rng.random() < overlap_ratio and len(history) > 0

        has_siblings = len(sibling_index[sib_key]) > 1
        if use_overlap and has_siblings:
            roll = rng.random()
            if roll < cross_aggregate_ratio * 0.6:
                overlap_mode = "cross_aggregate"
            elif roll < cross_aggregate_ratio:
                overlap_mode = "cross_drill"
            else:
                overlap_mode = "drill_down"
        elif use_overlap:
            overlap_mode = "drill_down"
        else:
            overlap_mode = "fresh"

        if overlap_mode in ("cross_aggregate", "cross_drill"):
            siblings = [t for t in sibling_index[sib_key] if t.name != template.name]
            template = rng.choice(siblings)

        if overlap_mode != "fresh" and history:
            hist_idx = min(
                int(_zipfian_sample(len(history), 1.5, 1)[0] * len(history)),
                len(history) - 1,
            )
            tpl_recent = history[-(hist_idx + 1)]
        else:
            tpl_recent = {}

        params = {}

        for attr in template.param_attrs:
            attr_min, attr_max = _get_attr_range(tables, template.table_name, attr)
            attr_range = attr_max - attr_min

            param_key_lo = f"{attr}_lo"
            param_key_hi = f"{attr}_hi"
            recent_key_lo = attr
            recent_key_hi = f"{attr}__hi"

            if param_key_lo in template.sql_template:
                if overlap_mode == "cross_aggregate" and recent_key_lo in tpl_recent:
                    val = tpl_recent[recent_key_lo]
                elif overlap_mode in ("drill_down", "cross_drill") and recent_key_lo in tpl_recent:
                    prev_lo = tpl_recent[recent_key_lo]
                    shift = rng.uniform(0.0, 0.05) * attr_range
                    val = max(attr_min, min(attr_max, prev_lo + shift))
                else:
                    zipf_pos = _zipfian_sample(100, zipf_alpha, 1)[0]
                    val = attr_min + zipf_pos * attr_range
                params[param_key_lo] = round(val, 2)

            if param_key_hi in template.sql_template:
                lo_val = params.get(param_key_lo, attr_min)
                if overlap_mode == "cross_aggregate" and recent_key_hi in tpl_recent:
                    hi_val = tpl_recent[recent_key_hi]
                elif overlap_mode in ("drill_down", "cross_drill") and recent_key_hi in tpl_recent:
                    prev_hi = tpl_recent[recent_key_hi]
                    shift = rng.uniform(-0.05, 0.0) * attr_range
                    hi_val = max(attr_min, min(attr_max, prev_hi + shift))
                    hi_val = max(lo_val + 0.01 * attr_range, hi_val)
                else:
                    hi_val = attr_min + rng.uniform(0.5, 1.0) * attr_range
                    hi_val = max(lo_val + 0.01 * attr_range, hi_val)
                params[param_key_hi] = round(hi_val, 2)

        param_record = {}
        for attr in template.param_attrs:
            if f"{attr}_lo" in params:
                param_record[attr] = params[f"{attr}_lo"]
            if f"{attr}_hi" in params:
                param_record[f"{attr}__hi"] = params[f"{attr}_hi"]
        history.append(param_record)
        if len(history) > _MAX_HISTORY:
            history.pop(0)

        sql = template.sql_template.format(**params)

        queries.append({
            "query_id": q_idx,
            "sql": sql,
            "table_name": template.table_name,
            "template_name": template.name,
            "query_type": template.query_type,
            "params": params,
        })

    return queries

def generate_selectivity_queries(
    tables: Dict[str, pa.Table],
    table_name: str = "lineitem",
    attr: str = "l_quantity",
    selectivities: List[float] = None,
    seed: int = 42,
    partition_attrs: List[str] = None,
) -> List[Dict]:
    if selectivities is None:
        selectivities = [0.01, 0.05, 0.10, 0.25, 0.50, 1.0]

    if partition_attrs and len(partition_attrs) > 1:
        attrs = partition_attrs
    else:
        attrs = [attr]

    table = tables[table_name]

    sorted_cols = {}
    for a in attrs:
        try:
            sorted_cols[a] = np.sort(table.column(a).to_numpy())
        except KeyError:
            logger.warning(f"Attr '{a}' not in table '{table_name}'; skipping.")
    attrs = [a for a in attrs if a in sorted_cols]
    if not attrs:
        attrs = [attr]
        col_np = table.column(attr).to_numpy()
        sorted_cols[attr] = np.sort(col_np)

    k = len(attrs)

    queries = []
    for sel in selectivities:
        s_per_dim = sel ** (1.0 / k) if sel < 1.0 else 1.0

        conditions = []
        params = {}
        for a in attrs:
            sv = sorted_cols[a]
            n = len(sv)
            if s_per_dim >= 1.0:
                threshold = float(sv[0]) - 1.0
            else:
                idx = max(0, int((1.0 - s_per_dim) * n) - 1)
                threshold = float(sv[idx])
            conditions.append(f"{a} > {threshold:.4f}")
            params[f"{a}_lo"] = threshold

        where = " AND ".join(conditions)
        sql = f"SELECT * FROM {table_name} WHERE {where}"
        queries.append({
            "query_id": len(queries),
            "sql": sql,
            "table_name": table_name,
            "template_name": f"selectivity_{sel}",
            "query_type": "scan",
            "selectivity": sel,
            "params": params,
        })

    return queries

def _threshold_for_selectivity(values: np.ndarray, s: float) -> float:
    n = len(values)
    if s >= 1.0:
        return float(values[0]) - 1.0
    idx = max(0, min(n - 1, int((1.0 - s) * n) - 1))
    return float(values[idx])

def generate_multitable_join_queries(
    tables: Dict[str, pa.Table],
    pair_specs: List[Dict],
    selectivities: List[float] = None,
    n_per_bucket: int = 5,
    seed: int = 42,
) -> List[Dict]:
    if selectivities is None:
        selectivities = [0.01, 0.05, 0.10, 0.25, 0.50, 1.0]

    rng = random.Random(seed)
    queries: List[Dict] = []
    qid = 0

    sorted_cache: Dict = {}

    def _get_sorted(table_name: str, attr: str) -> np.ndarray:
        key = (table_name, attr)
        cached = sorted_cache.get(key)
        if cached is None:
            cached = np.sort(tables[table_name].column(attr).to_numpy())
            sorted_cache[key] = cached
        return cached

    for spec in pair_specs:
        l_table = spec["left"]["table"]
        r_table = spec["right"]["table"]
        l_attrs = spec["left"]["attrs"]
        r_attrs = spec["right"]["attrs"]
        join_on = spec["join_on"]
        select = spec["select"]
        group_by = spec.get("group_by")

        if l_table not in tables or r_table not in tables:
            logger.warning(
                f"Skipping pair {spec.get('name')}: missing table(s) "
                f"{l_table} or {r_table}"
            )
            continue

        for sel in selectivities:
            for k in range(n_per_bucket):
                l_attr = l_attrs[k % len(l_attrs)]
                r_attr = r_attrs[k % len(r_attrs)]
                l_col_sorted = _get_sorted(l_table, l_attr)
                r_col_sorted = _get_sorted(r_table, r_attr)

                if sel >= 1.0:
                    s_l = s_r = 1.0
                else:
                    s_l = max(1e-4, min(1.0, sel * (1.0 + rng.uniform(-0.05, 0.05))))
                    s_r = max(1e-4, min(1.0, sel * (1.0 + rng.uniform(-0.05, 0.05))))

                t_l = _threshold_for_selectivity(l_col_sorted, s_l)
                t_r = _threshold_for_selectivity(r_col_sorted, s_r)

                where = f"{l_attr} > {t_l:.4f} AND {r_attr} > {t_r:.4f}"
                sql = (
                    f"SELECT {select} FROM {l_table} JOIN {r_table} "
                    f"ON {join_on} WHERE {where}"
                )
                if group_by:
                    sql += f" GROUP BY {group_by}"

                queries.append({
                    "query_id": qid,
                    "sql": sql,
                    "table_name": l_table,
                    "left_table": l_table,
                    "right_table": r_table,
                    "left_attr": l_attr,
                    "right_attr": r_attr,
                    "left_threshold": t_l,
                    "right_threshold": t_r,
                    "join_on": join_on,
                    "select": select,
                    "group_by": group_by,
                    "left_pred_sql": f"SELECT * FROM {l_table} WHERE {l_attr} > {t_l:.4f}",
                    "right_pred_sql": f"SELECT * FROM {r_table} WHERE {r_attr} > {t_r:.4f}",
                    "pair_name": spec["name"],
                    "template_name": f"join_{spec['name']}_sel{sel}",
                    "query_type": "join_agg",
                    "selectivity": sel,
                    "n_tables": 2,
                })
                qid += 1

    return queries
