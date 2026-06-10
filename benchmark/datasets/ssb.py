import logging
from typing import Dict

import duckdb
import pyarrow as pa

from benchmark.datasets.base import DatasetProvider, TableMetadata

logger = logging.getLogger(__name__)

SSB_TABLES: Dict[str, TableMetadata] = {
    "lineorder": TableMetadata(
        partition_attrs=["lo_quantity", "lo_revenue", "lo_discount"],
        schema=(
            "CREATE TABLE lineorder ("
            "lo_orderkey BIGINT, lo_linenumber INT, lo_custkey BIGINT, "
            "lo_partkey BIGINT, lo_suppkey BIGINT, lo_orderdate DATE, "
            "lo_orderpriority VARCHAR, lo_shippriority INT, "
            "lo_quantity DECIMAL(15,2), lo_extendedprice DECIMAL(15,2), "
            "lo_ordertotalprice DECIMAL(15,2), lo_discount DECIMAL(15,2), "
            "lo_revenue DECIMAL(15,2), lo_supplycost DECIMAL(15,2), "
            "lo_tax DECIMAL(15,2), lo_commitdate DATE, lo_shipmode VARCHAR)"
        ),
    ),
    "customer": TableMetadata(
        partition_attrs=["c_acctbal"],
        schema=(
            "CREATE TABLE customer ("
            "c_custkey BIGINT, c_name VARCHAR, c_address VARCHAR, "
            "c_city VARCHAR, c_nation VARCHAR, c_region VARCHAR, "
            "c_phone VARCHAR, c_acctbal DECIMAL(15,2))"
        ),
    ),
    "part": TableMetadata(
        partition_attrs=["p_retailprice", "p_size"],
        schema=(
            "CREATE TABLE part ("
            "p_partkey BIGINT, p_name VARCHAR, p_mfgr VARCHAR, "
            "p_category VARCHAR, p_brand VARCHAR, p_color VARCHAR, "
            "p_type VARCHAR, p_size INT, p_container VARCHAR, "
            "p_retailprice DECIMAL(15,2))"
        ),
    ),
    "supplier": TableMetadata(
        partition_attrs=["s_acctbal"],
        schema=(
            "CREATE TABLE supplier ("
            "s_suppkey BIGINT, s_name VARCHAR, s_address VARCHAR, "
            "s_city VARCHAR, s_nation VARCHAR, s_region VARCHAR, "
            "s_phone VARCHAR, s_acctbal DECIMAL(15,2))"
        ),
    ),
}

_BUILD_SQL = {
    "lineorder": """
        SELECT
            l.l_orderkey        AS lo_orderkey,
            l.l_linenumber      AS lo_linenumber,
            o.o_custkey         AS lo_custkey,
            l.l_partkey         AS lo_partkey,
            l.l_suppkey         AS lo_suppkey,
            o.o_orderdate       AS lo_orderdate,
            o.o_orderpriority   AS lo_orderpriority,
            o.o_shippriority    AS lo_shippriority,
            l.l_quantity        AS lo_quantity,
            l.l_extendedprice   AS lo_extendedprice,
            o.o_totalprice      AS lo_ordertotalprice,
            l.l_discount        AS lo_discount,
            l.l_extendedprice * (1.0 - l.l_discount)  AS lo_revenue,
            l.l_extendedprice * l.l_discount           AS lo_supplycost,
            l.l_tax             AS lo_tax,
            l.l_commitdate      AS lo_commitdate,
            l.l_shipmode        AS lo_shipmode
        FROM lineitem l
        JOIN orders o ON l.l_orderkey = o.o_orderkey
    """,
    "customer": """
        SELECT
            c_custkey,
            c_name,
            c_address,
            -- SSB adds city/nation/region; approximate from TPC-H phone prefix
            SUBSTRING(c_phone, 1, 2)  AS c_city,
            c_mktsegment              AS c_nation,
            c_mktsegment              AS c_region,
            c_phone,
            c_acctbal
        FROM customer
    """,
    "part": """
        SELECT
            p_partkey,
            p_name,
            p_mfgr,
            p_brand                   AS p_category,
            p_brand,
            p_type                    AS p_color,
            p_type,
            p_size,
            p_container,
            p_retailprice
        FROM part
    """,
    "supplier": """
        SELECT
            s_suppkey,
            s_name,
            s_address,
            s_phone                   AS s_city,
            s_name                    AS s_nation,
            s_name                    AS s_region,
            s_phone,
            s_acctbal
        FROM supplier
    """,
}

class SSBDataset(DatasetProvider):

    def generate(self, scale_factor: int = 1) -> Dict[str, pa.Table]:
        logger.info(f"Generating SSB data at SF={scale_factor} (derived from TPC-H)")
        conn = duckdb.connect()
        conn.execute("INSTALL tpch; LOAD tpch;")
        conn.execute(f"CALL dbgen(sf={scale_factor})")

        tables: Dict[str, pa.Table] = {}
        for table_name, sql in _BUILD_SQL.items():
            arrow_table = conn.execute(sql).fetch_arrow_table()
            tables[table_name] = arrow_table
            logger.info(f"  {table_name}: {arrow_table.num_rows} rows")

        conn.close()
        return tables

    def get_table_metadata(self) -> Dict[str, TableMetadata]:
        return SSB_TABLES
