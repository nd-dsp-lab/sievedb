import logging
from typing import Dict

import duckdb
import pyarrow as pa

from benchmark.datasets.base import DatasetProvider, TableMetadata

logger = logging.getLogger(__name__)

TPCH_TABLES: Dict[str, TableMetadata] = {
    "lineitem": TableMetadata(
        partition_attrs=["l_quantity", "l_extendedprice", "l_discount", "l_tax"],
        schema=(
            "CREATE TABLE lineitem ("
            "l_orderkey BIGINT, l_partkey BIGINT, l_suppkey BIGINT, "
            "l_linenumber INT, l_quantity DECIMAL(15,2), "
            "l_extendedprice DECIMAL(15,2), l_discount DECIMAL(15,2), "
            "l_tax DECIMAL(15,2), l_returnflag VARCHAR, l_linestatus VARCHAR, "
            "l_shipdate DATE, l_commitdate DATE, l_receiptdate DATE, "
            "l_shipinstruct VARCHAR, l_shipmode VARCHAR, l_comment VARCHAR)"
        ),
    ),
    "orders": TableMetadata(
        partition_attrs=["o_totalprice", "o_orderkey"],
        schema=(
            "CREATE TABLE orders ("
            "o_orderkey BIGINT, o_custkey BIGINT, o_orderstatus VARCHAR, "
            "o_totalprice DECIMAL(15,2), o_orderdate DATE, "
            "o_orderpriority VARCHAR, o_clerk VARCHAR, "
            "o_shippriority INT, o_comment VARCHAR)"
        ),
    ),
    "customer": TableMetadata(
        partition_attrs=["c_acctbal", "c_custkey"],
        schema=(
            "CREATE TABLE customer ("
            "c_custkey BIGINT, c_name VARCHAR, c_address VARCHAR, "
            "c_nationkey INT, c_phone VARCHAR, c_acctbal DECIMAL(15,2), "
            "c_mktsegment VARCHAR, c_comment VARCHAR)"
        ),
    ),
    "part": TableMetadata(
        partition_attrs=["p_retailprice", "p_size"],
        schema=(
            "CREATE TABLE part ("
            "p_partkey BIGINT, p_name VARCHAR, p_mfgr VARCHAR, "
            "p_brand VARCHAR, p_type VARCHAR, p_size INT, "
            "p_container VARCHAR, p_retailprice DECIMAL(15,2), p_comment VARCHAR)"
        ),
    ),
    "partsupp": TableMetadata(
        partition_attrs=["ps_supplycost", "ps_availqty"],
        schema=(
            "CREATE TABLE partsupp ("
            "ps_partkey BIGINT, ps_suppkey BIGINT, ps_availqty INT, "
            "ps_supplycost DECIMAL(15,2), ps_comment VARCHAR)"
        ),
    ),
    "supplier": TableMetadata(
        partition_attrs=["s_acctbal"],
        schema=(
            "CREATE TABLE supplier ("
            "s_suppkey BIGINT, s_name VARCHAR, s_address VARCHAR, "
            "s_nationkey INT, s_phone VARCHAR, s_acctbal DECIMAL(15,2), "
            "s_comment VARCHAR)"
        ),
    ),
}

TPCH_TABLES_1D: Dict[str, TableMetadata] = {
    "lineitem": TableMetadata(
        partition_attrs=["l_quantity"],
        schema=TPCH_TABLES["lineitem"].schema,
    ),
    "orders": TableMetadata(
        partition_attrs=["o_totalprice"],
        schema=TPCH_TABLES["orders"].schema,
    ),
    "customer": TableMetadata(
        partition_attrs=["c_acctbal"],
        schema=TPCH_TABLES["customer"].schema,
    ),
    "part": TableMetadata(
        partition_attrs=["p_retailprice"],
        schema=TPCH_TABLES["part"].schema,
    ),
    "partsupp": TableMetadata(
        partition_attrs=["ps_supplycost"],
        schema=TPCH_TABLES["partsupp"].schema,
    ),
    "supplier": TableMetadata(
        partition_attrs=["s_acctbal"],
        schema=TPCH_TABLES["supplier"].schema,
    ),
}

class TPCHDataset(DatasetProvider):

    def generate(
        self,
        scale_factor: int = 1,
        only_tables: list = None,
    ) -> Dict[str, pa.Table]:
        logger.info(f"Generating TPC-H data at SF={scale_factor}")
        conn = duckdb.connect()
        conn.execute("INSTALL tpch; LOAD tpch;")
        conn.execute(f"CALL dbgen(sf={scale_factor})")

        wanted = set(only_tables) if only_tables else set(TPCH_TABLES)
        tables = {}
        for table_name in TPCH_TABLES:
            if table_name not in wanted:
                logger.info(f"  {table_name}: skipped (not in only_tables)")
                continue
            arrow_table = conn.execute(
                f"SELECT * FROM {table_name}"
            ).fetch_arrow_table()
            tables[table_name] = arrow_table
            logger.info(f"  {table_name}: {arrow_table.num_rows} rows")

        conn.close()
        return tables

    def get_table_metadata(self) -> Dict[str, TableMetadata]:
        return TPCH_TABLES
