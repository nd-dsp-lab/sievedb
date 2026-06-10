import logging
import re
from typing import List, Optional

from sievedb.blockchain import BlockchainClient

logger = logging.getLogger(__name__)

def rewrite_query_with_access_control(
    sql: str,
    table_name: str,
    policies: List[str],
) -> str:
    if not policies:
        raise PermissionError(
            f"No access policies found for table '{table_name}'"
        )

    if len(policies) == 1:
        ac_clause = policies[0]
    else:
        ac_clause = " OR ".join(f"({p})" for p in policies)
        ac_clause = f"({ac_clause})"

    where_pattern = re.compile(r'\bWHERE\b', re.IGNORECASE)
    match = where_pattern.search(sql)

    if match:
        insert_pos = match.end()
        rewritten = (
            sql[:insert_pos] + f" {ac_clause} AND" + sql[insert_pos:]
        )
    else:
        insert_pattern = re.compile(
            r'(\bGROUP\b|\bORDER\b|\bLIMIT\b|\bHAVING\b|$)',
            re.IGNORECASE,
        )
        insert_match = insert_pattern.search(sql)
        insert_pos = insert_match.start()
        rewritten = (
            sql[:insert_pos].rstrip()
            + f" WHERE {ac_clause} "
            + sql[insert_pos:]
        )

    logger.debug(f"Access-control rewrite: {rewritten}")
    return rewritten

def get_policies_for_query(
    blockchain: BlockchainClient,
    table_name: str,
    wallet_address: str,
) -> List[str]:
    policies = blockchain.get_access_policies(table_name, wallet_address)
    if not policies:
        raise PermissionError(
            f"Wallet {wallet_address} has no access to table '{table_name}'"
        )
    return policies
