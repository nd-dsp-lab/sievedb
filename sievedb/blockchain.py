import json
import logging
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from web3 import Web3
from web3.exceptions import ContractLogicError
from web3.middleware import ExtraDataToPOAMiddleware

logger = logging.getLogger(__name__)

def _retry_read(fn: Callable, *, attempts: int = 5, delay: float = 1.0):
    last_err = None
    for i in range(attempts):
        try:
            return fn()
        except ContractLogicError as e:
            last_err = e
            time.sleep(delay * (i + 1))
    raise last_err  # type: ignore[misc]

TABLE_REGISTRY_ABI = [
    {
        "inputs": [
            {"internalType": "string", "name": "tableName", "type": "string"},
            {"internalType": "string", "name": "rootCID", "type": "string"},
            {"internalType": "string", "name": "schema", "type": "string"},
            {"internalType": "string[]", "name": "partitionAttrs", "type": "string[]"},
        ],
        "name": "registerTable",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function",
    },
    {
        "inputs": [
            {"internalType": "string", "name": "tableName", "type": "string"},
            {"internalType": "string", "name": "attrKey", "type": "string"},
            {"internalType": "string", "name": "newCID", "type": "string"},
        ],
        "name": "updateRootCID",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function",
    },
    {
        "inputs": [
            {"internalType": "string", "name": "tableName", "type": "string"},
            {"internalType": "string[]", "name": "attrKeys", "type": "string[]"},
            {"internalType": "string[]", "name": "newCIDs", "type": "string[]"},
        ],
        "name": "batchUpdateRootCIDs",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function",
    },
    {
        "inputs": [
            {"internalType": "string", "name": "tableName", "type": "string"},
            {"internalType": "address", "name": "wallet", "type": "address"},
            {"internalType": "string", "name": "predicateSQL", "type": "string"},
        ],
        "name": "grantAccess",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function",
    },
    {
        "inputs": [
            {"internalType": "string", "name": "tableName", "type": "string"},
            {"internalType": "address", "name": "wallet", "type": "address"},
        ],
        "name": "revokeAccess",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function",
    },
    {
        "inputs": [
            {"internalType": "string", "name": "tableName", "type": "string"},
        ],
        "name": "getTableMeta",
        "outputs": [
            {"internalType": "string", "name": "rootCID", "type": "string"},
            {"internalType": "string", "name": "schema", "type": "string"},
            {"internalType": "string[]", "name": "partitionAttrs", "type": "string[]"},
            {"internalType": "address", "name": "owner", "type": "address"},
        ],
        "stateMutability": "view",
        "type": "function",
    },
    {
        "inputs": [
            {"internalType": "string", "name": "tableName", "type": "string"},
            {"internalType": "string", "name": "attrKey", "type": "string"},
        ],
        "name": "getAttrRootCID",
        "outputs": [{"internalType": "string", "name": "", "type": "string"}],
        "stateMutability": "view",
        "type": "function",
    },
    {
        "inputs": [
            {"internalType": "string", "name": "tableName", "type": "string"},
            {"internalType": "address", "name": "wallet", "type": "address"},
        ],
        "name": "getAccessPolicies",
        "outputs": [
            {"internalType": "string[]", "name": "predicates", "type": "string[]"}
        ],
        "stateMutability": "view",
        "type": "function",
    },
    {
        "inputs": [
            {"internalType": "string", "name": "tableName", "type": "string"},
            {"internalType": "address", "name": "wallet", "type": "address"},
        ],
        "name": "hasAccess",
        "outputs": [{"internalType": "bool", "name": "", "type": "bool"}],
        "stateMutability": "view",
        "type": "function",
    },
    {
        "inputs": [],
        "name": "getAllTables",
        "outputs": [{"internalType": "string[]", "name": "", "type": "string[]"}],
        "stateMutability": "view",
        "type": "function",
    },
]

class BlockchainClient:

    def __init__(self, rpc_url: str, contract_address: str, private_key: str):
        self.w3 = Web3(Web3.HTTPProvider(rpc_url))
        self.w3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
        self.account = self.w3.eth.account.from_key(private_key)
        self.contract = self.w3.eth.contract(
            address=Web3.to_checksum_address(contract_address),
            abi=TABLE_REGISTRY_ABI,
        )

    def _send_tx(self, fn, *, gas_multiplier: float = 1.5, timeout: int = 300):
        gas_price = int(self.w3.eth.gas_price * gas_multiplier)
        tx = fn.build_transaction({
            "from": self.account.address,
            "nonce": self.w3.eth.get_transaction_count(
                self.account.address, "pending"
            ),
            "gas": 3_000_000,
            "gasPrice": gas_price,
        })
        signed = self.w3.eth.account.sign_transaction(tx, self.account.key)
        tx_hash = self.w3.eth.send_raw_transaction(signed.raw_transaction)
        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash, timeout=timeout)
        target_block = receipt.blockNumber + 1
        for _ in range(30):
            if self.w3.eth.block_number >= target_block:
                break
            time.sleep(1.0)
        return receipt

    def register_table(
        self,
        table_name: str,
        root_cid: str,
        schema: str,
        partition_attrs: List[str],
    ) -> Dict:
        fn = self.contract.functions.registerTable(
            table_name, root_cid, schema, partition_attrs
        )
        receipt = self._send_tx(fn)
        logger.info(
            f"Registered table '{table_name}' (tx: {receipt.transactionHash.hex()})"
        )
        return receipt

    def update_root_cid(self, table_name: str, attr_key: str, new_cid: str) -> Dict:
        fn = self.contract.functions.updateRootCID(table_name, attr_key, new_cid)
        return self._send_tx(fn)

    def batch_update_root_cids(
        self, table_name: str, attr_keys: List[str], new_cids: List[str]
    ) -> Dict:
        fn = self.contract.functions.batchUpdateRootCIDs(
            table_name, attr_keys, new_cids
        )
        return self._send_tx(fn)

    def grant_access(
        self, table_name: str, wallet: str, predicate_sql: str
    ) -> Dict:
        fn = self.contract.functions.grantAccess(
            table_name, Web3.to_checksum_address(wallet), predicate_sql
        )
        return self._send_tx(fn)

    def revoke_access(self, table_name: str, wallet: str) -> Dict:
        fn = self.contract.functions.revokeAccess(
            table_name, Web3.to_checksum_address(wallet)
        )
        return self._send_tx(fn)

    def get_table_meta(
        self, table_name: str
    ) -> Tuple[str, str, List[str], str]:
        return _retry_read(
            lambda: self.contract.functions.getTableMeta(table_name).call()
        )

    def get_attr_root_cid(self, table_name: str, attr_key: str) -> str:
        return _retry_read(
            lambda: self.contract.functions.getAttrRootCID(table_name, attr_key).call()
        )

    def get_access_policies(self, table_name: str, wallet: str) -> List[str]:
        return _retry_read(
            lambda: self.contract.functions.getAccessPolicies(
                table_name, Web3.to_checksum_address(wallet)
            ).call()
        )

    def has_access(self, table_name: str, wallet: str) -> bool:
        return _retry_read(
            lambda: self.contract.functions.hasAccess(
                table_name, Web3.to_checksum_address(wallet)
            ).call()
        )

    def get_all_tables(self) -> List[str]:
        return _retry_read(
            lambda: self.contract.functions.getAllTables().call()
        )

    def table_exists(self, table_name: str) -> bool:
        return table_name in self.get_all_tables()
