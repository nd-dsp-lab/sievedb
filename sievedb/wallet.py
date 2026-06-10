from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Optional

from eth_account import Account
from eth_account.messages import encode_defunct

def canonical_query_message(
    *,
    table_name: str,
    sql: str,
    nonce: int,
    timestamp: int,
    chain_id: int,
) -> str:
    return (
        "SieveDB query authentication\n"
        f"chain_id: {chain_id}\n"
        f"table: {table_name}\n"
        f"nonce: {nonce}\n"
        f"timestamp: {timestamp}\n"
        f"sql_sha256: {hashlib.sha256(sql.encode()).hexdigest()}\n"
    )

@dataclass(frozen=True)
class SignedQueryRequest:

    table_name: str
    sql: str
    nonce: int
    timestamp: int
    chain_id: int
    signer_address: str
    signature: str

class Wallet:

    def __init__(self, private_key: str, chain_id: int):
        self._account = Account.from_key(private_key)
        self.chain_id = chain_id

    @property
    def address(self) -> str:
        return self._account.address

    def sign_query(
        self,
        *,
        table_name: str,
        sql: str,
        nonce: Optional[int] = None,
        timestamp: Optional[int] = None,
    ) -> SignedQueryRequest:
        nonce = nonce if nonce is not None else int.from_bytes(hashlib.sha256(
            f"{self.address}-{time.time_ns()}".encode()
        ).digest()[:8], "big")
        timestamp = timestamp if timestamp is not None else int(time.time())
        message = canonical_query_message(
            table_name=table_name,
            sql=sql,
            nonce=nonce,
            timestamp=timestamp,
            chain_id=self.chain_id,
        )
        signed = self._account.sign_message(encode_defunct(text=message))
        return SignedQueryRequest(
            table_name=table_name,
            sql=sql,
            nonce=nonce,
            timestamp=timestamp,
            chain_id=self.chain_id,
            signer_address=self.address,
            signature=signed.signature.hex(),
        )

def recover_signer(request: SignedQueryRequest) -> str:
    message = canonical_query_message(
        table_name=request.table_name,
        sql=request.sql,
        nonce=request.nonce,
        timestamp=request.timestamp,
        chain_id=request.chain_id,
    )
    sig = request.signature
    if not sig.startswith("0x"):
        sig = "0x" + sig
    return Account.recover_message(encode_defunct(text=message), signature=sig)

def verify_signed_query(
    request: SignedQueryRequest,
    *,
    max_age_seconds: int = 300,
) -> str:
    recovered = recover_signer(request)
    if recovered.lower() != request.signer_address.lower():
        raise PermissionError(
            f"Signature signer {recovered} does not match claimed "
            f"address {request.signer_address}"
        )
    age = int(time.time()) - request.timestamp
    if age > max_age_seconds:
        raise PermissionError(
            f"Signed query is stale ({age}s old > {max_age_seconds}s)"
        )
    return recovered
