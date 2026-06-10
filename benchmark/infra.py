import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from sievedb.blockchain import BlockchainClient
from sievedb.config import SieveDBConfig
from sievedb.ipfs_client import IPFSCluster

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONTRACTS_DIR = _REPO_ROOT / "contracts"
_DEPLOY_INFO = _CONTRACTS_DIR / "deploy-info.sepolia.json"

load_dotenv(_CONTRACTS_DIR / ".env")

def _resolve_rpc_url() -> str:
    if os.environ.get("SEPOLIA_RPC_URL"):
        return os.environ["SEPOLIA_RPC_URL"]
    if os.environ.get("INFURA_API_KEY"):
        return f"https://sepolia.infura.io/v3/{os.environ['INFURA_API_KEY']}"
    if os.environ.get("ALCHEMY_API_KEY"):
        return f"https://eth-sepolia.g.alchemy.com/v2/{os.environ['ALCHEMY_API_KEY']}"
    return ""

def setup_infrastructure(config: SieveDBConfig):
    logger.info("Setting up infrastructure...")

    cluster = IPFSCluster(config.ipfs_api_urls)
    cluster.wait_for_ready()
    cluster.connect_peers()

    rpc_url = config.blockchain_rpc_url or _resolve_rpc_url()
    private_key = config.deployer_private_key or os.environ.get("PRIVATE_KEY", "")

    if not rpc_url:
        raise RuntimeError(
            "No Sepolia RPC URL configured. Set SEPOLIA_RPC_URL or "
            "INFURA_API_KEY / ALCHEMY_API_KEY in contracts/.env."
        )
    if not private_key:
        raise RuntimeError(
            "No deployer private key configured. Set PRIVATE_KEY in contracts/.env."
        )

    blockchain = BlockchainClient(
        rpc_url=rpc_url,
        contract_address=config.contract_address,
        private_key=private_key,
    )

    return cluster, blockchain

def load_contract_address() -> str:
    if _DEPLOY_INFO.exists():
        with open(_DEPLOY_INFO) as f:
            addr = json.load(f).get("address", "")
            if addr:
                logger.info(f"Loaded contract address from {_DEPLOY_INFO}: {addr}")
                return addr
    return ""
