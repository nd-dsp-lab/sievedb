#!/usr/bin/env bash

set -euo pipefail

NO_START=false
for arg in "$@"; do
  [[ "$arg" == "--no-start" ]] && NO_START=true
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "========================================"
echo "  SieveDB Reset"
echo "========================================"

echo ""
echo "[1/2] Stopping containers and removing Docker volumes..."
docker compose down --volumes --remove-orphans
echo "      Done."

if [[ "$NO_START" == true ]]; then
  echo ""
  echo "========================================"
  echo "  Wipe complete (--no-start). Infra not restarted."
  echo "========================================"
  exit 0
fi

echo ""
echo "[2/2] Starting fresh IPFS cluster..."
docker compose up -d

echo ""
echo "      Waiting for IPFS nodes to be ready..."
IPFS_PORTS=$(python3 -c "
import yaml, sys
with open('docker-compose.yml') as f:
    cfg = yaml.safe_load(f)
ports = []
for svc_name, svc in cfg.get('services', {}).items():
    if svc_name.startswith('ipfs-node-'):
        for p in svc.get('ports', []):
            host_port = str(p).split(':')[0]
            if host_port.startswith('5'):
                ports.append(host_port)
print(' '.join(sorted(ports)))
")
for port in $IPFS_PORTS; do
  for i in $(seq 1 30); do
    if curl -sf -X POST "http://localhost:${port}/api/v0/id" &>/dev/null; then
      echo "      IPFS :${port} ready."
      break
    fi
    [[ $i -eq 30 ]] && { echo "ERROR: IPFS node on port ${port} did not start in time."; exit 1; }
    sleep 2
  done
done

echo ""
echo "========================================"
echo "  Reset complete. Ready to run benchmarks."
if [[ -f contracts/deploy-info.sepolia.json ]]; then
  echo "  Sepolia contract: $(python3 -c "import json; print(json.load(open('contracts/deploy-info.sepolia.json'))['address'])")"
else
  echo "  WARNING: no Sepolia contract found. Run: cd contracts && npm run deploy:sepolia"
fi
echo "========================================"
