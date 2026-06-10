# SieveDB

## Requirements

- Linux x86_64 (SGX2 CPU required only for enclave build)
- Docker + Docker Compose
- Python 3.10+
- Node.js 18+
- Gramine 1.9 (SGX builds only)

## Setup

```
git clone https://github.com/nd-dsp-lab/sievedb
cd sievedb
python3 -m pip install -r requirements.txt
(cd contracts && npm install)
```

## Sepolia contract

```
cp contracts/.env.example contracts/.env
$EDITOR contracts/.env
cd contracts
npm run deploy:sepolia
```

Required env vars: `INFURA_API_KEY` (or `SEPOLIA_RPC_URL`), `PRIVATE_KEY`, `ETHERSCAN_API_KEY` (optional).

## Infrastructure

```
docker compose up -d
./reset.sh
```

## Benchmarks

```
python3 -m benchmark.run_benchmark --sf 10 --dataset tpch
```

Flags:

```
--sf {1,10,100}
--dataset {tpch,ssb,all}
--experiments hybrid,cache
--shard-size-kb 16384
--contract-address 0x...
```

Configure experiments in `benchmark/benchmark_config.yaml`. Results land in `benchmark/results/`.

## SGX (Gramine)

```
cd gramine
make
gramine-sgx sievedb
```

Non-SGX:

```
make SGX=0
gramine-direct sievedb
```

See `gramine/README.md`.

## Layout

```
sievedb/        Core library
contracts/      Solidity TableRegistry + Hardhat
benchmark/      Experiments, datasets, plots
gramine/        SGX manifest + Makefile
ipfs/           Private swarm key + init
docker-compose.yml
```
