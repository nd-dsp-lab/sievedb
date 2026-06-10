# SieveDB on Gramine

Runs the SieveDB compute node inside an Intel SGX2 enclave via Gramine.

## Requirements

- SGX2 CPU with `/dev/sgx_enclave`
- `aesm` service running
- User in the `sgx` group
- Gramine 1.9 (`apt install gramine`)

## Build

```
make                     # render manifest + sign for SGX
make SGX=0               # no signing, no hardware
make DEBUG=0             # production enclave
make ENCLAVE_SIZE=64G MAX_THREADS=32
```

## Run

```
gramine-sgx sievedb      # SGX
gramine-direct sievedb   # no SGX
```
