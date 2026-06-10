SGX           ?= 1
DEBUG         ?= 1
EDMM          ?= 1
ENCLAVE_SIZE  ?= 64G
MAX_THREADS   ?= 32
LOG_LEVEL     ?= error

REPO_DIR := $(realpath $(dir $(realpath $(lastword $(MAKEFILE_LIST))))/..)
HOME_DIR := $(HOME)
PYTHON   := /usr/bin/python3.12
ARCH_LIBDIR := /lib/x86_64-linux-gnu

DEBUG_BOOL := $(if $(filter 1,$(DEBUG)),true,false)
EDMM_BOOL  := $(if $(filter 1,$(EDMM)),true,false)

.PHONY: all sgx no-sgx clean

ifeq ($(SGX),1)
all: sievedb.manifest.sgx sievedb.sig
else
all: sievedb.manifest
endif

sievedb.manifest: sievedb.manifest.template
	@echo "[gramine] rendering manifest..."
	gramine-manifest \
		-Dlog_level=$(LOG_LEVEL) \
		-Dentrypoint=$(PYTHON) \
		-Darch_libdir=$(ARCH_LIBDIR) \
		-Drepo_dir=$(REPO_DIR) \
		-Dhome=$(HOME_DIR) \
		-Ddebug=$(DEBUG_BOOL) \
		-Dedmm=$(EDMM_BOOL) \
		-Denclave_size=$(ENCLAVE_SIZE) \
		-Dmax_threads=$(MAX_THREADS) \
		$< $@

sievedb.sig sievedb.manifest.sgx: sievedb.manifest enclave-key.pem
	@echo "[gramine] signing enclave (debug=$(DEBUG))..."
	gramine-sgx-sign \
		--manifest sievedb.manifest \
		--key enclave-key.pem \
		--output sievedb.manifest.sgx

enclave-key.pem:
	@echo "[gramine] generating local enclave signing key (3072-bit RSA, e=3)..."
	openssl genrsa -3 -out $@ 3072
	@chmod 600 $@

clean:
	rm -f sievedb.manifest sievedb.manifest.sgx sievedb.sig

.PHONY: distclean
distclean: clean
	rm -f enclave-key.pem
