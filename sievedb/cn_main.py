import argparse
import logging
import sys


def _self_test() -> int:
    log = logging.getLogger("sievedb.cn")
    log.info("importing core modules...")

    from sievedb.crypto import ShardEncryptor
    enc = ShardEncryptor(b"\x00" * 32, enabled=True)
    pt = b"sievedb-enclave-self-test"
    assert enc.decrypt(enc.encrypt(pt)) == pt
    log.info("  AES-256-GCM roundtrip OK")

    from sievedb.cache.kv_cache import KVCache
    from sievedb.cache.semantic_cache import SemanticCache
    KVCache(max_bytes=1 << 20)
    SemanticCache(max_bytes=1 << 20, eviction_policy="lru", global_ranges={})
    log.info("  cache init OK")

    from sievedb.cache.z3_checker import check_containment
    from sievedb.engine.predicate import RangePredicate
    q = RangePredicate(table_name="t", ranges={"x": (1.0, 10.0)})
    c = RangePredicate(table_name="t", ranges={"x": (0.0, 100.0)})
    check_containment(q, c)
    log.info("  Z3 containment OK")

    from sievedb.config import SieveDBConfig
    SieveDBConfig()
    log.info("self-test PASSED")
    return 0


def main(argv=None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        return _self_test()
    logging.getLogger("sievedb.cn").info("ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())
