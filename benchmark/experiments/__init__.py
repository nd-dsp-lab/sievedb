from benchmark.experiments.cache import CacheExperiment
from benchmark.experiments.cache_sweep import CacheSweepExperiment
from benchmark.experiments.comparison import ComparisonExperiment
from benchmark.experiments.hybrid import HybridExperiment
from benchmark.experiments.micro import MicroExperiment
from benchmark.experiments.multitable import (
    MultiTablePushdownExperiment, MultiTablePushdownSSBExperiment,
)
from benchmark.experiments.pushdown import PushdownExperiment, PushdownSSBExperiment
from benchmark.experiments.shard_size import ShardSizeSweepExperiment
from benchmark.experiments.skew import SkewExperiment

EXPERIMENT_REGISTRY = {
    "pushdown": PushdownExperiment,
    "pushdown_ssb": PushdownSSBExperiment,
    "cache": CacheExperiment,
    "hybrid": HybridExperiment,
    "micro": MicroExperiment,
    "skew": SkewExperiment,
    "multitable": MultiTablePushdownExperiment,
    "multitable_ssb": MultiTablePushdownSSBExperiment,
    "shard_size": ShardSizeSweepExperiment,
    "cache_sweep": CacheSweepExperiment,
    "comparison": ComparisonExperiment,
}
