from benchmark.datasets.tpch import TPCHDataset
from benchmark.datasets.ssb import SSBDataset

DATASET_REGISTRY = {
    "tpch": TPCHDataset,
    "ssb": SSBDataset,
}
