import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from apc.config import load_config  # noqa: E402
from helpers import small_config, synthetic_table  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def scfg(cfg):
    return small_config(cfg)


@pytest.fixture(scope="session")
def synth(scfg):
    """Small synthetic extract (production collector, 5 % negative retention) with a stable uid column."""
    tab, side, stream = synthetic_table(scfg, seed=11)
    return tab, side, stream


@pytest.fixture(scope="session")
def real_dataset(cfg):
    if not os.environ.get("APC_DATA_DIR"):
        pytest.skip("APC_DATA_DIR not set")
    from apc.data import load_dataset
    return load_dataset(cfg)


def pytest_collection_modifyitems(config, items):
    if os.environ.get("APC_DATA_DIR"):
        return
    skip = pytest.mark.skip(reason="needs APC_DATA_DIR")
    for item in items:
        if "realdata" in item.keywords:
            item.add_marker(skip)
