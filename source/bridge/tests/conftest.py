import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from tests.mock_ring0 import MockRing0, seed_workspace
from xaip_bridge.data_scfg import build_dataset
from xaip_bridge.workspace_registry import git_executable


@pytest.fixture(scope="session", autouse=True)
def native_git_path():
    executable = Path(git_executable())
    with pytest.MonkeyPatch.context() as patch:
        if executable.is_absolute():
            patch.setenv("PATH", str(executable.parent), prepend=os.pathsep)
        yield


@pytest.fixture
def workspace(tmp_path):
    return seed_workspace(tmp_path / "workspace")


@pytest.fixture(scope="session")
def ro_workspace(tmp_path_factory):
    """Shared read-only seeded workspace for tests that never write into it."""
    return seed_workspace(tmp_path_factory.mktemp("ro_workspace"))


@pytest.fixture(scope="session")
def dataset():
    """The authored SCFG curriculum, built once for the whole fast suite.

    Rows are frozen dataclasses; each test only reads them. Building this per
    module cost about a second of the 15 s core-suite budget.
    """
    return build_dataset()


@pytest.fixture(scope="session")
def micro_dataset():
    """The frozen MicroCortex curriculum, built once per session for read-only checks."""
    from xaip_bridge.cortex_data import build_dataset as build_micro_dataset

    return build_micro_dataset()


@pytest.fixture(scope="session")
def promoted_v2():
    """Session-cached promoted Cortex-v2 runtime (read-only inference)."""
    from xaip_bridge.cortex_v2_runtime import CortexV2
    from xaip_bridge.native_memory import DEFAULT_DIR

    model = CortexV2(DEFAULT_DIR / "cortex_v2", require_promoted=True)
    if not model.active:
        pytest.skip("Promoted Cortex-v2 checkpoint unavailable")
    return model


@pytest.fixture(scope="session")
def _shared_ring0():
    with MockRing0() as server:
        yield server


@pytest.fixture
def ring0(_shared_ring0):
    _shared_ring0.reset()
    return _shared_ring0


@pytest.fixture(scope="session")
def _shared_cortex():
    from tests.mock_cortex import MockCortex

    with MockCortex() as server:
        yield server


@pytest.fixture
def cortex_server(_shared_cortex):
    _shared_cortex.reset()
    return _shared_cortex
