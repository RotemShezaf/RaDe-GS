import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

TINY_TARGETS = (2000, 1000, 500)
TINY_SOURCES = 16


@pytest.fixture(scope="session")
def tiny_root(tmp_path_factory):
    """Two tiny sphere shapes (3-level ladder) built once per session."""
    from GenerateData.sphere_mesh import sphere_mesh_lib as sml

    root = tmp_path_factory.mktemp("sphere_tiny")
    for idx in (0, 7):
        sml.build_shape(idx, root, targets=TINY_TARGETS,
                        num_sources=TINY_SOURCES, verbose=False)
    return root


@pytest.fixture(scope="session")
def tiny_level_dirs(tiny_root):
    out = {}
    for sd in tiny_root.glob("sphere*"):
        out[sd.name] = sorted(sd.glob("level_*_v*"),
                              key=lambda p: int(p.name.split("_")[1]))
    return out
