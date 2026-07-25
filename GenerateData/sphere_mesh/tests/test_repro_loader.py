"""Reproducibility (seed => byte-identical) + DataSets mesh-loader integration."""
import argparse
import filecmp

import numpy as np
import pytest

from GenerateData.sphere_mesh import sphere_mesh_lib as sml


def test_same_seed_byte_identical(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for root in (a, b):
        sml.build_shape(5, root, targets=(1200, 600), num_sources=8,
                        verbose=False)
    la = sorted((a / "sphere5").glob("level_*_v*"))
    lb = sorted((b / "sphere5").glob("level_*_v*"))
    assert [p.name for p in la] == [p.name for p in lb]
    for da, db in zip(la, lb):
        for fname in ("mesh.ply", "gt_geodesic.npz", "normals.npz",
                      "source_map.npz"):
            assert filecmp.cmp(da / fname, db / fname, shallow=False), \
                f"{da.name}/{fname} not byte-identical across reruns"


def test_skip_existing_resumes(tmp_path):
    sml.build_shape(5, tmp_path, targets=(1200, 600), num_sources=8,
                    verbose=False)
    man = sml.build_shape(5, tmp_path, targets=(1200, 600), num_sources=8,
                          skip_existing=True, verbose=False)
    assert all(l.get("skipped_existing") for l in man["levels"])


def test_selector_resolves_and_loader_reads(tiny_root, tiny_level_dirs):
    """The DataSets mesh path (input_type: mesh) consumes a generated level."""
    dstp = pytest.importorskip("DataSets.create_tosca_training_patches")

    # fully-resolved selector line -> exact dir (no level_1/level_10 collision)
    ld = tiny_level_dirs["sphere0"][0]
    entry = f"sphere0/{ld.name}"
    dirs = dstp.resolve_mesh_level_dirs(entry, tiny_root)
    assert dirs == [ld]

    args = argparse.Namespace(attributes=["xyz"], rings=[2],
                              use_geodesic_neighbors=False)
    out = dstp.process_single_mesh_level(ld, args)
    (geodesic_data, positions, _s, _r, _o, normals, _sh, ring_nbrs_dict,
     ring1_nbrs, norm_factor, per_point_dist, shape, texture, _stats,
     _sdf, _bad, geo_center) = out
    V = int(ld.name.split("_v")[1])
    assert shape == "sphere0" and texture == "mesh"
    assert len(positions) == V
    assert geodesic_data["geodesic_distances"].shape[1] == V
    assert norm_factor > 0 and len(per_point_dist) == V
    assert set(ring_nbrs_dict) >= {1, 2}
    assert geo_center is None
    # every vertex has ring-1 topology neighbors on a closed sphere mesh
    assert all(len(ring1_nbrs[i]) >= 3 for i in range(0, V, 97))


def test_geodesic_neighbors_path(tiny_level_dirs):
    """use_geodesic_neighbors=True mirrors the active v2_mmp mesh configs."""
    dstp = pytest.importorskip("DataSets.create_tosca_training_patches")
    try:  # same lazy import (path-adding) the pipeline itself uses
        from GenerateData.utils.data_generation_utils import _import_local_geodesic
        _import_local_geodesic()
    except ImportError:
        pytest.skip("local_geodesic C++ extension not built")

    ld = tiny_level_dirs["sphere0"][-1]  # coarsest: fast
    args = argparse.Namespace(attributes=["xyz", "geodesic_center"],
                              rings=[2], use_geodesic_neighbors=True,
                              geodesic_margin=2, geodesic_n_threads=2,
                              geodesic_method="mmp")
    out = dstp.process_single_mesh_level(ld, args)
    ring_nbrs_dict, geo_center = out[7], out[16]
    assert geo_center is not None and 2 in geo_center
    v0 = next(iter(geo_center[2]))
    assert len(geo_center[2][v0]) == len(ring_nbrs_dict[2][v0])
    assert np.isfinite(np.asarray(geo_center[2][v0])).all()
