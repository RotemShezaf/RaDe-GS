"""End-to-end mesh patch generation + dataset loading (input_type=mesh).

Builds a tiny fake mesh_multilevel layout on disk (one shape, one level) with a
mock Euclidean geodesic, runs the mesh patch path of
create_tosca_training_patches, then loads the result via GaussianPatchDataset.
No CGAL / VTP / disk TOSCA data required.
"""

import argparse
import json
import sys
from pathlib import Path

# Ensure the repo root (not DataSets/) is first on sys.path so top-level
# ``utils`` resolves to the repo-root package, not DataSets/utils.
_ROOT = Path(__file__).resolve().parents[2]
_DS = Path(__file__).resolve().parents[1]
if str(_DS) in sys.path:
    sys.path.remove(str(_DS))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import trimesh

from DataSets.utils.training_patches_helpers import (
    GaussianData, PatchConfig, generate_training_examples, create_train_example,
)
from DataSets.gaussian_dataset import GaussianPatchDataset
import DataSets.create_tosca_training_patches as ctp


def _make_fake_mesh_shape(root, shape="shapeX", subdivisions=3):
    m = trimesh.creation.icosphere(subdivisions=subdivisions)  # 642 verts at subdiv 3
    V = np.asarray(m.vertices, np.float64)
    F = np.asarray(m.faces, np.int64)
    sd = root / shape / f"level_1_v{len(V)}"
    sd.mkdir(parents=True)
    m.export(str(sd / "mesh.ply"))
    np.savez(sd / "normals.npz", normals=np.asarray(m.vertex_normals, np.float32))
    np.savez(sd / "level_map.npz", to_level0=np.arange(len(V), dtype=np.int64))
    src = np.array([0, 100, 300, 500], dtype=np.int64)
    dvert = np.linalg.norm(V[None, :, :] - V[src][:, None, :], axis=2).astype(np.float32)
    np.savez(sd / "gt_geodesic.npz", dvert=dvert, source_vertex_indices=src,
             source_positions=V[src], source_level0_indices=src)
    (root / shape / "manifest.json").write_text(json.dumps(
        {"shape": shape, "levels": [
            {"level": 1, "dir": sd.name, "n_verts": int(len(V)), "n_faces": int(len(F))}]}))
    return sd, V, F


def test_process_single_mesh_level_shapes(tmp_path):
    sd, V, F = _make_fake_mesh_shape(tmp_path)
    args = argparse.Namespace(attributes=["xyz"], rings=[2],
                              mesh_root=str(tmp_path), input_type="mesh")
    out = ctp.process_single_mesh_level(sd, args)
    (geo, pos, sc, ro, op, no, sh, ring_nbrs_dict, ring1, normf, ppd,
     shape, tex, sstats, sdf, bad, geo_center) = out
    assert geo_center is None                          # use_geodesic_neighbors off
    assert pos.shape == V.shape
    assert sc is None and ro is None and op is None and sh is None and sdf is None
    assert shape == "shapeX" and tex == "mesh"
    assert no is None                                  # normals not requested
    assert 1 in ring_nbrs_dict and 2 in ring_nbrs_dict
    assert geo["geodesic_distances"].shape == (4, len(V))
    assert normf > 0 and ppd.shape == (len(V),)


def test_mesh_attribute_guard_rejects_gaussian_attrs(tmp_path):
    sd, V, F = _make_fake_mesh_shape(tmp_path)
    args = argparse.Namespace(attributes=["xyz", "scale"], rings=[2],
                              mesh_root=str(tmp_path), input_type="mesh")
    import pytest
    with pytest.raises(ValueError):
        ctp.process_single_mesh_level(sd, args)


def test_mesh_patch_generation_and_dataset_load(tmp_path):
    sd, V, F = _make_fake_mesh_shape(tmp_path)
    args = argparse.Namespace(attributes=["xyz"], rings=[2],
                              mesh_root=str(tmp_path), input_type="mesh")
    (geo, pos, sc, ro, op, no, sh, ring_nbrs_dict, ring1, normf, ppd,
     shape, tex, sstats, sdf, bad, geo_center) = ctp.process_single_mesh_level(sd, args)

    gdata = GaussianData(positions=pos, normals=no, per_point_nn_distances=ppd)
    pcfg = PatchConfig(ring=2, normalization_factor=normf, nn_mean=1.0,
                       attributes=["xyz"], use_mahalanobis=False, use_r1_min_val=True,
                       ring_size_mapping={"euclidean": {2: 64, 3: 256}},
                       mask_constant=-10.0, disable_outlier_filtering=True)
    examples = generate_training_examples(
        geo, ring_nbrs_dict, ring1, num_iterations=5, num_sources=2,
        num_train_points=10, gaussian_data=gdata, patch_config=pcfg,
        seed=0, num_workers=1, verbose=False)
    assert len(examples) > 0

    out = tmp_path / "patches"
    out.mkdir()
    np.save(out / f"gaussian_examples_ring2_n{len(examples)}.npy", examples)

    cfg = {
        "output_dir": str(out), "attributes": ["xyz"], "input_type": "mesh",
        "use_mahalanobis": False, "use_r1_min_val": True, "mask_constant": -10.0,
        "ring_size_mapping": {"euclidean": {2: 64, 3: 256}},
    }
    ds = GaussianPatchDataset(config=cfg, ring=2, attributes=["xyz"], use_r1_min=True)
    assert ds.input_type == "mesh"
    assert len(ds) == len(examples)
    # __getitem__ returns (neighborhood, point_features, target, valid_mask)
    nb, pf, target, vmask = ds[0]
    assert nb.ndim == 2 and nb.shape[0] == ds.max_neighbors
    assert vmask.shape[0] == ds.max_neighbors
    assert bool(vmask.any())                      # at least one valid neighbor
    assert np.isfinite(float(target))


# ---------------------------------------------------------------------------
# Ring-priority truncation policy (truncate_ring_priority)
# ---------------------------------------------------------------------------
# Synthetic target P (idx 0) with 9 valid neighbors where Euclidean distance
# DISAGREES with BFS hop: hop-1 neighbors are Euclidean-FAR (norm 10), hop-3
# neighbors are Euclidean-CLOSE (norm 0.5). cap=4 forces truncation, so the two
# policies keep provably different sets:
#   ring-priority -> keep the 4 hop-1 neighbors (inner ring), drop outer rings.
#   distance      -> keep the Euclidean-closest (hop-3 c's) + geo-min force.
# geo-min neighbor (a1, raw geo 1.0) must survive under BOTH (shifted to 0.0).
_MASK = -10.0
_CAP = 4


def _ring_priority_scenario():
    # ids: P=0; hop1 a1..a4=1..4; hop2 b1,b2=5,6; hop3 c1,c2,c3=7,8,9
    pos = np.array([
        [0, 0, 0],                                            # 0  P
        [10, 0, 0], [0, 10, 0], [0, 0, 10], [-10, 0, 0],      # 1-4 hop1 (norm 10, FAR)
        [1, 0, 0], [0, 1, 0],                                 # 5-6 hop2 (norm 1)
        [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5],                # 7-9 hop3 (norm 0.5, CLOSE)
    ], dtype=np.float64)
    # a1 (idx1) is geo-min (1.0); inner rings small geo, outer rings larger geo
    geo = np.array([100.0, 1.0, 5.0, 5.1, 5.2, 6.0, 6.1, 7.0, 7.1, 7.2])
    ring1 = {0: [1, 2, 3, 4], 1: [0, 5], 2: [0, 6], 3: [0], 4: [0],
             5: [1, 7, 8], 6: [2, 9], 7: [5], 8: [5], 9: [6]}
    ring1 = {k: np.array(v, dtype=np.int64) for k, v in ring1.items()}
    ring_nbrs = {0: np.array([1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int64)}
    return pos, geo, ring1, ring_nbrs


def _make_pcfg(ring_priority):
    return PatchConfig(ring=3, normalization_factor=1.0, nn_mean=1.0,
                       attributes=["xyz"], ring_size_mapping={"euclidean": {3: _CAP}},
                       mask_constant=_MASK, disable_outlier_filtering=True,
                       use_r1_min_val=False, truncate_ring_priority=ring_priority)


def _kept_geos(example):
    nb = np.asarray(example[:_CAP * 4]).reshape(_CAP, 4)[:, 3]
    return nb[nb != _MASK]


def test_truncate_ring_priority_keeps_inner_rings():
    pos, geo, ring1, ring_nbrs = _ring_priority_scenario()
    gdata = GaussianData(positions=pos, per_point_nn_distances=np.ones(len(pos)))
    ex_rp = create_train_example(0, geo, ring_nbrs, ring1, gaussian_data=gdata,
                                 patch_config=_make_pcfg(True))
    ex_d = create_train_example(0, geo, ring_nbrs, ring1, gaussian_data=gdata,
                                patch_config=_make_pcfg(False))
    assert ex_rp is not None and ex_d is not None
    kept_rp, kept_d = _kept_geos(ex_rp), _kept_geos(ex_d)
    assert len(kept_rp) == _CAP and len(kept_d) == _CAP
    # geo-min (shifted to 0.0) survives under BOTH policies
    assert np.isclose(kept_rp.min(), 0.0) and np.isclose(kept_d.min(), 0.0)
    # ring-priority keeps only inner (low-geo) hop-1 neighbors; distance keeps the
    # Euclidean-close hop-3 neighbors (high geo). Scale-invariant comparison:
    assert kept_rp.max() < kept_d.max()


def test_truncate_geo_min_always_kept_when_euclidean_farthest():
    # a1 is geo-min AND Euclidean-farthest (norm 10) -> must be force-kept by both.
    pos, geo, ring1, ring_nbrs = _ring_priority_scenario()
    gdata = GaussianData(positions=pos, per_point_nn_distances=np.ones(len(pos)))
    for rp in (True, False):
        ex = create_train_example(0, geo, ring_nbrs, ring1, gaussian_data=gdata,
                                  patch_config=_make_pcfg(rp))
        assert np.isclose(_kept_geos(ex).min(), 0.0)


def test_isolated_vertex_returns_none():
    pos = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float64)
    geo = np.array([0.0, 1.0])
    ring1 = {0: np.array([], dtype=np.int64), 1: np.array([0], dtype=np.int64)}
    ring_nbrs = {0: np.array([], dtype=np.int64)}
    gdata = GaussianData(positions=pos, per_point_nn_distances=np.ones(2))
    ex = create_train_example(0, geo, ring_nbrs, ring1, gaussian_data=gdata,
                              patch_config=_make_pcfg(True))
    assert ex is None
