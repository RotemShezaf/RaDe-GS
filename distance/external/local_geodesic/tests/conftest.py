"""Pytest fixtures / path setup for local_geodesic tests."""
import os
import sys
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.dirname(HERE)                       # distance/external/local_geodesic
EXT_DIR = os.path.dirname(MODULE_DIR)                    # distance/external
REPO_ROOT = os.path.dirname(os.path.dirname(EXT_DIR))    # RaDe-GS

for p in (MODULE_DIR, os.path.join(EXT_DIR, "vtp"), os.path.join(EXT_DIR, "fmm")):
    if p not in sys.path:
        sys.path.insert(0, p)


def make_grid(n=21, extent=2.0):
    """Planar n x n grid in z=0 with single-diagonal triangulation."""
    xs = np.linspace(0, extent, n)
    X, Y = np.meshgrid(xs, xs)
    V = np.stack([X.ravel(), Y.ravel(), np.zeros(n * n)], 1).astype(np.float64)
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b = i * n + j, i * n + j + 1
            c, d = (i + 1) * n + j, (i + 1) * n + j + 1
            faces.append([a, b, d])
            faces.append([a, d, c])
    return V, np.asarray(faces, np.int32)


def make_sphere(subdiv=3):
    """Icosphere via trimesh (geodesic == great-circle distance)."""
    trimesh = pytest.importorskip("trimesh")
    m = trimesh.creation.icosphere(subdivisions=subdiv, radius=1.0)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int32)


def find_real_mesh():
    """Return (V, F) of a real TOSCA level if available, else None."""
    candidates = [
        "TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2/cat6/level_6_v6800/mesh.ply",
        "TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2/cat0/level_6_v6800/mesh.ply",
        "TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf/cat6/level_6_v6800/mesh.ply",
        "TrainData/TOSCA/mesh_multilevel/cat7/level_6_v3465/mesh.ply",
    ]
    try:
        import trimesh
    except Exception:
        return None
    for rel in candidates:
        p = os.path.join(REPO_ROOT, rel)
        if os.path.exists(p):
            m = trimesh.load(p, process=False)
            return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int32)
    return None


def find_large_mesh():
    p = os.path.join(REPO_ROOT,
                     "TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf/cat6/level_1_v217600/mesh.ply")
    if not os.path.exists(p):
        return None
    try:
        import trimesh
    except Exception:
        return None
    m = trimesh.load(p, process=False)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int32)
