"""Render + export cat0 mesh candidates so the smoothness difference is visible.

For levels 6 (5k) and 4 (20k), produce: subset(base), subset+flip+Taubin25,
quadric+Taubin20. Saves each as PLY (open in any viewer) and attempts a flat-
shaded PNG (flat shading makes faceting/roughness obvious). Sources kept exact.
"""
import numpy as np
import trimesh
import trimesh.smoothing as sm
from pathlib import Path
from GenerateData.tosca_mesh.mesh_levels_lib import decimate_quadric, delaunay_edge_flip

ROOT = Path("TrainData/TOSCA/mesh_multilevel/cat0")
OUT = ROOT / "_smoothing_compare"
OUT.mkdir(exist_ok=True)


def load_level(level):
    cand = max(ROOT.glob(f"level_{level}_v*"), key=lambda p: p.stat().st_mtime)
    m = trimesh.load(str(cand / "mesh.ply"), process=False)
    sl = np.load(cand / "source_map.npz")["source_local"]
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64), sl


src_pos = np.load(ROOT / "sources.npz")["source_positions"]
V0, F0, _ = load_level(0)


def taubin(V, F, sl, it):
    m = trimesh.Trimesh(V.copy(), F.copy(), process=False)
    sm.filter_taubin(m, lamb=0.5, nu=0.53, iterations=it)
    Vs = np.asarray(m.vertices, np.float64)
    if sl is not None:
        Vs[sl] = src_pos
    return Vs, F


def try_render(V, F, path):
    try:
        import pyrender, os
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        m = trimesh.Trimesh(V, F, process=False)
        mesh = pyrender.Mesh.from_trimesh(m, smooth=False)  # flat shading -> shows facets
        scene = pyrender.Scene(bg_color=[1, 1, 1, 1], ambient_light=[0.3, 0.3, 0.3])
        scene.add(mesh)
        cen = m.vertices.mean(0); ext = float(np.ptp(m.vertices, 0).max())
        cam = pyrender.PerspectiveCamera(yfov=np.pi / 4)
        pose = np.eye(4); pose[:3, 3] = cen + np.array([0, 0, ext * 1.8])
        scene.add(cam, pose=pose)
        scene.add(pyrender.DirectionalLight(intensity=3.0), pose=pose)
        r = pyrender.OffscreenRenderer(900, 900)
        color, _ = r.render(scene); r.delete()
        import imageio; imageio.imwrite(str(path), color)
        return True
    except Exception as e:
        return f"render-failed: {type(e).__name__}: {e}"


for level in (6, 4):
    V, F, sl = load_level(level)
    Vq, Fq = decimate_quadric(V0, F0, len(V), verbose=False)
    Vqt, Fqt = taubin(Vq, Fq, None, 20)
    Vst, Fst = taubin(V, F, sl, 25)
    variants = {"subset_base": (V, F), "subset_taubin25": (Vst, Fst),
                "quadric_taubin20": (Vqt, Fqt)}
    for name, (Vv, Ff) in variants.items():
        ply = OUT / f"cat0_L{level}_{name}.ply"
        trimesh.Trimesh(Vv, Ff, process=False).export(str(ply))
        png = OUT / f"cat0_L{level}_{name}.png"
        res = try_render(Vv, Ff, png)
        print(f"  L{level} {name}: saved {ply.name}" + ("" if res is True else f"  [{res}]"))
print(f"\nAll candidates under: {OUT}")
print("DONE")
