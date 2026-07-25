"""Investigate the new low-base construction:
(A) high+low: decimate the HIGH mesh -> ~3.4k low base; check similarity to high
    (vs the raw low-res scan) + cleanliness.
(B) fragmented low-only: fine alpha-wrap -> decimate to ~3.4k; check similarity to
    the original low + cleanliness.
"""
import numpy as np
import trimesh
from GenerateData.tosca_mesh import mesh_levels_lib as mll
from GenerateData.tosca_mesh._alpha_blend_sweep import alpha_wrap_once
from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
    find_closest_mesh_faces_barycentric_cgal)

TARGET = 3400


def qual(V, F):
    ang = np.degrees(trimesh.Trimesh(V, F, process=False).face_angles).min(1)
    return float(ang.min()), float((ang < 10).mean() * 100), mll.count_face_components(V, F)


def haus(Va, Fa, Vb, diag):  # Vb -> surface(Va,Fa)
    _, _, d = find_closest_mesh_faces_barycentric_cgal(Vb, Va, Fa, return_distances=True)
    d = np.asarray(d, np.float64); return d.max() / diag * 100, d.mean() / diag * 100


# (A) high+low: decimate high -> low base
print("=== (A) decimate LOW base FROM HIGH (high+low shapes) ===", flush=True)
for shape in ["cat0", "victoria0", "michael0"]:
    ms = mll.list_shape_meshes(shape, "TrainData/TOSCA")
    Vh, Fh = mll.load_mesh(min([m for m in ms if m["kind"] == "raw_high"], key=lambda m: m["n_verts"])["path"])
    rl = [m for m in ms if m["kind"] == "raw_low"]
    Vl, Fl = mll.load_mesh(min(rl, key=lambda m: m["n_verts"])["path"]) if rl else (None, None)
    diag = float(np.linalg.norm(Vh.max(0) - Vh.min(0)))
    Vd, Fd = mll.decimate_quadric(Vh, Fh, TARGET, verbose=False)         # decimate high -> ~3.4k
    dh_max, dh_mean = haus(Vh, Fh, Vd, diag)                              # decimated -> high surface
    mn, p10, nc = qual(Vd, Fd)
    line = (f"  {shape:>10}: high={len(Vh):,} -> decim_low V={len(Vd):,} "
            f"haus_to_high(max/mean)={dh_max:.3f}/{dh_mean:.4f}% min_ang={mn:.2f} <10deg={p10:.2f}% comps={nc}")
    if Vl is not None:
        rl_max, rl_mean = haus(Vh, Fh, Vl, diag)
        line += f"  | RAW-low->high(max/mean)={rl_max:.3f}/{rl_mean:.4f}%"
    print(line, flush=True)

# (B) fragmented low-only: fine wrap -> decimate
print("\n=== (B) fragmented low-only: fine-wrap(alpha_div=120) -> decimate to ~3.4k ===", flush=True)
for shape in ["lioness2", "lioness15", "gorilla7"]:
    ms = mll.list_shape_meshes(shape, "TrainData/TOSCA")
    Vl, Fl = mll.load_mesh(min([m for m in ms if m["kind"] == "raw_low"], key=lambda m: m["n_verts"])["path"])
    diag = float(np.linalg.norm(Vl.max(0) - Vl.min(0)))
    Vw, Fw, _ = alpha_wrap_once(Vl, Fl, 120)                              # fine wrap
    ncw = mll.count_face_components(Vw, Fw)
    Vd, Fd = mll.decimate_quadric(Vw, Fw, TARGET, verbose=False)          # decimate wrap -> ~3.4k
    mn, p10, nc = qual(Vd, Fd)
    # similarity of the final decimated base to the ORIGINAL low surface
    o_max, o_mean = haus(Vl, Fl, Vd, diag)
    print(f"  {shape:>10}: low={len(Vl):,}(comps {mll.count_face_components(Vl,Fl)}) "
          f"-> wrap V={len(Vw):,}(comps {ncw}) -> decim V={len(Vd):,} "
          f"min_ang={mn:.2f} <10deg={p10:.2f}% comps={nc} | decim->orig_low(max/mean)={o_max:.3f}/{o_mean:.4f}%", flush=True)
print("\nDONE")
