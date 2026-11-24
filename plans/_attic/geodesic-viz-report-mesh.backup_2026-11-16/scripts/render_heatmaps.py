"""True-surface heatmap renderings (report items 6-9) via pyrender offscreen EGL.

Per (shape, level) [items 6-7]:
  heatmaps/<shape>/<level>/value.png  — GT / Ours / baselines, shared scale,
      N continuous isolines of equal geodesic (vector overlay, hidden-line
      removed), second row = zoom on the auto-picked worst-Ours-|error|
      region (camera along the vertex normal).
  heatmaps/<shape>/<level>/signed.png — signed error (pred - GT) per method,
      coolwarm symmetric at +-max, no isolines, no GT row.

Grids at one level [items 8-9]:
  grid_value_level<k>.png  — rows = GT, Ours, baselines; columns = the five
      grid shapes; isolines on; color scale shared per column; no border lines.
  grid_signed_level<k>.png — same grid, signed errors, GT row dropped, no lines.

Quality conventions (2026-07-10):
  - camera distance fitted analytically to the per-vertex angular extent, so
    every animal fills the viewport (margin ~4%);
  - offscreen renders at 1600x1300 with pyrender's 4x MSAA;
  - each panel is auto-cropped to the union content bbox of its row (per-combo)
    or column (grids), and subplot cells take their aspect from the crop, so
    inter-panel whitespace is minimal;
  - isolines are extracted as marching-triangle segments on the mesh, projected
    with the panel camera, occlusion-tested against the depth buffer, and drawn
    as continuous anti-aliased vector lines (never painted on vertices — vertex
    painting dissolves into dots on coarse meshes).

Colors: viridis (sequential, magnitude) for geodesic value; coolwarm
(diverging, neutral midpoint) for signed error; NaN/missing = light gray.

Run on a GPU node (EGL):  srun --gres=gpu:1 ... python render_heatmaps.py ...

Usage:
    python render_heatmaps.py --eval_dir <eval_output_dir> [--methods vtp,fmm,heat]
        [--shapes all] [--levels all] [--mode both|per_combo|grids]
        [--grid_level 3] [--grid_shapes cat0,centaur1,horse0,david0,dog0]
        [--isolines 20] [--width 1600] [--height 1300] [--force]
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_report_lib as lib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, TwoSlopeNorm

NAN_GRAY = np.array([0.82, 0.82, 0.82, 1.0])
ISO_COLOR = (0.30, 0.30, 0.30)   # dark gray (was near-black 0.08)
# Azimuth 225° views the animals' front-3/4 (45° showed them from behind, 2026-07-10).
ELEV_DEG, AZIM_DEG, FOV_DEG = 30.0, 225.0, 40.0
PANEL_IN = 3.3          # per-panel width (inches) in composed figures
FIG_DPI = 240
ISO_LW = 0.32           # isoline width (points) — thin


# ─────────────────────────────────────────────────────────────────────────────
# Rendering primitives
# ─────────────────────────────────────────────────────────────────────────────

class SurfaceRenderer:
    """One EGL offscreen renderer reused across all panels."""

    def __init__(self, width=1600, height=1300):
        import pyrender
        self.pyrender = pyrender
        self.width, self.height = int(width), int(height)
        self.aspect = self.width / self.height
        self.r = pyrender.OffscreenRenderer(self.width, self.height)

    def render(self, V, F, colors_rgba, cam_pose):
        """Returns (color HxWx3 uint8, depth HxW float — metric, 0=background)."""
        import trimesh
        pyrender = self.pyrender
        tm = trimesh.Trimesh(V, F, process=False)
        tm.visual.vertex_colors = (np.clip(colors_rgba, 0, 1) * 255).astype(np.uint8)
        mesh = pyrender.Mesh.from_trimesh(tm, smooth=True)
        scene = pyrender.Scene(bg_color=[1.0, 1.0, 1.0, 1.0],
                               ambient_light=[0.45, 0.45, 0.45])
        scene.add(mesh)
        # clip planes from actual camera-to-scene geometry (defaults clip
        # TOSCA-scale scenes: zfar=100 < typical camera distance ~150-200)
        center = V.mean(axis=0)
        radius = float(np.linalg.norm(V - center, axis=1).max()) or 1.0
        d = float(np.linalg.norm(np.asarray(cam_pose[:3, 3]) - center))
        cam = pyrender.PerspectiveCamera(
            yfov=math.radians(FOV_DEG),
            znear=max(d - 2.0 * radius, 1e-3 * radius, 1e-4),
            zfar=d + 3.0 * radius)
        scene.add(cam, pose=cam_pose)
        scene.add(pyrender.DirectionalLight(intensity=2.6), pose=cam_pose)
        fill = cam_pose.copy()
        fill[:3, :3] = -fill[:3, :3]
        scene.add(pyrender.DirectionalLight(intensity=0.8), pose=fill)
        color, depth = self.r.render(scene)
        return color, depth

    def close(self):
        self.r.delete()


def default_pose(V, aspect=1.0, margin=1.045):
    """Whole-shape camera: elev 30 / azim 45, animals upright (world +Z up).

    Camera distance is fitted analytically: for each vertex the perspective
    constraint is d >= (p·back) + max(|x|/tanH, |y|/tanV), so the animal fills
    the viewport up to `margin` instead of the loose bounding-sphere fit.
    """
    center = V.mean(axis=0)
    e, az = math.radians(ELEV_DEG), math.radians(AZIM_DEG)
    back = np.array([math.cos(e) * math.cos(az),
                     math.cos(e) * math.sin(az), math.sin(e)])
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(world_up, back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    p = V - center
    x, y, zb = p @ right, p @ up, p @ back
    tan_v = math.tan(math.radians(FOV_DEG / 2))
    tan_h = tan_v * aspect
    d = float((zb + np.maximum(np.abs(x) / tan_h, np.abs(y) / tan_v)
               * margin).max())
    radius = float(np.linalg.norm(p, axis=1).max()) or 1.0
    d = max(d, float(zb.max()) + 1e-3 * radius)
    return _look_at(center + back * d, center)


def zoom_pose(V, F, target_idx, zoom_frac=0.14):
    """Close-up on one vertex, camera along its outward normal (always visible)."""
    import trimesh
    tm = trimesh.Trimesh(V, F, process=False)
    n = np.asarray(tm.vertex_normals[target_idx], dtype=np.float64)
    if not np.isfinite(n).all() or np.linalg.norm(n) < 1e-9:
        n = np.array([0.0, 0.0, 1.0])
    n = n / np.linalg.norm(n)
    center = V.mean(axis=0)
    radius = float(np.linalg.norm(V - center, axis=1).max()) or 1.0
    dist = zoom_frac * radius / math.tan(math.radians(FOV_DEG / 2))
    v = V[target_idx]
    return _look_at(v + n * dist, v)


def _look_at(pos, target):
    """OpenGL camera pose (looks down -Z, +Y up), world +Z as up reference.

    Right-handed basis (right x up = back) — a mirrored frame flips triangle
    winding and backface culling then discards the entire mesh.
    """
    pos = np.asarray(pos, float)
    forward = np.asarray(target, float) - pos
    forward = forward / np.linalg.norm(forward)
    back = -forward
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(back, world_up))) > 0.999:
        world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(world_up, back)
    right = right / np.linalg.norm(right)
    up = np.cross(back, right)               # unit by construction
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2] = right, up, back
    pose[:3, 3] = pos
    return pose


def _cmap(name):
    try:
        return matplotlib.colormaps[name]
    except (AttributeError, KeyError):
        return cm.get_cmap(name)


def colorize(values, vmin, vmax, cmap_name):
    """Vertex RGBA from a scalar field; NaN gray. Isolines are NOT painted on
    vertices (they dissolve into dots on coarse meshes) — they are drawn as
    projected vector overlays, see iso_segments/project_segments."""
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    norm = Normalize(vmin=vmin, vmax=vmax) if cmap_name != "coolwarm" else \
        TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    rgba = _cmap(cmap_name)(norm(np.where(finite, values, vmin)))
    rgba[~finite] = NAN_GRAY
    return rgba


# ─────────────────────────────────────────────────────────────────────────────
# Continuous isolines: marching triangles → project → hidden-line removal
# ─────────────────────────────────────────────────────────────────────────────

def iso_segments(V, F, values, iso_vals):
    """3D segments of the iso-contours of a per-vertex field (marching
    triangles). Returns (S, 2, 3); triangles with non-finite values skipped."""
    values = np.asarray(values, dtype=np.float64)
    tv = values[F]                                        # (T,3)
    ok = np.isfinite(tv).all(axis=1)
    Fo, tvo = F[ok], tv[ok]
    if Fo.size == 0:
        return np.zeros((0, 2, 3))
    edges = ((0, 1), (1, 2), (2, 0))
    out = []
    for c in iso_vals:
        below = tvo < c                                   # (T,3)
        pts = np.zeros((Fo.shape[0], 3, 3))
        crossed = np.zeros((Fo.shape[0], 3), dtype=bool)
        for k, (i, j) in enumerate(edges):
            m = below[:, i] != below[:, j]
            if not m.any():
                continue
            vi, vj = tvo[m, i], tvo[m, j]
            t = ((c - vi) / (vj - vi))[:, None]
            pts[m, k] = V[Fo[m, i]] + t * (V[Fo[m, j]] - V[Fo[m, i]])
            crossed[m, k] = True
        tri = crossed.sum(axis=1) == 2
        if not tri.any():
            continue
        first_two = np.argsort(~crossed[tri], axis=1)[:, :2]      # crossing edges
        out.append(np.take_along_axis(pts[tri], first_two[:, :, None], axis=1))
    return np.concatenate(out, axis=0) if out else np.zeros((0, 2, 3))


def project_segments(segs, cam_pose, width, height, depth, tol):
    """Project 3D segments to pixel coords; keep only segments whose both
    endpoints pass the depth-buffer visibility test (front surface)."""
    if segs.size == 0:
        return np.zeros((0, 2, 2))
    R, t = cam_pose[:3, :3], cam_pose[:3, 3]
    pc = (segs.reshape(-1, 3) - t) @ R                    # camera-frame coords
    z = -pc[:, 2]                                         # metric depth (front>0)
    tan_v = math.tan(math.radians(FOV_DEG / 2))
    tan_h = tan_v * (width / height)
    zsafe = np.where(z > 1e-9, z, np.nan)
    u = (pc[:, 0] / (zsafe * tan_h) + 1.0) * 0.5 * width
    v = (1.0 - (pc[:, 1] / (zsafe * tan_v) + 1.0) * 0.5) * height
    ui = np.clip(np.nan_to_num(u).round().astype(int), 0, width - 1)
    vi = np.clip(np.nan_to_num(v).round().astype(int), 0, height - 1)
    dsamp = depth[vi, ui]
    vis = np.isfinite(u) & np.isfinite(v) & \
        ((dsamp <= 0) | (z <= dsamp + tol))               # bg pixel = silhouette
    vis = vis.reshape(-1, 2).all(axis=1)
    return np.stack([u, v], axis=1).reshape(-1, 2, 2)[vis]


def _vis_tol(mean_edge, V):
    radius = float(np.linalg.norm(V - V.mean(axis=0), axis=1).max()) or 1.0
    me = mean_edge if (mean_edge is not None and np.isfinite(mean_edge)) else \
        0.01 * radius
    return 0.9 * me + 1e-3 * radius


# ─────────────────────────────────────────────────────────────────────────────
# Panel composition: tight crops, aspect-driven cells, vector iso overlay
# ─────────────────────────────────────────────────────────────────────────────

def content_bbox(img, tol=6, pad=10):
    """(y0, y1, x0, x1) of non-background content (white bg)."""
    mask = (255 - img[..., :3].astype(np.int16) > tol).any(axis=2)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return 0, img.shape[0], 0, img.shape[1]
    return (max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, img.shape[0]),
            max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, img.shape[1]))


def union_bbox(bboxes):
    return (min(b[0] for b in bboxes), max(b[1] for b in bboxes),
            min(b[2] for b in bboxes), max(b[3] for b in bboxes))


def show_panel(ax, img, bbox, segs_uv=None):
    """Cropped imshow + continuous isoline overlay in cropped pixel coords."""
    y0, y1, x0, x1 = bbox
    ax.imshow(img[y0:y1, x0:x1], interpolation="lanczos")
    ax.set_axis_off()
    if segs_uv is not None and len(segs_uv):
        shifted = segs_uv - np.array([x0, y0], dtype=float)[None, None, :]
        lc = LineCollection(shifted, colors=[ISO_COLOR], linewidths=ISO_LW,
                            capstyle="round", antialiased=True)
        ax.add_collection(lc, autolim=False)


# ─────────────────────────────────────────────────────────────────────────────
# Field assembly
# ─────────────────────────────────────────────────────────────────────────────

def build_fields(lvl_dir, csv_path, methods, num_sources, seed):
    """OrderedDict name -> full-vertex field (NaN where undefined) + rows + df."""
    fields, rows, df = {}, None, None
    if csv_path is not None:
        df = lib.load_eval_csv(csv_path)
        rows, _ = lib.resolve_source_rows(lvl_dir, df, num_sources, seed)
    else:
        # No eval CSV: sibling levels share rows; fall back to seed replication.
        dvert, _ = lib.load_gt(lvl_dir)
        rows = lib._seed_rows(dvert.shape[0], num_sources, seed)
    fields["gt"] = lib.gt_min_field(lvl_dir, rows)
    if df is not None:
        fields["ours"] = lib.ours_field(lvl_dir, df, rows)
    for m in methods:
        f = lib.baseline_min_field(lib.load_baseline(lvl_dir, m), rows)
        if f is not None:
            fields[m] = f
    return fields, rows, df


def signed_fields(fields):
    gt = fields["gt"]
    return {k: v - gt for k, v in fields.items() if k != "gt"}


def worst_ours_vertex(fields):
    if "ours" in fields:
        err = np.abs(fields["ours"] - fields["gt"])
        err[~np.isfinite(err)] = -1.0
        if err.max() > 0:
            return int(err.argmax())
    gt = np.where(np.isfinite(fields["gt"]), fields["gt"], -1.0)
    return int(gt.argmax())


# ─────────────────────────────────────────────────────────────────────────────
# Per-combo figures (items 6-7)
# ─────────────────────────────────────────────────────────────────────────────

def render_combo(renderer, shape, level_name, lvl_dir, csv_path, methods,
                 out_dir, isolines, num_sources, seed, force):
    out_v = out_dir / shape / level_name / "value.png"
    out_s = out_dir / shape / level_name / "signed.png"
    if out_v.exists() and out_s.exists() and not force:
        return "cached"
    out_v.parent.mkdir(parents=True, exist_ok=True)

    fields, rows, _ = build_fields(lvl_dir, csv_path, methods, num_sources, seed)
    V, F = lib.load_mesh(lvl_dir)
    W, H = renderer.width, renderer.height
    pose = default_pose(V, aspect=renderer.aspect)
    zpose = zoom_pose(V, F, worst_ours_vertex(fields))
    tol = _vis_tol(lib.mean_edge_length(lvl_dir), V)

    # ── value (GT + all methods, shared scale, isolines, zoom row) ──
    allv = np.concatenate([f[np.isfinite(f)] for f in fields.values()])
    vmin, vmax = 0.0, float(allv.max()) if allv.size else 1.0
    iso_vals = np.linspace(vmin, vmax, isolines + 2)[1:-1] \
        if isolines > 0 and vmax > vmin else []
    names = list(fields)
    n = len(names)

    panels = []                                  # per name: imgs + iso overlays
    for name in names:
        rgba = colorize(fields[name], vmin, vmax, "viridis")
        img_f, dep_f = renderer.render(V, F, rgba, pose)
        img_z, dep_z = renderer.render(V, F, rgba, zpose)
        segs = iso_segments(V, F, fields[name], iso_vals)
        uv_f = project_segments(segs, pose, W, H, dep_f, tol)
        uv_z = project_segments(segs, zpose, W, H, dep_z, tol)
        panels.append({"img_f": img_f, "uv_f": uv_f,
                       "img_z": img_z, "uv_z": uv_z})
    bb0 = union_bbox([content_bbox(p["img_f"]) for p in panels])
    bb1 = union_bbox([content_bbox(p["img_z"]) for p in panels])
    ar0 = max((bb0[3] - bb0[2]) / max(bb0[1] - bb0[0], 1), 1e-3)
    ar1 = max((bb1[3] - bb1[2]) / max(bb1[1] - bb1[0], 1), 1e-3)

    fig = plt.figure(figsize=(PANEL_IN * n,
                              PANEL_IN / ar0 + PANEL_IN / ar1 + 0.55),
                     dpi=FIG_DPI)
    gs = fig.add_gridspec(2, n, height_ratios=[1.0 / ar0, 1.0 / ar1],
                          wspace=0.015, hspace=0.03)
    axes = np.array([[fig.add_subplot(gs[i, j]) for j in range(n)]
                     for i in range(2)])
    for j, (name, p) in enumerate(zip(names, panels)):
        show_panel(axes[0, j], p["img_f"], bb0, p["uv_f"])
        axes[0, j].set_title(lib.METHOD_LABELS.get(name, name), fontsize=10)
        show_panel(axes[1, j], p["img_z"], bb1, p["uv_z"])
    axes[1, 0].set_title("zoom @ worst-Ours-error region", fontsize=8, loc="left")
    fig.suptitle(f"{shape} / {level_name} — geodesic distance "
                 f"(min over {len(rows)} sources)", fontsize=11)
    sm = cm.ScalarMappable(cmap="viridis", norm=Normalize(vmin, vmax))
    fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.02, pad=0.008,
                 label="geodesic distance")
    fig.savefig(out_v, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    # ── signed (methods only, coolwarm ±max, no lines, no zoom) ──
    sf = signed_fields(fields)
    if sf:
        alls = np.concatenate([f[np.isfinite(f)] for f in sf.values()])
        smax = float(np.abs(alls).max()) if alls.size else 1.0
        smax = smax if smax > 0 else 1.0
        names = list(sf)
        imgs = []
        for name in names:
            rgba = colorize(sf[name], -smax, smax, "coolwarm")
            img, _ = renderer.render(V, F, rgba, pose)
            imgs.append(img)
        bb = union_bbox([content_bbox(im) for im in imgs])
        ar = max((bb[3] - bb[2]) / max(bb[1] - bb[0], 1), 1e-3)
        fig = plt.figure(figsize=(PANEL_IN * len(names),
                                  PANEL_IN / ar + 0.45), dpi=FIG_DPI)
        gs = fig.add_gridspec(1, len(names), wspace=0.015)
        axes = np.array([fig.add_subplot(gs[0, j]) for j in range(len(names))])
        for j, (name, img) in enumerate(zip(names, imgs)):
            show_panel(axes[j], img, bb)
            axes[j].set_title(lib.METHOD_LABELS.get(name, name), fontsize=10)
        fig.suptitle(f"{shape} / {level_name} — signed error (pred − GT)",
                     fontsize=11)
        sm = cm.ScalarMappable(cmap="coolwarm",
                               norm=TwoSlopeNorm(vmin=-smax, vcenter=0, vmax=smax))
        fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.025, pad=0.008,
                     label="signed error")
        fig.savefig(out_s, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
    return "rendered"


# ─────────────────────────────────────────────────────────────────────────────
# Grid figures (items 8-9)
# ─────────────────────────────────────────────────────────────────────────────

def render_grids(renderer, eval_tree, mesh_root, grid_shapes, grid_level,
                 methods, out_root, isolines, num_sources, seed):
    cols = []
    for shape in grid_shapes:
        levels = lib.discover_dataset_levels(mesh_root, shape)
        lvl_name = next((n for n in levels if lib.parse_level(n)[0] == grid_level),
                        None)
        if lvl_name is None:
            print(f"  grid: {shape} has no level {grid_level} — column skipped")
            continue
        lvl_dir = levels[lvl_name]
        csv_path = eval_tree.get(shape, {}).get(lvl_name)
        try:
            fields, _, _ = build_fields(lvl_dir, csv_path, methods,
                                        num_sources, seed)
        except lib.SourceResolveError as e:
            print(f"  grid: {shape}: {e} — column skipped")
            continue
        V, F = lib.load_mesh(lvl_dir)
        cols.append({"shape": shape, "V": V, "F": F, "fields": fields,
                     "pose": default_pose(V, aspect=renderer.aspect),
                     "tol": _vis_tol(lib.mean_edge_length(lvl_dir), V)})
    if not cols:
        print("  grid: nothing to render")
        return

    row_names = ["gt", "ours"] + [m for m in methods
                                  if any(m in c["fields"] for c in cols)]
    W, H = renderer.width, renderer.height

    def _grid(fname, rows_used, cmap, iso, signed):
        nr, nc = len(rows_used), len(cols)
        # render everything first; crop each column to its union content bbox
        col_panels = []
        for c in cols:
            flds = signed_fields(c["fields"]) if signed else c["fields"]
            fin = np.concatenate([f[np.isfinite(f)] for f in flds.values()]) \
                if flds else np.array([1.0])
            if signed:
                lim = float(np.abs(fin).max()) or 1.0
                vmin, vmax = -lim, lim
            else:
                vmin, vmax = 0.0, float(fin.max()) or 1.0
            iso_vals = np.linspace(vmin, vmax, iso + 2)[1:-1] \
                if iso > 0 and vmax > vmin else []
            panels = {}
            for rname in rows_used:
                f = flds.get(rname)
                if f is None:
                    continue
                rgba = colorize(f, vmin, vmax, cmap)
                img, dep = renderer.render(c["V"], c["F"], rgba, c["pose"])
                uv = project_segments(
                    iso_segments(c["V"], c["F"], f, iso_vals),
                    c["pose"], W, H, dep, c["tol"]) if len(iso_vals) else None
                panels[rname] = (img, uv)
            bbox = union_bbox([content_bbox(im) for im, _ in panels.values()]) \
                if panels else (0, H, 0, W)
            ar = max((bbox[3] - bbox[2]) / max(bbox[1] - bbox[0], 1), 1e-3)
            col_panels.append({"panels": panels, "bbox": bbox, "ar": ar})

        row_h = 2.9
        ratios = [cp["ar"] for cp in col_panels]
        fig = plt.figure(figsize=(row_h * sum(ratios) * 1.01,
                                  row_h * nr + 0.35), dpi=FIG_DPI)
        gs = fig.add_gridspec(nr, nc, width_ratios=ratios,
                              wspace=0.01, hspace=0.01)   # no separator lines
        for j, cp in enumerate(col_panels):
            for i, rname in enumerate(rows_used):
                ax = fig.add_subplot(gs[i, j])
                ax.set_axis_off()
                entry = cp["panels"].get(rname)
                if entry is None:
                    ax.text(0.5, 0.5, "missing", ha="center", va="center",
                            fontsize=9, color="0.45", transform=ax.transAxes)
                else:
                    show_panel(ax, entry[0], cp["bbox"], entry[1])
                if i == 0:
                    ax.set_title(cols[j]["shape"], fontsize=11)
                if j == 0:
                    ax.text(-0.05, 0.5, lib.METHOD_LABELS.get(rname, rname),
                            transform=ax.transAxes, rotation=90,
                            va="center", ha="center", fontsize=11)
        path = out_root / fname
        fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
        print(f"  wrote {path}")

    _grid(f"grid_value_level{grid_level}.png", row_names, "viridis",
          isolines, signed=False)
    _grid(f"grid_signed_level{grid_level}.png",
          [r for r in row_names if r != "gt"], "coolwarm", 0, signed=True)


# ─────────────────────────────────────────────────────────────────────────────

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--mesh_root", default=str(lib.DEFAULT_MESH_ROOT))
    ap.add_argument("--methods", default="vtp,fmm,heat")
    ap.add_argument("--shapes", default="all",
                    help="'all' (every shape in the eval) or comma-separated")
    ap.add_argument("--levels", default="all", help="'all' or e.g. '3,5-7'")
    ap.add_argument("--mode", choices=["both", "per_combo", "grids"],
                    default="both")
    ap.add_argument("--grid_level", type=int, default=3)
    ap.add_argument("--grid_shapes",
                    default="cat0,centaur1,horse0,david0,dog0")
    ap.add_argument("--isolines", type=int, default=40)
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=1300)
    ap.add_argument("--num_sources", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    methods = lib.parse_methods_arg(a.methods) if a.methods.strip() else []
    eval_tree = lib.discover_eval(a.eval_dir)
    out_root = Path(a.eval_dir) / "report_mesh"
    heat_dir = out_root / "heatmaps"
    renderer = SurfaceRenderer(a.width, a.height)

    try:
        if a.mode in ("both", "per_combo"):
            shapes = sorted(eval_tree) if a.shapes == "all" else \
                [s.strip() for s in a.shapes.split(",") if s.strip()]
            want = None if a.levels == "all" else set(lib.parse_levels_arg(a.levels))
            n_done = n_cache = n_fail = 0
            for shape in shapes:
                for level_name, csv_path in eval_tree.get(shape, {}).items():
                    if want and lib.parse_level(level_name)[0] not in want:
                        continue
                    lvl_dir = Path(a.mesh_root) / shape / level_name
                    if not lvl_dir.is_dir():
                        continue
                    try:
                        st = render_combo(renderer, shape, level_name, lvl_dir,
                                          csv_path, methods, heat_dir,
                                          a.isolines, a.num_sources, a.seed,
                                          a.force)
                        n_done += st == "rendered"
                        n_cache += st == "cached"
                        if st == "rendered":
                            print(f"  {shape}/{level_name}: rendered", flush=True)
                    except Exception:
                        n_fail += 1
                        print(f"  {shape}/{level_name}: FAILED\n"
                              f"{traceback.format_exc(limit=3)}")
            print(f"per-combo: rendered={n_done} cached={n_cache} failed={n_fail}")

        if a.mode in ("both", "grids"):
            grid_shapes = [s.strip() for s in a.grid_shapes.split(",") if s.strip()]
            render_grids(renderer, eval_tree, a.mesh_root, grid_shapes,
                         a.grid_level, methods, out_root, a.isolines,
                         a.num_sources, a.seed)
    finally:
        renderer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
