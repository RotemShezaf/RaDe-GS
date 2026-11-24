"""Shared library for the geodesic-viz-report-mesh skill.

Covers: eval-tree discovery, CSV loading (both eval formats), eval-source
resolution (seed replication + data-driven fallback, always verified against
the CSV's gt_dist column), the per-source baseline cache in each level folder,
solver dispatch (VTP / FMM / gdist-MMP via the repo backends, heat via libigl),
and small helpers (animal naming, edge lengths, mesh loading).

Everything runs inside the `geo_splat` conda env with cwd anywhere; the RaDe-GS
repo root is resolved from $RADEGS_ROOT (default: /home/rotem.shezaf/RaDe-GS).
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import sys
import time
from pathlib import Path

# Preload the conda env's libstdc++ BEFORE anything else pulls in the system
# one: the hand-built vtp/fmm/gdist backends need CXXABI_1.3.15+, and the
# first library registered under the SONAME libstdc++.so.6 wins for the whole
# process. This must run before numpy/scipy/trimesh imports.
_libstdcpp = Path(sys.prefix) / "lib" / "libstdc++.so.6"
if _libstdcpp.exists():
    try:
        ctypes.CDLL(str(_libstdcpp), mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass

import numpy as np

REPO_ROOT = Path(os.environ.get("RADEGS_ROOT", "/home/rotem.shezaf/RaDe-GS"))
DEFAULT_MESH_ROOT = REPO_ROOT / "TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf"

LEVEL_RE = re.compile(r"^level_(\d+)_v(\d+)$")
CSV_NAMES = ("propagation_debug.csv", "model_vs_gt.csv")  # preference order

# canonical method keys; "ours" is always the eval CSV itself
BASELINE_METHODS = ("vtp", "fmm", "heat", "gdist")
METHOD_LABELS = {
    "ours": "Ours",
    "vtp": "VTP",
    "fmm": "FMM",
    "heat": "Heat",
    "gdist": "MMP (gdist)",
    "gt": "GT",
}


class SourceResolveError(RuntimeError):
    """Raised when the eval's selected source rows cannot be determined."""


# ─────────────────────────────────────────────────────────────────────────────
# Discovery
# ─────────────────────────────────────────────────────────────────────────────

def parse_level(name: str):
    """'level_3_v54400' -> (3, 54400) or None."""
    m = LEVEL_RE.match(name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def animal_of(shape: str) -> str:
    return re.sub(r"\d+$", "", shape)


def discover_eval(eval_dir, level_suffix: str = "") -> dict:
    """Scan an eval output tree for per-(shape, level) result CSVs.

    Returns {shape: {level_name: csv_path}}. Works for any nesting depth: a
    result CSV is recognized by its filename, its level by the parent dir
    matching level_<N>_v<count>, its shape by the level dir's parent name.
    When both CSV formats exist in one dir, propagation_debug.csv wins.

    `level_suffix` (2026-11-16, --extra_model): select result dirs named
    level_<N>_v<count><suffix> instead (e.g. "_nofloor", "_boost" — variants
    run_eval_propagation.py writes NEXT TO the plain result). The returned keys
    are always the bare level names. Default "" = the plain dirs only.
    """
    eval_dir = Path(eval_dir)
    found: dict = {}
    for csv_name in reversed(CSV_NAMES):  # reversed so preferred overwrites
        for csv_path in eval_dir.rglob(csv_name):
            lvl_dir = csv_path.parent
            lvl_name = lvl_dir.name
            if level_suffix:
                if not lvl_name.endswith(level_suffix):
                    continue
                lvl_name = lvl_name[:-len(level_suffix)]
            if parse_level(lvl_name) is None:
                continue
            shape = lvl_dir.parent.name
            found.setdefault(shape, {})[lvl_name] = csv_path
    return {s: dict(sorted(v.items(), key=lambda kv: parse_level(kv[0])[0]))
            for s, v in sorted(found.items())}


def discover_dataset_levels(mesh_root, shape: str) -> dict:
    """{level_name: level_dir} for one shape in the dataset root (level_0 included)."""
    shape_dir = Path(mesh_root) / shape
    out = {}
    if shape_dir.is_dir():
        for d in sorted(shape_dir.iterdir()):
            if d.is_dir() and parse_level(d.name) is not None:
                out[d.name] = d
    return dict(sorted(out.items(), key=lambda kv: parse_level(kv[0])[0]))


def dataset_shapes(mesh_root) -> list:
    root = Path(mesh_root)
    return sorted(d.name for d in root.iterdir()
                  if d.is_dir() and not d.name.startswith("_")
                  and discover_dataset_levels(root, d.name))


# ─────────────────────────────────────────────────────────────────────────────
# Eval CSV + GT loading
# ─────────────────────────────────────────────────────────────────────────────

def load_eval_csv(csv_path):
    """Load either eval format into a normalized DataFrame.

    Columns guaranteed: point_idx (int), gt_dist, pred_dist, abs_err, signed_err.
    model_vs_gt.csv has no signed_err -> computed as pred - gt.
    """
    import pandas as pd
    df = pd.read_csv(csv_path)
    need = {"point_idx", "gt_dist", "pred_dist"}
    if not need.issubset(df.columns):
        raise ValueError(f"{csv_path}: missing columns {need - set(df.columns)}")
    if "abs_err" not in df.columns:
        df["abs_err"] = (df["pred_dist"] - df["gt_dist"]).abs()
    if "signed_err" not in df.columns:
        df["signed_err"] = df["pred_dist"] - df["gt_dist"]
    df["point_idx"] = df["point_idx"].astype(np.int64)
    return df


def load_gt(level_dir):
    """Return (dvert float32 (S, V), source_vertex_indices int64 (S,))."""
    npz = np.load(Path(level_dir) / "gt_geodesic.npz")
    return npz["dvert"], npz["source_vertex_indices"].astype(np.int64)


def mean_edge_length(level_dir) -> float:
    """Mean undirected edge length of the level mesh.

    Prefers the cached 'avg_edge_length: X' line in the level's
    avg_edge_length.txt (written by the TOSCA / original sphere build
    pipelines). Tracks built WITHOUT that file (e.g. sphere_iso_log) fall back
    to computing the value from mesh.ply and caching it — otherwise every
    metrics row gets NaN and the graphs silently drop the whole dataset, since
    this number is the X axis of every convergence graph.
    """
    p = Path(level_dir) / "avg_edge_length.txt"
    try:
        for line in p.read_text().splitlines():
            if line.startswith("avg_edge_length:"):
                return float(line.split(":", 1)[1])
    except OSError:
        pass
    try:
        V, F = load_mesh(level_dir)
    except Exception:
        return float("nan")
    e = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]),
                          axis=1), axis=0)
    val = float(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1).mean())
    try:  # cache for every future report (best-effort)
        p.write_text(f"avg_edge_length: {val:.17g}\n"
                     "source: computed from mesh.ply by geodesic-viz-report-mesh\n")
    except OSError:
        pass
    return val


def load_mesh(level_dir):
    """Load mesh.ply preserving vertex order. Returns (V float64, F int64)."""
    import trimesh
    mesh = trimesh.load(str(Path(level_dir) / "mesh.ply"), process=False)
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    info = parse_level(Path(level_dir).name)
    if info is not None and len(V) != info[1]:
        raise ValueError(f"{level_dir}: mesh has {len(V)} verts, dirname says {info[1]}")
    return V, F


# ─────────────────────────────────────────────────────────────────────────────
# Source resolution
# ─────────────────────────────────────────────────────────────────────────────

def _seed_rows(n_pool: int, num_sources: int, seed: int) -> np.ndarray:
    np.random.seed(seed)
    return np.sort(np.random.choice(n_pool, min(num_sources, n_pool), replace=False))


def _verify_rows(rows, dvert, csv_df, rtol=1e-4, atol=1e-3) -> float:
    """Fraction of CSV points whose gt_dist equals the min-over-rows field."""
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size == 0:
        return 0.0
    field = dvert[rows].min(axis=0).astype(np.float64)
    pts = csv_df["point_idx"].to_numpy()
    gt = csv_df["gt_dist"].to_numpy(dtype=np.float64)
    ok = np.isclose(field[pts], gt, rtol=rtol, atol=atol)
    return float(ok.mean())


def resolve_source_rows(level_dir, csv_df, num_sources=4, seed=42,
                        min_match=0.999, verbose=False):
    """Determine which rows of the 64-source GT pool the eval used.

    Order: (1) seed replication (np.random.seed + choice, as in
    run_eval_propagation.py / evaluate_model_vs_gt.py); (2) data-driven
    fallback — the eval excludes its selected sources from the CSV, so the
    selected rows are exactly the pool rows whose source vertex is absent from
    point_idx; (3) brute-force num_sources 1..16 with the seed. Every
    candidate is verified: min-over-rows of dvert must reproduce the CSV
    gt_dist column. Returns (rows int64 array, how str).
    """
    dvert, src_verts = load_gt(level_dir)
    S = dvert.shape[0]

    rows = _seed_rows(S, num_sources, seed)
    frac = _verify_rows(rows, dvert, csv_df)
    if frac >= min_match:
        return rows, "seed"

    pts_set = set(csv_df["point_idx"].tolist())
    absent = np.array([r for r in range(S) if int(src_verts[r]) not in pts_set],
                      dtype=np.int64)
    if 0 < absent.size <= 32:
        frac_a = _verify_rows(absent, dvert, csv_df)
        if frac_a >= min_match:
            return absent, "absent"
    else:
        frac_a = 0.0

    for ns in range(1, 17):
        rows = _seed_rows(S, ns, seed)
        if _verify_rows(rows, dvert, csv_df) >= min_match:
            return rows, f"brute(ns={ns})"

    raise SourceResolveError(
        f"{level_dir}: cannot resolve eval sources "
        f"(seed match {frac:.4f}, absent match {frac_a:.4f}, "
        f"{len(pts_set)} csv pts, pool {S})")


# ─────────────────────────────────────────────────────────────────────────────
# Baseline cache (per-source, incremental)
# ─────────────────────────────────────────────────────────────────────────────

def baseline_npz_path(level_dir, method: str) -> Path:
    return Path(level_dir) / "geodesic_baselines" / f"{method}.npz"


def load_baseline(level_dir, method: str):
    """{'dists': (K,V) float32, 'source_rows': (K,), 'source_local_idx': (K,)} or None."""
    p = baseline_npz_path(level_dir, method)
    if not p.exists():
        return None
    npz = np.load(p)
    return {"dists": npz["dists"], "source_rows": npz["source_rows"].astype(np.int64),
            "source_local_idx": npz["source_local_idx"].astype(np.int64)}


def baseline_min_field(bl, rows):
    """Min-over-rows field for the requested pool rows; None if any row missing."""
    if bl is None:
        return None
    pos = {int(r): i for i, r in enumerate(bl["source_rows"])}
    idx = [pos.get(int(r)) for r in rows]
    if any(i is None for i in idx):
        return None
    return bl["dists"][idx].min(axis=0).astype(np.float64)


def save_baseline(level_dir, method: str, dists, source_rows, source_local_idx,
                  seconds_per_source=None):
    """Atomic write of the accumulated per-source cache + stats sidecar."""
    out = baseline_npz_path(level_dir, method)
    out.parent.mkdir(parents=True, exist_ok=True)
    order = np.argsort(np.asarray(source_rows))
    dists = np.asarray(dists, dtype=np.float32)[order]
    source_rows = np.asarray(source_rows, dtype=np.int64)[order]
    source_local_idx = np.asarray(source_local_idx, dtype=np.int64)[order]
    tmp = out.parent / f".{method}.tmp.npz"  # np.savez requires a .npz suffix
    np.savez_compressed(tmp, dists=dists, source_rows=source_rows,
                        source_local_idx=source_local_idx)
    os.replace(tmp, out)
    stats_p = out.parent / f"{method}_stats.json"
    stats = {}
    if stats_p.exists():
        try:
            stats = json.loads(stats_p.read_text())
        except (OSError, json.JSONDecodeError):
            stats = {}
    stats.update({
        "method": method,
        "level": Path(level_dir).name,
        "shape": Path(level_dir).parent.name,
        "n_vertices": int(dists.shape[1]),
        "cached_source_rows": [int(r) for r in source_rows],
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    if seconds_per_source:
        stats.setdefault("seconds_per_source", {}).update(
            {str(int(k)): round(float(v), 2) for k, v in seconds_per_source.items()})
    stats_p.write_text(json.dumps(stats, indent=2))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Solvers
# ─────────────────────────────────────────────────────────────────────────────

def _repo_import():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


def solve_method(method: str, V, F, src_local):
    """Geodesic distance from each source vertex to all vertices: (k, V) float64.

    vtp / fmm / gdist reuse the exact repo backends (same numerics as the GT
    pipeline and mesh_geodesic_lib.compute_geodesic). heat uses libigl's
    heat-geodesics (one factorization per mesh, one solve per source, so the
    per-source rows are cacheable and min-able exactly like the exact methods).
    """
    src = np.asarray(src_local, dtype=np.int64)
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    if method in ("vtp", "fmm", "gdist"):
        _repo_import()
        from distance.dist import (
            exact_geodesic_via_vtp_vertex_distance,
            geodesic_via_fmm_vertex_distance,
            exact_geodesic_via_gdist_vertex_distance,
        )
        fn = {"vtp": exact_geodesic_via_vtp_vertex_distance,
              "fmm": geodesic_via_fmm_vertex_distance,
              "gdist": exact_geodesic_via_gdist_vertex_distance}[method]
        D = np.asarray(fn(V, F, src, True), dtype=np.float64)
        if D.ndim == 1:
            D = D[None, :]
        return D
    if method == "heat":
        return _solve_heat(V, F, src)
    raise ValueError(f"Unknown method {method!r}")


def _solve_heat(V, F, src):
    import igl
    data = igl.HeatGeodesicsData()
    pre_ok = False
    for fdt in (np.int64, np.int32):
        try:
            igl.heat_geodesics_precompute(V, F.astype(fdt), data)
            pre_ok = True
            break
        except TypeError:
            continue
    if not pre_ok:
        raise RuntimeError("igl.heat_geodesics_precompute failed for int64/int32 faces")
    rows = []
    for s in src:
        solved = None
        for gdt in (np.int32, np.int64):
            try:
                solved = igl.heat_geodesics_solve(data, np.array([s], dtype=gdt))
                break
            except TypeError:
                continue
        if solved is None:
            raise RuntimeError("igl.heat_geodesics_solve failed for int32/int64 gamma")
        rows.append(np.asarray(solved, dtype=np.float64))
    return np.stack(rows, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# Full-vertex fields for rendering / metrics
# ─────────────────────────────────────────────────────────────────────────────

def gt_min_field(level_dir, rows):
    dvert, _ = load_gt(level_dir)
    return dvert[np.asarray(rows, dtype=np.int64)].min(axis=0).astype(np.float64)


def ours_field(level_dir, csv_df, rows):
    """Full-vertex predicted field: CSV preds, 0 at sources, NaN elsewhere."""
    dvert, src_verts = load_gt(level_dir)
    n = dvert.shape[1]
    arr = np.full(n, np.nan, dtype=np.float64)
    arr[csv_df["point_idx"].to_numpy()] = csv_df["pred_dist"].to_numpy(dtype=np.float64)
    arr[src_verts[np.asarray(rows, dtype=np.int64)]] = 0.0
    return arr


def metric_summary(err_abs):
    err_abs = np.asarray(err_abs, dtype=np.float64)
    finite = np.isfinite(err_abs)
    e = err_abs[finite]
    return {
        "mae": float(e.mean()) if e.size else float("nan"),
        "std_abs": float(e.std()) if e.size else float("nan"),
        "linf": float(e.max()) if e.size else float("nan"),
        "n_points": int(e.size),
        "n_nonfinite": int((~finite).sum()),
    }


def parse_levels_arg(spec: str):
    """'1-7' / '4,5,7' / '1-3,5' -> sorted list of ints (level 0 never allowed)."""
    out = set()
    for part in str(spec).replace(" ", ",").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    out.discard(0)  # level 0 is the GT reference — baselines never run there
    return sorted(out)


def parse_methods_arg(spec: str):
    ms = [m.strip().lower() for m in str(spec).replace(" ", ",").split(",") if m.strip()]
    bad = [m for m in ms if m not in BASELINE_METHODS]
    if bad:
        raise ValueError(f"Unknown methods {bad}; choose from {BASELINE_METHODS}")
    return ms


# ─────────────────────────────────────────────────────────────────────────────
# Extra learned methods (opt-in --extra_model, 2026-11-16)
# ─────────────────────────────────────────────────────────────────────────────
# Fixed-order color/marker slots for extra learned methods (assigned in the
# order the --extra_model flags were given; never cycled — more than
# len(EXTRA_STYLE_SLOTS) extras is an error: split into several reports).
# Checked against the Okabe-Ito method colors under simulated deutan/protan/
# tritan vision (OKLab dE >= 8 against every method color); markers are the
# secondary encoding. The 4th slot reuses the gdist orange and is refused when
# gdist is also plotted.
EXTRA_STYLE_SLOTS = [("#882255", "P"), ("#332288", "X"),
                     ("#56B4E9", "*"), ("#E69F00", "h")]
METHOD_LABELS_FILE = "method_labels.json"


def method_key(label: str) -> str:
    """'Huberman et al. (our reimpl.)' -> 'huberman_et_al_our_reimpl'."""
    key = re.sub(r"[^a-z0-9]+", "_", str(label).lower()).strip("_")
    if not key or key in ("ours", "gt") or key in BASELINE_METHODS:
        raise ValueError(f"extra model label {label!r} gives a reserved/empty key {key!r}")
    return key


def parse_extra_models(specs) -> list:
    """['LABEL=EVAL_DIR[@LEVEL_SUFFIX]', ...] -> [{key,label,eval_dir,suffix}]."""
    out, seen = [], set()
    for spec in specs or []:
        label, sep, rest = str(spec).partition("=")
        if not sep or not label.strip() or not rest.strip():
            raise ValueError(f"--extra_model must be LABEL=EVAL_DIR[@SUFFIX], got {spec!r}")
        path, _, suffix = rest.strip().partition("@")
        key = method_key(label.strip())
        if key in seen:
            raise ValueError(f"duplicate extra model {label!r}")
        seen.add(key)
        out.append({"key": key, "label": label.strip(),
                    "eval_dir": path, "suffix": suffix})
    return out


def load_method_labels(metrics_csv) -> list:
    """Register extra-method labels saved beside metrics.csv; return their keys
    in the saved (= flag) order. No sidecar => [] and nothing changes."""
    import json
    side = Path(metrics_csv).parent / METHOD_LABELS_FILE
    if not side.exists():
        return []
    labels = json.loads(side.read_text())
    METHOD_LABELS.update(labels)
    return list(labels)


def extra_methods_present(df, metrics_csv) -> list:
    """Extra learned-method keys that have rows in df, in sidecar order."""
    present = set(df["method"].unique())
    return [k for k in load_method_labels(metrics_csv) if k in present]
