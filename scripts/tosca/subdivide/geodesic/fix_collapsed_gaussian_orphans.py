#!/usr/bin/env python
"""
Retroactively fix existing Track-A data: Gaussian vertices that were deleted
during sliver collapse should have been preserved as orphan vertices (isolated,
no face connections) rather than silently merged into the union-find winner.

For each sweep that has a .bak_pre_collapse_20260523_045752 backup:
  1. Find Gaussian vertices whose old vertex was deleted in the collapse
  2. Append those positions as orphan vertices to geodesic_mesh_data.npz
  3. Update gaussian_vertex_indices to point to the new orphan vertex ids
  4. Extend all mesh_batch_cache/*.npz distances arrays with the orphan columns
     (using the geodesic distances from the pre-collapse .bak files)
  5. Rewrite geodesic_mesh.ply from the updated vertex array

Usage:
    python scripts/tosca/subdivide/geodesic/fix_collapsed_gaussian_orphans.py
    python scripts/tosca/subdivide/geodesic/fix_collapsed_gaussian_orphans.py --dry_run
    python scripts/tosca/subdivide/geodesic/fix_collapsed_gaussian_orphans.py --shapes cat0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree

MARKER_FILE = "orphan_fix_v1_applied.json"
SHAPES_LIST = Path("DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt")


def find_bak_suffix(mesh_dir: Path) -> str | None:
    candidates = sorted(mesh_dir.glob("geodesic_mesh_data.npz.bak_pre_collapse_*"))
    if not candidates:
        return None
    return candidates[0].name[len("geodesic_mesh_data.npz"):]


def load_sweep_paths(shapes_filter: list[str] | None) -> list[Path]:
    paths = []
    for line in SHAPES_LIST.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = Path(line)
        if shapes_filter is not None:
            parts = p.parts
            shape_name = None
            for i, part in enumerate(parts):
                if part == "ncc_3d_texture" and i + 1 < len(parts):
                    shape_name = parts[i + 1]
                    break
            if shape_name not in shapes_filter:
                continue
        paths.append(p)
    return paths


def write_ply(path: Path, vertices: np.ndarray):
    """Write vertices-only binary little-endian PLY."""
    n = len(vertices)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(vertices.astype(np.float32).tobytes())


def process_sweep(sweep: Path, dry_run: bool) -> dict:
    parts = sweep.parts
    label = "/".join(p for p in parts if p not in ("TrainData", "TOSCA", "SyntheticColmapData",
                                                     "ncc_3d_texture", "high_res_subdivide_butterfly_3",
                                                     "high_res_subdivide_butterfly_4", "light_0"))
    print(f"\n{'='*60}")
    print(f"  Sweep: {label}")

    mesh_dir = sweep / "geodesic_distance" / "embedded_mesh"
    new_mesh_path = mesh_dir / "geodesic_mesh_data.npz"
    ply_path = mesh_dir / "geodesic_mesh.ply"

    bak_suffix = find_bak_suffix(mesh_dir)
    if bak_suffix is None:
        print(f"  SKIP — no bak mesh in {mesh_dir}")
        return {"sweep": label, "status": "skipped_no_bak"}
    old_mesh_path = Path(str(new_mesh_path) + bak_suffix)
    print(f"  BAK suffix: {bak_suffix}")

    marker_path = mesh_dir / MARKER_FILE
    if marker_path.exists():
        with open(marker_path) as f:
            marker = json.load(f)
        print(f"  SKIP — already fixed (V_ext={marker.get('V_new_ext')}, marker: {marker_path.name})")
        return {"sweep": label, "status": "skipped_already_fixed", **marker}

    # --- Load meshes
    print(f"  Loading old mesh ...")
    with np.load(old_mesh_path, allow_pickle=False) as z:
        old_V = z["vertices"]
        old_gvi = z["gaussian_vertex_indices"].astype(np.int64)

    print(f"  Loading new mesh ...")
    with np.load(new_mesh_path, allow_pickle=False) as z:
        new_V = z["vertices"]
        new_F = z["faces"]
        new_gvi = z["gaussian_vertex_indices"].astype(np.int64)
        new_main_mask = z["main_component_vertex_mask"]

    V_old = old_V.shape[0]
    V_new = new_V.shape[0]
    print(f"  V_old={V_old:,}  V_new={V_new:,}")

    # --- Build KDT: old → new_to_old
    print(f"  Building KDTree on old_V ...")
    kdt_old = KDTree(old_V)
    snap_dists, new_to_old = kdt_old.query(new_V, workers=-1)
    max_snap = float(snap_dists.max())
    if max_snap > 1e-6:
        print(f"  ERROR — new vertices not exact subset of old (max_dist={max_snap:.2e})")
        return {"sweep": label, "status": "error_vertex_mismatch"}
    new_to_old = new_to_old.astype(np.int64)
    surviving_old_set = set(new_to_old.tolist())

    # --- Find deleted Gaussian vertices
    gauss_del_mask = ~np.isin(old_gvi, list(surviving_old_set))
    n_deleted = int(gauss_del_mask.sum())
    print(f"  Gaussians with deleted old vertex: {n_deleted}")

    if n_deleted == 0:
        # Check for wrong assignments among surviving Gaussians
        kdt_new = KDTree(new_V)
        _, expected_new_gvi = kdt_new.query(old_V[old_gvi], workers=-1)
        n_wrong = int((expected_new_gvi != new_gvi).sum())
        if n_wrong == 0:
            print(f"  OK — no orphan fix needed")
            return {"sweep": label, "status": "ok_no_fix_needed", "n_orphans": 0}
        print(f"  {n_wrong} surviving Gaussians have wrong new_gvi — fixing")
        if not dry_run:
            np.savez(new_mesh_path,
                     vertices=new_V, faces=new_F,
                     gaussian_vertex_indices=expected_new_gvi.astype(np.int64),
                     main_component_vertex_mask=new_main_mask)
        return {"sweep": label, "status": "ok_gvi_fix_only", "n_orphans": 0, "n_wrong_gvi": n_wrong}

    # --- Build orphan vertex set: unique deleted Gaussian old vertices
    del_old_verts, inv_del = np.unique(old_gvi[gauss_del_mask], return_inverse=True)
    orphan_pos = old_V[del_old_verts]        # (N_orphan, 3)
    n_orphan = len(del_old_verts)
    print(f"  Unique orphan vertices to add: {n_orphan}")

    # New vertex indices for orphans: [V_new, V_new+1, ..., V_new+N_orphan-1]
    V_new_ext = V_new + n_orphan

    # --- Build extended vertex arrays
    ext_V = np.concatenate([new_V, orphan_pos], axis=0)
    ext_main_mask = np.concatenate([new_main_mask, np.zeros(n_orphan, dtype=bool)])

    # Fix gaussian_vertex_indices:
    # - surviving Gaussians: use KDT(new_V) to get correct new index (fixes wrong assignments too)
    # - deleted Gaussians: orphan indices
    kdt_new = KDTree(new_V)
    _, kdt_new_gvi = kdt_new.query(old_V[old_gvi], workers=-1)
    ext_gvi = kdt_new_gvi.astype(np.int64)
    # Override deleted Gaussians with orphan ids
    orphan_new_ids = np.arange(V_new, V_new + n_orphan, dtype=np.int64)
    ext_gvi[gauss_del_mask] = orphan_new_ids[inv_del]

    n_gvi_changed = int((ext_gvi != new_gvi).sum())
    print(f"  gaussian_vertex_indices changes: {n_gvi_changed} ({n_deleted} orphan + {n_gvi_changed - n_deleted} wrong)")

    if dry_run:
        print(f"  DRY_RUN — would extend V to {V_new_ext:,}, update gvi, extend mesh_batch files")
        return {"sweep": label, "status": "dry_run", "n_orphans": n_orphan, "n_gvi_changed": n_gvi_changed}

    # --- Save updated geodesic_mesh_data.npz
    print(f"  Saving updated geodesic_mesh_data.npz (V={V_new_ext:,}) ...")
    np.savez(new_mesh_path,
             vertices=ext_V,
             faces=new_F,
             gaussian_vertex_indices=ext_gvi,
             main_component_vertex_mask=ext_main_mask)

    # --- Rewrite geodesic_mesh.ply from updated vertices
    print(f"  Rewriting geodesic_mesh.ply ({V_new_ext:,} vertices) ...")
    write_ply(ply_path, ext_V)

    # --- Extend mesh_batch_cache distances
    cache_dir = sweep / "geodesic_distance_mmp_debug" / "mesh_batch_cache"
    n_batch_extended = 0
    if cache_dir.exists():
        # Build orphan distance lookup from .bak files
        # del_old_verts[j] = old vertex index for orphan j → old_dist[:, del_old_verts[j]]
        npz_files = sorted(cache_dir.glob("mesh_batch_*.npz"))
        npz_files = [f for f in npz_files if "bak_pre_collapse" not in f.name]
        print(f"  Extending {len(npz_files)} mesh_batch files (adding {n_orphan} orphan columns) ...")

        # KDTree on new_V for translating source indices of files still in old space
        kdt_new = KDTree(new_V)

        for npz_file in npz_files:
            bak_file = Path(str(npz_file) + bak_suffix)

            with np.load(npz_file, allow_pickle=False) as z:
                cur_src = z["source_indices"]
                cur_dist = z["distances"]

            if cur_dist.shape[1] == V_new_ext:
                n_batch_extended += 1
                continue  # already correct

            if cur_dist.shape[1] == V_new:
                # Translated to new space; just append orphan columns.
                # Get orphan distances from .bak if available, else inf.
                if bak_file.exists():
                    with np.load(bak_file, allow_pickle=False) as z:
                        old_dist_bak = z["distances"]
                    orphan_dist = old_dist_bak[:, del_old_verts] if old_dist_bak.shape[1] == V_old \
                        else np.full((cur_dist.shape[0], n_orphan), np.inf)
                else:
                    orphan_dist = np.full((cur_dist.shape[0], n_orphan), np.inf)
                ext_dist = np.concatenate([cur_dist, orphan_dist], axis=1)
                np.savez(npz_file, source_indices=cur_src, distances=ext_dist)
                n_batch_extended += 1

            elif cur_dist.shape[1] == V_old:
                # Never translated (still in pre-collapse old space). Translate + extend.
                translated = cur_dist[:, new_to_old]            # (1, V_new)
                orphan_dist = cur_dist[:, del_old_verts]         # (1, n_orphan)
                ext_dist = np.concatenate([translated, orphan_dist], axis=1)
                assert ext_dist.shape == (1, V_new_ext)
                # Translate source index too
                old_src_v = int(np.atleast_1d(cur_src).astype(np.int64)[0])
                _, new_src_idx = kdt_new.query(old_V[old_src_v].reshape(1, 3))
                new_src = np.array([int(new_src_idx[0])], dtype=np.int64)
                np.savez(npz_file, source_indices=new_src, distances=ext_dist)
                n_batch_extended += 1

            else:
                print(f"  WARNING {npz_file.name}: unexpected dist shape {cur_dist.shape}")

    print(f"  Extended {n_batch_extended} mesh_batch files")
    result = {
        "sweep": label,
        "status": "ok",
        "n_orphans": n_orphan,
        "n_gvi_changed": n_gvi_changed,
        "V_old": V_old,
        "V_new": V_new,
        "V_new_ext": V_new_ext,
        "n_batch_extended": n_batch_extended,
    }
    with open(marker_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Wrote marker: {marker_path.name}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--shapes", nargs="+", default=None)
    args = parser.parse_args()

    if not SHAPES_LIST.exists():
        print(f"ERROR: shapes list not found: {SHAPES_LIST}", file=sys.stderr)
        sys.exit(1)

    sweeps = load_sweep_paths(args.shapes)
    print(f"Processing {len(sweeps)} sweeps" + (" (DRY RUN)" if args.dry_run else ""))

    results = []
    for sweep in sweeps:
        try:
            r = process_sweep(sweep, dry_run=args.dry_run)
        except Exception as e:
            import traceback
            print(f"  EXCEPTION: {e}")
            traceback.print_exc()
            r = {"sweep": str(sweep), "status": "exception", "error": str(e)}
        results.append(r)

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for r in results:
        s = r.get("status", "?")
        if s == "ok":
            print(f"  {r['sweep']:50s}  orphans={r['n_orphans']}  V_ext={r['V_new_ext']:,}  batches={r['n_batch_extended']}")
        elif s.startswith("ok"):
            print(f"  {r['sweep']:50s}  {s}")
        elif s == "skipped_no_bak":
            print(f"  {r['sweep']:50s}  (no bak — skipped)")
        else:
            print(f"  {r['sweep']:50s}  *** {s} ***")

    n_ok = sum(1 for r in results if r.get("status", "").startswith("ok") or r.get("status") == "dry_run")
    n_skip = sum(1 for r in results if r.get("status") == "skipped_no_bak")
    n_fail = len(results) - n_ok - n_skip
    print(f"\nTotal: {n_ok} ok, {n_skip} skipped, {n_fail} failed")
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
