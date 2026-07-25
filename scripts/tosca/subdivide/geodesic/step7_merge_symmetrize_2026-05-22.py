#!/usr/bin/env python3
"""Step 7 — merge per-source partial NPZs + apply MMP symmetrization.

For each shape/sweep, scan `<base>/<subdir>/gt_partial/sources_batch_*.npz`,
concatenate, dedup, sort, then ENFORCE:

    D[i, gj] := min(D[i, gj], D[j, gi])

for every (i, j) pair where source_gaussian_indices[i] == gaussian index of
source j (i.e. the source-source sub-block of D). MMP gives entries that are
already symmetric to ~6e-4 in 99.4% of pairs but the worst-case can exceed 200×
(see cat0/u17 [2,12] vs [12,2] in session memory). `min(D, D.T)` is the
geodesic-distance-consistent symmetrization (use shorter path of two MMP
estimates) and brings violations to machine precision on inspected pairs.

Output: `<base>/<subdir>/gt_geodesic.npz` (matches merge_partial_results
schema + adds 'symmetrization_applied=True').

Usage:
    python step7_merge_symmetrize_2026-05-22.py \\
        --shapes_file DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt \\
        --subdir geodesic_distance_mmp_debug \\
        --num_sources 32 \\
        [--shape_filter "cat0|sweep_u17,..."] [--dry_run]

After full completion, rename:
    mv <base>/geodesic_distance_mmp_debug <base>/geodesic_distance
(done separately, not by this script.)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/rotem.shezaf/RaDe-GS")
DATA_ROOT_SYN = ROOT / "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture"


def _resolve_base(shape: str, sweep: str) -> Path | None:
    for sub in ("high_res_subdivide_butterfly_3", "high_res_subdivide_butterfly_4"):
        b = DATA_ROOT_SYN / shape / sub / "light_0" / sweep
        if b.exists():
            return b
    return None


def _merge_shape(base: Path, subdir: str, num_sources_expected: int) -> dict:
    """Returns dict with status + stats. Side effect: writes gt_geodesic.npz."""
    partial_dir = base / subdir / "gt_partial"
    if not partial_dir.exists():
        return {"status": "no_partial_dir", "n_partials": 0}

    files = sorted(partial_dir.glob("sources_batch_*.npz"))
    if not files:
        return {"status": "no_files", "n_partials": 0}

    src_idx_list, src_pos_list, geo_list, src_g_list = [], [], [], []
    gauss_pos = None
    closest_mesh_idx = None
    closest_mesh_dist = None
    for pf in files:
        d = np.load(pf)
        if gauss_pos is None:
            gauss_pos = d["gaussian_positions"]
            closest_mesh_idx = d["closest_mesh_indices"]
            closest_mesh_dist = d["closest_mesh_distances"]
        elif not np.allclose(gauss_pos, d["gaussian_positions"]):
            return {"status": "gauss_pos_mismatch", "bad_file": pf.name}
        src_idx_list.append(d["source_indices"])
        src_pos_list.append(d["source_positions"])
        geo_list.append(d["geodesic_distances"])
        src_g_list.append(d["source_gaussian_indices"])

    src_idx = np.concatenate(src_idx_list, axis=0)
    src_pos = np.concatenate(src_pos_list, axis=0)
    geo = np.concatenate(geo_list, axis=0)          # [S, n_gauss]
    src_g = np.concatenate(src_g_list, axis=0)      # [S]

    # Dedup: keep last per source_gaussian_indices (later runs preferred).
    _, uniq_first = np.unique(src_g[::-1], return_index=True)
    keep = np.sort(len(src_g) - 1 - uniq_first)
    n_removed = len(src_g) - len(keep)
    src_idx = src_idx[keep]
    src_pos = src_pos[keep]
    geo = geo[keep]
    src_g = src_g[keep]

    # Sort by source_gaussian_indices (canonical order).
    order = np.argsort(src_g)
    src_idx = src_idx[order]
    src_pos = src_pos[order]
    geo = geo[order]
    src_g = src_g[order]

    n_sources = len(src_g)
    n_gauss = geo.shape[1]
    if n_sources != num_sources_expected:
        return {
            "status": f"have_{n_sources}_of_{num_sources_expected}",
            "n_partials": len(files),
            "n_sources": n_sources,
            "n_dedup_removed": n_removed,
        }

    # ── Symmetrization on source-source sub-block ─────────────────────
    # geo has shape [S, n_gauss]; the columns corresponding to OTHER sources'
    # gaussian indices give the source-source sub-block D_ss[S, S].
    # For each source i, geo[i, src_g[j]] == D(source_i, source_j).
    d_ss = geo[:, src_g]                # [S, S]; row=src_i, col=src_j
    d_ss_sym = np.minimum(d_ss, d_ss.T)

    # Diagnostics BEFORE write
    diff = np.abs(d_ss - d_ss.T)
    max_asym = float(diff.max())
    n_asym_big = int((diff > 1e-3).sum() // 2)  # unordered pairs

    # Write symmetric values back into geo
    geo_sym = geo.copy()
    for i_col, gj in enumerate(src_g):
        geo_sym[:, gj] = d_ss_sym[:, i_col]

    # Triangle-inequality check on D_ss_sym (informational)
    n_violations = 0
    if n_sources <= 64:
        for k in range(n_sources):
            via_k = d_ss_sym[:, k:k+1] + d_ss_sym[k:k+1, :]
            n_violations += int(((d_ss_sym - via_k) > 1e-3).sum())
        n_violations //= 2

    out_path = base / subdir / "gt_geodesic.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        gaussian_positions=gauss_pos,
        source_indices=src_idx,
        source_positions=src_pos,
        geodesic_distances=geo_sym,
        closest_mesh_indices=closest_mesh_idx,
        closest_mesh_distances=closest_mesh_dist,
        source_gaussian_indices=src_g,
        symmetrization_applied=np.array(True),
    )
    return {
        "status": "ok",
        "n_partials": len(files),
        "n_sources": n_sources,
        "n_gauss": n_gauss,
        "n_dedup_removed": n_removed,
        "max_asym_before": max_asym,
        "n_asym_pairs_gt_1e-3_before": n_asym_big,
        "n_triangle_violations_after": n_violations,
        "out_path": str(out_path),
        "out_mb": round(out_path.stat().st_size / 1024 / 1024, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes_file", type=str, default=str(
        ROOT / "DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"))
    ap.add_argument("--subdir", type=str, default="geodesic_distance_mmp_debug")
    ap.add_argument("--num_sources", type=int, default=32,
                    help="Expected number of unique sources after dedup.")
    ap.add_argument("--shape_filter", type=str, default="",
                    help='Comma-separated "shape|sweep" filters (e.g. "cat0|sweep_u17").')
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--report_json", type=str, default="")
    args = ap.parse_args()

    shapes_file = Path(args.shapes_file)
    lines = [l.strip() for l in shapes_file.read_text().splitlines()
             if l.strip() and not l.startswith("#")]
    targets: list[tuple[str, str]] = []
    for line in lines:
        # Each line is a full path: .../ncc_3d_texture/<shape>/<subdiv>/light_0/<sweep>
        p = Path(line)
        parts = p.parts
        if "ncc_3d_texture" in parts:
            i = parts.index("ncc_3d_texture")
            try:
                shape = parts[i + 1]
                sweep = parts[i + 4]   # skip subdiv + light_0
                targets.append((shape, sweep))
            except IndexError:
                print(f"  WARN: cannot parse {line}", file=sys.stderr)
        else:
            # Fallback: whitespace-separated "shape sweep"
            ws = line.split()
            if len(ws) >= 2:
                targets.append((ws[0], ws[1]))

    if args.shape_filter:
        wanted = set(s.strip() for s in args.shape_filter.split(","))
        targets = [(sh, sw) for sh, sw in targets if f"{sh}|{sw}" in wanted]

    report = {"shapes": []}
    n_ok = n_skip = n_err = 0
    for shape, sweep in targets:
        base = _resolve_base(shape, sweep)
        rec = {"shape": shape, "sweep": sweep}
        if base is None:
            rec.update(status="base_not_found")
            n_skip += 1
        elif args.dry_run:
            partial_dir = base / args.subdir / "gt_partial"
            n_part = len(list(partial_dir.glob("sources_batch_*.npz"))) if partial_dir.exists() else 0
            rec.update(status="dry_run", n_partials=n_part)
        else:
            stats = _merge_shape(base, args.subdir, args.num_sources)
            rec.update(stats)
            if stats.get("status") == "ok":
                n_ok += 1
            elif "have_" in stats.get("status", ""):
                n_skip += 1
            else:
                n_err += 1
        report["shapes"].append(rec)
        flag = (
            "OK " if rec.get("status") == "ok"
            else "DRY" if rec.get("status") == "dry_run"
            else "SKIP" if rec.get("status", "").startswith(("have_", "no_"))
            else "ERR"
        )
        extra = ""
        if rec.get("status") == "ok":
            extra = (f" sources={rec['n_sources']} dedup_rm={rec['n_dedup_removed']}"
                     f" max_asym={rec['max_asym_before']:.2e}"
                     f" tri_viol={rec['n_triangle_violations_after']}"
                     f" -> {rec['out_mb']} MB")
        elif rec.get("status", "").startswith("have_"):
            extra = f" ({rec['status']})"
        elif rec.get("status") == "dry_run":
            extra = f" n_partials={rec['n_partials']}"
        print(f"  {flag} {shape}/{sweep}{extra}")

    print(f"\nSummary: ok={n_ok} skip={n_skip} err={n_err}")
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(report, indent=2))
        print(f"Report: {args.report_json}")
    sys.exit(0 if n_err == 0 else 1)


if __name__ == "__main__":
    main()
