"""Evaluate a single benchmark run: mesh quality, Gaussian distances, connected components.

Usage:
    python scripts/tosca/benchmark/evaluate_benchmark.py \
        --output_dir <gaussian_output_dir> \
        --gt_mesh <ground_truth_mesh.ply> \
        --iteration 30000

Produces a JSON report saved to <output_dir>/benchmark_report.json
"""

import argparse
import json
import re
import sys
import numpy as np
import trimesh
from pathlib import Path
from scipy.spatial import cKDTree
from plyfile import PlyData

# Ensure project root is in sys.path for imports
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from GenerateData.utils.mesh_subdivision import load_or_create_subdivided_mesh
from GenerateData.compute_gaussian_geodesic_distances_tosca import (
    detect_subdivide_steps_from_path,
    find_subdivided_gt_mesh,
)


def load_gaussian_centers(ply_path: Path) -> np.ndarray:
    """Load Gaussian centers (xyz) from a trained point_cloud.ply."""
    plydata = PlyData.read(str(ply_path))
    vertex = plydata['vertex']
    return np.stack([np.array(vertex['x']),
                     np.array(vertex['y']),
                     np.array(vertex['z'])], axis=-1)


def load_mesh(ply_path: Path):
    """Load mesh from a .ply file, return trimesh object."""
    mesh = trimesh.load(str(ply_path), process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(mesh.dump())
    return mesh


def dist_stats(distances: np.ndarray) -> dict:
    """Return statistics dict for a distance array."""
    return {
        "count": int(len(distances)),
        "mean": float(distances.mean()),
        "mean_squared": float((distances ** 2).mean()),
        "median": float(np.median(distances)),
        "std": float(distances.std()),
        "min": float(distances.min()),
        "max": float(distances.max()),
        "p90": float(np.percentile(distances, 90)),
        "p95": float(np.percentile(distances, 95)),
        "p99": float(np.percentile(distances, 99)),
    }


def count_connected_components(mesh) -> dict:
    """Count connected components of a trimesh mesh."""
    components = mesh.split(only_watertight=False)
    sizes = [len(c.vertices) for c in components]
    return {
        "num_components": len(components),
        "largest_component_vertices": int(max(sizes)) if sizes else 0,
        "smallest_component_vertices": int(min(sizes)) if sizes else 0,
        "component_sizes": sorted(sizes, reverse=True),
    }


def analyse_holes(mesh) -> dict:
    """Watertight / hole analysis on a reconstructed trimesh.

    A 'hole' is a closed loop of boundary edges (edges belonging to
    exactly one face). Returns the number of such loops, total boundary
    edge count, total boundary length, Euler number and watertight flag.
    """
    info = {
        "is_watertight": bool(mesh.is_watertight),
        "euler_number": int(mesh.euler_number),
        "num_boundary_edges": 0,
        "num_holes": 0,
        "total_boundary_length": 0.0,
        "hole_boundary_lengths": [],
    }
    try:
        # edges_unique with edges_unique_inverse counts -> edges that
        # appear in exactly one face are boundary edges.
        unique_edges = mesh.edges[trimesh.grouping.group_rows(
            mesh.edges_sorted, require_count=1)]
        info["num_boundary_edges"] = int(len(unique_edges))
        if len(unique_edges) == 0:
            return info
        # outline() returns a Path3D whose entities are the boundary loops.
        outline = mesh.outline()
        loops = list(outline.entities)
        lengths = []
        for ent in loops:
            try:
                lengths.append(float(ent.length(outline.vertices)))
            except Exception:
                lengths.append(0.0)
        info["num_holes"] = int(len(loops))
        info["total_boundary_length"] = float(sum(lengths))
        info["hole_boundary_lengths"] = sorted(lengths, reverse=True)
    except Exception as e:
        info["error"] = f"hole analysis failed: {e}"
    return info


def simplify_mesh_for_proximity(mesh, target_faces: int):
    """Decimate a trimesh to ~target_faces. Falls back to original on failure.

    Used to speed up trimesh.proximity.closest_point queries against the
    high-resolution GT mesh (chamfer/accuracy/completeness).
    """
    if target_faces <= 0 or len(mesh.faces) <= target_faces:
        return mesh, len(mesh.faces)
    # Try trimesh's quadric decimation first (uses fast_simplification if
    # installed). Fall back to open3d's quadric decimation.
    try:
        simplified = mesh.simplify_quadric_decimation(target_faces)
        if simplified is not None and len(simplified.faces) > 0:
            return simplified, len(simplified.faces)
    except Exception as e:
        print(f"  trimesh.simplify_quadric_decimation failed ({e}); trying open3d")
    try:
        import open3d as o3d
        o3d_mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(mesh.vertices)),
            o3d.utility.Vector3iVector(np.asarray(mesh.faces)),
        )
        o3d_simpl = o3d_mesh.simplify_quadric_decimation(int(target_faces))
        v = np.asarray(o3d_simpl.vertices)
        f = np.asarray(o3d_simpl.triangles)
        if len(f) == 0:
            return mesh, len(mesh.faces)
        simplified = trimesh.Trimesh(vertices=v, faces=f, process=False)
        return simplified, len(simplified.faces)
    except Exception as e:
        print(f"  WARN: GT mesh decimation to {target_faces} faces failed: {e}")
        return mesh, len(mesh.faces)


def extract_psnr(output_dir: Path, iteration: int) -> dict:
    """Extract PSNR from train.log at the given iteration."""
    train_log = output_dir / "train.log"
    result = {}
    if not train_log.exists():
        return result
    text = train_log.read_text()
    # Match: [ITER 30000] Evaluating test: L1 0.000790 PSNR 46.871
    pattern = rf'\[ITER {iteration}\] Evaluating test: L1 ([0-9.e+-]+) PSNR ([0-9.e+-]+)'
    m = re.search(pattern, text)
    if m:
        result["test_l1"] = float(m.group(1))
        result["test_psnr"] = float(m.group(2))
    pattern_train = rf'\[ITER {iteration}\] Evaluating train: L1 ([0-9.e+-]+) PSNR ([0-9.e+-]+)'
    m2 = re.search(pattern_train, text)
    if m2:
        result["train_l1"] = float(m2.group(1))
        result["train_psnr"] = float(m2.group(2))
    # Also try the final iteration if not found at given iteration
    if not result:
        # Find the last PSNR line
        for m in re.finditer(r'Evaluating test: L1 ([0-9.e+-]+) PSNR ([0-9.e+-]+)', text):
            result["test_l1"] = float(m.group(1))
            result["test_psnr"] = float(m.group(2))
        for m in re.finditer(r'Evaluating train: L1 ([0-9.e+-]+) PSNR ([0-9.e+-]+)', text):
            result["train_l1"] = float(m.group(1))
            result["train_psnr"] = float(m.group(2))
    return result


def evaluate(output_dir: str, gt_mesh_path: str, iteration: int, target_vertex_count: int = 0, num_subdivide_steps: int = 0, gt_simplify_faces: int = 200_000, recon_simplify_faces: int = 0) -> dict:
    """Run full benchmark evaluation and return report dict."""
    output_dir = Path(output_dir)
    recon_ply = output_dir / "recon.ply"
    gauss_ply = output_dir / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"

    report = {"iteration": iteration, "output_dir": str(output_dir)}

    # Extract PSNR from training log
    psnr_info = extract_psnr(output_dir, iteration)
    if psnr_info:
        report["psnr"] = psnr_info

    # Check files
    if not recon_ply.exists():
        report["error"] = f"Reconstructed mesh not found at {recon_ply}"
        return report
    if not gauss_ply.exists():
        report["error"] = f"Point cloud not found at {gauss_ply}"
        return report

    # Load data
    gaussians = load_gaussian_centers(gauss_ply)
    report["num_gaussians"] = int(len(gaussians))

    mesh = load_mesh(recon_ply)
    recon_verts = np.asarray(mesh.vertices)
    report["mesh_vertices"] = int(len(recon_verts))
    report["mesh_faces"] = int(len(mesh.faces))

    # Connected components of reconstructed mesh
    cc_info = count_connected_components(mesh)
    report["connected_components"] = cc_info

    # Watertight / hole analysis of reconstructed mesh
    report["holes"] = analyse_holes(mesh)

    # Bounding box diagonal
    mesh_bb = recon_verts.max(axis=0) - recon_verts.min(axis=0)
    mesh_diag = float(np.linalg.norm(mesh_bb))
    report["mesh_bbox_diagonal"] = mesh_diag

    # Gaussian -> nearest reconstructed mesh vertex
    tree_mesh_verts = cKDTree(recon_verts)
    g2mv_dists, _ = tree_mesh_verts.query(gaussians)
    report["gaussian_to_recon_mesh_vertex"] = dist_stats(g2mv_dists)

    # Optionally decimate reconstructed mesh for proximity queries
    mesh_prox, recon_prox_faces = simplify_mesh_for_proximity(mesh, recon_simplify_faces)
    report["recon_mesh_proximity_faces"] = int(recon_prox_faces)

    # Gaussian -> nearest reconstructed mesh surface point
    _, g2ms_dists, _ = trimesh.proximity.closest_point(mesh_prox, gaussians)
    report["gaussian_to_recon_mesh_surface"] = dist_stats(g2ms_dists)

    # Ground-truth mesh evaluation
    gt_path = Path(gt_mesh_path) if gt_mesh_path else None
    if gt_path and gt_path.exists():
        # Auto-detect √3 subdivision steps from output path. If the gaussian
        # output was generated by a subdivided dataset, prefer the matching
        # cached subdivided GT mesh sitting next to the original.
        auto_steps, auto_butterfly = detect_subdivide_steps_from_path(output_dir)
        if auto_steps > 0 and "_subdivide_" not in gt_path.name:
            # Try to derive (resolution, shape) from the GT mesh filename:
            #   mesh_<resolution>_arc<num>.ply  →  resolution = high_res / low_res
            res = "high_res" if "mesh_high_res" in gt_path.name else (
                "low_res" if "mesh_low_res" in gt_path.name else None
            )
            shape = gt_path.parent.name
            data_root = gt_path.parent.parent
            cached_subdivided = (
                find_subdivided_gt_mesh(data_root, shape, res, auto_steps,
                                        butterfly=auto_butterfly)
                if res is not None else None
            )
            kind = "butterfly" if auto_butterfly else "√3"
            if cached_subdivided is not None:
                print(
                    f"  Detected {kind} subdivide_steps={auto_steps} from output path. "
                    f"Using cached subdivided GT mesh: {cached_subdivided}"
                )
                gt_path = cached_subdivided
                report["gt_mesh_subdivision"] = {
                    "auto_detected_steps": int(auto_steps),
                    "auto_detected_butterfly": auto_butterfly,
                    "cached_path": str(cached_subdivided),
                    "source": "auto_path_detection",
                }

        # Optionally swap in the cached √3-subdivided GT mesh (manual override).
        if num_subdivide_steps and num_subdivide_steps > 0 and "_subdivide_" not in gt_path.name:
            v, f, steps, cached_path = load_or_create_subdivided_mesh(
                source_mesh_path=gt_path,
                cache_dir=gt_path.parent,
                num_subdivide_steps=num_subdivide_steps,
                downsample=False,
                verbose=True,
            )
            gt_mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
            report["gt_mesh_subdivision"] = {
                "num_subdivide_steps": int(num_subdivide_steps),
                "steps": int(steps),
                "cached_path": str(cached_path),
                "source": "manual_num_subdivide_steps",
            }
            gt_path = cached_path
        elif target_vertex_count and target_vertex_count > 0 and "_subdivide_" not in gt_path.name:
            v, f, steps, cached_path = load_or_create_subdivided_mesh(
                source_mesh_path=gt_path,
                cache_dir=gt_path.parent,
                target_vertex_count=target_vertex_count,
                downsample=True,
                verbose=True,
            )
            gt_mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
            report["gt_mesh_subdivision"] = {
                "target_vertex_count": int(target_vertex_count),
                "steps": int(steps),
                "cached_path": str(cached_path),
                "source": "manual_target_vertex_count",
            }
            gt_path = cached_path
        else:
            gt_mesh = load_mesh(gt_path)
        gt_verts = np.asarray(gt_mesh.vertices)
        gt_diag = float(np.linalg.norm(gt_verts.max(axis=0) - gt_verts.min(axis=0)))
        report["gt_mesh_path"] = str(gt_path)
        report["gt_vertices"] = int(len(gt_verts))
        report["gt_bbox_diagonal"] = gt_diag

        # Decimate GT mesh for proximity queries (chamfer is the bottleneck:
        # closest_point on the full subdivided GT can be very slow). The
        # simplified mesh is only used for distance queries; gt_verts above
        # is kept at full resolution for the completeness metric.
        gt_mesh_prox, prox_faces = simplify_mesh_for_proximity(gt_mesh, gt_simplify_faces)
        report["gt_mesh_proximity_faces"] = int(prox_faces)

        # Recon mesh -> GT surface (accuracy)
        _, recon2gt_dists, _ = trimesh.proximity.closest_point(gt_mesh_prox, recon_verts)
        report["recon_to_gt_accuracy"] = dist_stats(recon2gt_dists)

        # GT -> Recon surface (completeness) -- use the same (possibly simplified)
        # recon mesh used for other proximity queries.
        _, gt2recon_dists, _ = trimesh.proximity.closest_point(mesh_prox, gt_verts)
        report["gt_to_recon_completeness"] = dist_stats(gt2recon_dists)

        # Chamfer distance
        chamfer = float((recon2gt_dists.mean() + gt2recon_dists.mean()) / 2)
        report["chamfer_distance"] = chamfer
        report["chamfer_pct_bbox"] = round(chamfer / gt_diag * 100, 4) if gt_diag > 0 else 0

        # Gaussian point cloud -> GT mesh surface
        _, g2gt_dists, _ = trimesh.proximity.closest_point(gt_mesh_prox, gaussians)
        report["gaussian_to_gt_surface"] = dist_stats(g2gt_dists)

        # Gaussian -> closest reconstructed mesh vertex (then that vertex -> GT)
        # Use original full-res vertex tree so index into recon_verts is valid.
        _, g2mv_idx = tree_mesh_verts.query(gaussians)
        nearest_recon_verts = recon_verts[g2mv_idx]
        _, nrv2gt_dists, _ = trimesh.proximity.closest_point(gt_mesh_prox, nearest_recon_verts)
        report["gaussian_nearest_recon_vertex_to_gt"] = dist_stats(nrv2gt_dists)
    elif gt_path:
        report["gt_mesh_warning"] = f"GT mesh not found at {gt_path}"

    return report


def main():
    parser = argparse.ArgumentParser(description="Benchmark evaluation for a single run")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--gt_mesh", type=str, default=None)
    parser.add_argument("--iteration", type=int, default=45000)
    parser.add_argument(
        "--target_vertex_count", type=int, default=0,
        help="If > 0, swap the GT mesh for a √3-subdivided variant with at "
             "least this many vertices (downsampled back to the target). "
             "Cache file is reused/created next to --gt_mesh."
    )
    parser.add_argument(
        "--num_subdivide_steps", type=int, default=0,
        help="If > 0, swap the GT mesh for a √3-subdivided variant with "
             "exactly this many steps (no decimation). Mutually exclusive "
             "with --target_vertex_count. Cached as "
             "[original_name]_subdivide_[steps]_res_[arc].ply.",
    )
    parser.add_argument(
        "--gt_simplify_faces", type=int, default=700_000,
        help="Decimate the GT mesh to roughly this many faces before running "
             "trimesh.proximity.closest_point (chamfer / accuracy / Gauss\u2192GT). "
             "Set 0 to disable. The full-resolution GT vertices are still "
             "used for the completeness metric.",
    )
    parser.add_argument(
        "--recon_simplify_faces", type=int, default=500_000,
        help="Decimate the reconstructed mesh to roughly this many faces before "
             "running trimesh.proximity.closest_point queries "
             "(Gauss\u2192recon-surface and GT\u2192recon completeness). "
             "Set 0 to disable.",
    )
    args = parser.parse_args()

    report = evaluate(args.output_dir, args.gt_mesh, args.iteration, args.target_vertex_count, args.num_subdivide_steps, args.gt_simplify_faces, args.recon_simplify_faces)

    # Save report
    report_path = Path(args.output_dir) / "benchmark_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Report saved to {report_path}")

    # Print summary
    if "error" in report:
        print(f"ERROR: {report['error']}")
        return

    print(f"\n{'='*60}")
    print(f"Benchmark Report: {args.output_dir}")
    print(f"{'='*60}")
    print(f"  Gaussians:              {report['num_gaussians']}")
    print(f"  Mesh vertices/faces:    {report['mesh_vertices']}/{report['mesh_faces']}")
    print(f"  Connected components:   {report['connected_components']['num_components']}")
    if "holes" in report:
        h = report["holes"]
        wt = "yes" if h.get("is_watertight") else "no"
        print(f"  Watertight / holes:     {wt}, holes={h.get('num_holes', 0)}, "
              f"boundary_edges={h.get('num_boundary_edges', 0)}, "
              f"boundary_len={h.get('total_boundary_length', 0.0):.4f}")
    if "chamfer_distance" in report:
        print(f"  Chamfer distance:       {report['chamfer_distance']:.6f} ({report['chamfer_pct_bbox']:.3f}% bbox)")
        print(f"  Gauss->GT mean:         {report['gaussian_to_gt_surface']['mean']:.6f}")
        print(f"  Gauss->GT max:          {report['gaussian_to_gt_surface']['max']:.6f}")
        print(f"  Recon->GT accuracy:     {report['recon_to_gt_accuracy']['mean']:.6f}")
        print(f"  GT->Recon completeness: {report['gt_to_recon_completeness']['mean']:.6f}")
    if "psnr" in report:
        psnr = report["psnr"]
        if "test_psnr" in psnr:
            print(f"  Test PSNR:              {psnr['test_psnr']:.4f}")
        if "train_psnr" in psnr:
            print(f"  Train PSNR:             {psnr['train_psnr']:.4f}")


if __name__ == "__main__":
    main()
