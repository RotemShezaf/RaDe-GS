#!/usr/bin/env python3
"""check_cap_inference.py — does the inference pipeline accept an OPEN mesh, and does a
cap reproduce the full sphere away from its border?
(plans/plan_experiment_run_E1_E3_2026-12-17.md, risk "Cap border".)

Cuts a cap around the evaluation source of an existing full-sphere level, runs
run_eval_propagation.py on the cap (and, with --run_full, on the full sphere on the same
device, so both runs use the same arithmetic), and compares the predictions vertex by
vertex: largest difference inside the read-out radius and per ring from the border.

Run INSIDE an srun (no GPU needed); everything is written under --work_dir, which must be
on the shared file system (compute nodes do not see the login node's /tmp), and nothing
goes to the real result tree.

  python scripts/sphere_mesh/iso_log/plan/check_cap_inference.py \
      --level_dir TrainData/Sphere/mesh_multilevel_iso_log/sphere80/level_1_v6800 \
      --area_fraction 0.25 --run_full --work_dir TrainData/Sphere/_capcheck_tmp
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from GenerateData.sphere_mesh import create_sphere_cap as C  # noqa: E402

CFG = "models/configs/sphere/mesh_multilevel_iso_log/combined_sphere_iso_log_mm_80_k4_geo_ring4.yaml"
CKPT = "checkpoints/sphere/mesh_multilevel_iso_log/sphere_iso_log_mm_80_k4_geo_ring4/best_model.pth"
STORED = "geodesic_propagation/eval_propagation_debug/sphere/mesh_multilevel_iso_log/sphere_iso_log_mm_80_k4_geo_ring4/Sphere"


def sphere_norm_factor(level_dir: Path) -> float:
    """Stage-1 normalization factor of the mesh track for a level: the mean over the
    vertices of the per-vertex mean incident-edge length (input_builder.py)."""
    from GenerateData.utils.data_generation_utils import mean_edge_length_per_vertex
    V, F = C.load_ply(level_dir / "mesh.ply")
    return float(mean_edge_length_per_vertex(V, F).mean())


def run_eval(level_dir: Path, out_dir: Path, device: str, log: Path, extra=(),
             norm_factor: float = None, suffix: str = "") -> Path:
    head = ([sys.executable, "geodesic_propagation/run_eval_propagation.py"] if norm_factor is None else
            [sys.executable, "scripts/sphere_mesh/iso_log/plan/_eval_with_norm_factor.py", repr(norm_factor)])
    cmd = head + ["--train_config", CFG, "--model_path", CKPT, "--gaussian_dir", str(level_dir),
                  "--input_type", "mesh", "--ring", "4", "--seed_mode", "none",
                  "--output_dir", str(out_dir), "--device", device, "--skip_existing", *extra]
    if suffix:
        cmd += ["--out_suffix", suffix]
    t0 = time.time()
    with open(log, "a") as fh:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    hits = sorted(out_dir.glob(f"**/{level_dir.parent.name}/{level_dir.name}{suffix}/propagation_debug.npz"))
    hits = [h for h in hits if level_dir.parent.parent.name in h.parts]
    if rc != 0 or not hits:
        raise SystemExit(f"evaluation FAILED (rc={rc}) for {level_dir}; see {log}")
    print(f"  evaluated {level_dir.name} of {level_dir.parent.parent.name} on {device} "
          f"[{time.time() - t0:.0f}s] -> {hits[0]}", flush=True)
    return hits[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--level_dir", required=True, help="full-sphere level dir (repo-relative)")
    ap.add_argument("--area_fraction", type=float, default=1 / 16)
    ap.add_argument("--work_dir", required=True)
    ap.add_argument("--run_full", action="store_true",
                    help="also evaluate the full sphere on this device (same arithmetic as the cap run)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sphere_norm", action="store_true",
                    help="evaluate the cap with the Stage-1 normalization factor of the FULL sphere "
                         "(the pipeline takes the mean over the evaluated mesh, which differs for a cap)")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()

    src_dir = ROOT / a.level_dir
    work = (ROOT / a.work_dir).resolve()
    tag = a.tag or f"{src_dir.parent.parent.name}_{src_dir.parent.name}_{src_dir.name}_f{a.area_fraction:g}"
    shape = int(src_dir.parent.name[len("sphere"):])
    level = int(src_dir.name.split("_")[1])
    mesh_root = work / "meshes" / "Sphere" / f"capcheck_{tag}"
    (work / "logs").mkdir(parents=True, exist_ok=True)

    V, F, src, info, c2f, dv = C.build_cut(shape, a.area_fraction, src_dir.parent.parent, level, ROOT / STORED)
    cap_dir = mesh_root / src_dir.parent.name / f"level_1_v{len(V)}"
    C.save_cap_level(cap_dir, V, F, src, info, int(c2f[src]), c2f, dv)
    print(f"cap: V={len(V)} border={info['n_border_vertices']} R={info['R']:.4f} h_mean={info['h_mean']:.5f} "
          f"r_read={info['r_read']:.4f} n_read={info['n_read_vertices']} "
          f"min rings inside r_read={info['min_rings_inside_r_read']} gates={'PASS' if info['pass'] else info['gates']}",
          flush=True)

    f_sphere = sphere_norm_factor(src_dir)
    f_cap = sphere_norm_factor(cap_dir)
    print(f"normalization factor: sphere {f_sphere:.10f}  cap {f_cap:.10f}  (cap/sphere - 1 = {f_cap / f_sphere - 1:.3e})")
    if a.sphere_norm:
        print("cap evaluated with the SPHERE's normalization factor (diagnostic wrapper)")
        cap_res = run_eval(cap_dir, work / "eval", a.device, work / "logs" / f"{tag}_cap_spherenorm.log",
                           norm_factor=f_sphere, suffix="_spherenorm")
    else:
        cap_res = run_eval(cap_dir, work / "eval", a.device, work / "logs" / f"{tag}_cap.log")
    with np.load(cap_res) as r:
        p_cap, gt_cap, vis_cap = r["distances"].astype(np.float64), r["gt_dists"], r["visited_mask"]
        assert int(r["source_indices"][0]) == src, "cap evaluation used another source"

    refs = {}
    stored = ROOT / STORED / src_dir.parent.parent.name / src_dir.parent.name / src_dir.name / "propagation_debug.npz"
    if stored.exists():
        refs["stored full-sphere result (GPU run)"] = stored
    if a.run_full:
        refs[f"full sphere, same device ({a.device})"] = run_eval(
            src_dir, work / "eval", a.device, work / "logs" / f"{tag}_full.log")

    ring = C.rings_from_border(len(V), F, max_rings=40)
    inside = gt_cap <= info["r_read"]
    out = {"tag": tag, "cap_dir": str(cap_dir), "cap_evaluated_with_sphere_norm_factor": bool(a.sphere_norm),
           "norm_factor_sphere": f_sphere, "norm_factor_cap": f_cap, "cap_info": {k: info[k] for k in (
        "n_vertices", "n_border_vertices", "R", "h_mean", "h_max", "r_read", "n_read_vertices",
        "min_rings_inside_r_read")}, "all_visited_cap": bool(vis_cap.all()),
        "cap_mae_all": float(np.abs(p_cap - gt_cap).mean()),
        "cap_mae_inside_r_read": float(np.abs(p_cap - gt_cap)[inside].mean()), "comparisons": {}}
    print(f"cap run: all visited={vis_cap.all()}  MAE all={out['cap_mae_all']:.3e}  "
          f"MAE inside r_read={out['cap_mae_inside_r_read']:.3e}")
    for name, path in refs.items():
        with np.load(path) as r:
            assert int(r["source_indices"][0]) == int(c2f[src]), f"{name}: other source"
            p_full = r["distances"].astype(np.float64)[c2f]
            gt_full = np.asarray(r["gt_dists"])[c2f]
        gt_dev = float(np.abs(gt_full - gt_cap).max())
        assert gt_dev <= C.DVERT_TOL, f"reference distances differ between cap and sphere by {gt_dev:.2e}"
        diff = np.abs(p_cap - p_full)
        per_ring = {int(k): float(diff[ring == k].max()) for k in range(0, 16) if (ring == k).any()}
        first_exact = next((k for k in range(0, 41)
                            if (ring >= k).any() and diff[ring >= k].max() == 0.0), None)
        bins = np.linspace(0.0, float(info["r_read"]), 6)
        by_dist = {f"{lo:.3f}-{hi:.3f}": float(diff[(gt_cap > lo) & (gt_cap <= hi)].mean())
                   for lo, hi in zip(bins[:-1], bins[1:]) if ((gt_cap > lo) & (gt_cap <= hi)).any()}
        comp = {"result": str(path), "max_abs_diff_of_reference_distances": gt_dev,
                "mean_abs_diff_by_source_distance": by_dist,
                "max_abs_diff_all": float(diff.max()),
                "max_abs_diff_inside_r_read": float(diff[inside].max()),
                "n_differing_inside_r_read": int((diff[inside] > 0).sum()),
                "n_read": int(inside.sum()),
                "max_abs_diff_per_ring_from_border": per_ring,
                "rings_from_border_for_exact_equality": first_exact,
                "full_mae_inside_r_read": float(np.abs(p_full - gt_cap)[inside].mean()),
                "full_mae_on_cap_vertices": float(np.abs(p_full - gt_cap).mean())}
        out["comparisons"][name] = comp
        print(f"\nvs {name}:")
        print(f"  largest |difference| inside r_read: {comp['max_abs_diff_inside_r_read']:.3e} "
              f"({comp['n_differing_inside_r_read']} of {comp['n_read']} vertices differ)")
        print(f"  largest |difference| on the whole cap: {comp['max_abs_diff_all']:.3e}")
        print(f"  MAE inside r_read: cap {out['cap_mae_inside_r_read']:.6e}  sphere {comp['full_mae_inside_r_read']:.6e}")
        print("  largest |difference| by ring from the border: "
              + "  ".join(f"{k}:{v:.1e}" for k, v in per_ring.items()))
        print("  mean |difference| by distance from the source: "
              + "  ".join(f"{k}:{v:.1e}" for k, v in by_dist.items()))
        print(f"  identical from ring {first_exact} on")
    res = work / f"capcheck_{tag}{'_spherenorm' if a.sphere_norm else ''}.json"
    res.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwritten: {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
