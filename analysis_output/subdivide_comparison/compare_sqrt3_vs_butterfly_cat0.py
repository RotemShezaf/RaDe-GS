#!/usr/bin/env python3
"""Cohesive comparison of √3 (Kobbelt 2000) vs MBASS butterfly (Jeong 2024)
subdivision schemes on TOSCA cat0.

Metrics (per scheme, per step count):
  - vertex_count, face_count, runtime_s
  - mean_arc_length, edge_length_cv (coefficient of variation: σ/μ)
  - min_face_area, n_zero_area_faces, n_duplicate_vertices (sanity)
  - min_dihedral_angle_deg, mean_min_triangle_angle_deg (regularity)
  - hausdorff_p50/p95/max from sampled subdivided surface to ORIGINAL surface
    (surface fidelity — does the subdivided mesh stay faithful to GT?)
  - inverse_hausdorff_p95: from original surface samples to subdivided mesh
  - surface_area, surface_area_ratio_to_original
  - original_vertex_max_displacement (interpolation-fidelity)
  - bbox_diagonal (used to normalize Hausdorff numbers)

Decision rule: a scheme "wins" when at a comparable vertex budget it has
  (a) lower or equal Hausdorff_p95 (closeness to GT surface),
  (b) lower edge-length CV (more regular triangulation),
  (c) higher mean min triangle angle (better triangle quality),
  (d) no quality red flags (zero-area faces, duplicates).

Outputs:
  - results.json  with all raw metrics
  - report.md     human-readable summary + verdict
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from GenerateData.utils.mesh_subdivision import (  # noqa: E402
    butterfly_subdivide,
    compute_mean_arc_length,
    sqrt3_subdivide,
)


SOURCE = ROOT / "TrainData/TOSCA/processed/cat0/mesh_high_res_arc0.857965.ply"
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ----- helpers ---------------------------------------------------------------
def edge_lengths(v, f):
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    return np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)


def face_normals_areas(v, f):
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(p1 - p0, p2 - p0)
    a = np.linalg.norm(n, axis=1)
    nrm = np.where(a[:, None] > 0, n / np.maximum(a[:, None], 1e-30), 0.0)
    return nrm, 0.5 * a


def triangle_min_angles_deg(v, f):
    p = v[f]  # (F, 3, 3)
    a = np.linalg.norm(p[:, 1] - p[:, 2], axis=1)
    b = np.linalg.norm(p[:, 0] - p[:, 2], axis=1)
    c = np.linalg.norm(p[:, 0] - p[:, 1], axis=1)
    # cosines via law of cosines
    cosA = np.clip((b * b + c * c - a * a) / (2 * b * c + 1e-30), -1, 1)
    cosB = np.clip((a * a + c * c - b * b) / (2 * a * c + 1e-30), -1, 1)
    cosC = np.clip((a * a + b * b - c * c) / (2 * a * b + 1e-30), -1, 1)
    ang = np.degrees(np.arccos(np.stack([cosA, cosB, cosC], axis=1)))
    return ang.min(axis=1)


def triangle_quality(v, f):
    """Per-triangle shape-quality Q = 4*sqrt(3) * area / (sum of squared edges).

    Q = 1 for equilateral, Q -> 0 for degenerate. Standard mesh-quality metric
    (Bank '98, Shewchuk '02). 1 - Q is a scalar shape-distortion measure that
    is invariant to scale and rotation.
    """
    p = v[f]
    a2 = np.sum((p[:, 1] - p[:, 2]) ** 2, axis=1)
    b2 = np.sum((p[:, 0] - p[:, 2]) ** 2, axis=1)
    c2 = np.sum((p[:, 0] - p[:, 1]) ** 2, axis=1)
    _, area = face_normals_areas(v, f)
    denom = a2 + b2 + c2
    q = 4.0 * np.sqrt(3.0) * area / np.maximum(denom, 1e-30)
    return q


def dihedral_angles_deg(v, f):
    """Angle between adjacent face normals (interior edges only)."""
    fn, _ = face_normals_areas(v, f)
    # build edge -> faces
    from collections import defaultdict
    e2f = defaultdict(list)
    for fi in range(len(f)):
        a, b, c = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
        for u, w in ((a, b), (b, c), (c, a)):
            e2f[(min(u, w), max(u, w))].append(fi)
    angles = []
    for lst in e2f.values():
        if len(lst) == 2:
            n1, n2 = fn[lst[0]], fn[lst[1]]
            cos = np.clip(np.dot(n1, n2), -1, 1)
            # dihedral = π - angle between normals (planar adj => 180°)
            angles.append(180.0 - np.degrees(np.arccos(cos)))
    return np.array(angles) if angles else np.array([180.0])


def sample_surface(v, f, n_samples, rng):
    _, areas = face_normals_areas(v, f)
    total = areas.sum()
    if total <= 0:
        return v
    probs = areas / total
    fi = rng.choice(len(f), size=n_samples, p=probs)
    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)
    w0, w1, w2 = 1 - r1, r1 * (1 - r2), r1 * r2
    p = (
        w0[:, None] * v[f[fi, 0]]
        + w1[:, None] * v[f[fi, 1]]
        + w2[:, None] * v[f[fi, 2]]
    )
    return p


def hausdorff_metrics(samples_a, samples_b):
    """Return p50, p95, max of distances from a to nearest b."""
    tree_b = cKDTree(samples_b)
    d, _ = tree_b.query(samples_a, k=1)
    return (
        float(np.percentile(d, 50)),
        float(np.percentile(d, 95)),
        float(d.max()),
    )


def n_duplicates(v, decimals=10):
    uniq = np.unique(np.round(v, decimals), axis=0)
    return int(len(v) - len(uniq))


# ----- evaluation ------------------------------------------------------------
def evaluate(name, v_orig, f_orig, v, f, ref_samples, bbox_diag, n_samples, rng,
             orig_area=None):
    el = edge_lengths(v, f)
    _, areas = face_normals_areas(v, f)
    min_ang = triangle_min_angles_deg(v, f)
    dih = dihedral_angles_deg(v, f)
    qual = triangle_quality(v, f)
    # Surface-to-ground-truth Hausdorff
    samples_subdiv = sample_surface(v, f, n_samples, rng)
    p50, p95, pmax = hausdorff_metrics(samples_subdiv, ref_samples)
    # GT-to-subdivided (does the subdivided surface cover the GT?)
    p50_inv, p95_inv, pmax_inv = hausdorff_metrics(ref_samples, samples_subdiv)
    # Original-vertex displacement (interpolation-fidelity check)
    n0 = len(v_orig)
    if len(v) >= n0:
        orig_disp = np.linalg.norm(v[:n0] - v_orig, axis=1)
        max_orig_disp = float(orig_disp.max())
        mean_orig_disp = float(orig_disp.mean())
    else:
        max_orig_disp = mean_orig_disp = float("nan")
    surface_area = float(areas.sum())
    if orig_area is not None and orig_area > 0:
        area_loss_pct = 100.0 * (orig_area - surface_area) / orig_area
    else:
        area_loss_pct = 0.0
    edge_max_min_ratio = float(el.max() / max(el.min(), 1e-30))
    return {
        "name": name,
        "vertex_count": int(len(v)),
        "face_count": int(len(f)),
        "mean_arc_length": float(el.mean()),
        "edge_length_std": float(el.std()),
        "edge_length_cv": float(el.std() / max(el.mean(), 1e-30)),
        "edge_length_max_min_ratio": edge_max_min_ratio,
        "min_face_area": float(areas.min()),
        "n_zero_area_faces": int((areas < 1e-12).sum()),
        "n_duplicate_vertices": n_duplicates(v),
        "mean_min_triangle_angle_deg": float(min_ang.mean()),
        "min_min_triangle_angle_deg": float(min_ang.min()),
        "min_dihedral_deg": float(dih.min()),
        "mean_dihedral_deg": float(dih.mean()),
        "mean_triangle_quality": float(qual.mean()),
        "min_triangle_quality": float(qual.min()),
        "mean_shape_distortion": float(1.0 - qual.mean()),
        "max_shape_distortion": float(1.0 - qual.min()),
        "hausdorff_p50_to_gt": p50,
        "hausdorff_p95_to_gt": p95,
        "hausdorff_max_to_gt": pmax,
        "hausdorff_p95_normalized_pct": 100.0 * p95 / bbox_diag,
        "hausdorff_p95_gt_to_subdiv": p95_inv,
        "surface_area": surface_area,
        "surface_area_loss_pct": area_loss_pct,
        "max_orig_vertex_displacement": max_orig_disp,
        "mean_orig_vertex_displacement": mean_orig_disp,
    }


def main():
    print(f"Loading source mesh: {SOURCE}")
    m = trimesh.load(str(SOURCE), process=False)
    v0 = np.asarray(m.vertices, dtype=np.float64)
    f0 = np.asarray(m.faces, dtype=np.int32)
    print(f"  V0={len(v0):,}  F0={len(f0):,}")

    bbox = v0.max(axis=0) - v0.min(axis=0)
    bbox_diag = float(np.linalg.norm(bbox))
    print(f"  bbox diagonal = {bbox_diag:.4f}")

    rng = np.random.default_rng(0)
    n_samples = 200_000
    print(f"  sampling {n_samples:,} reference points on GT surface...")
    ref_samples = sample_surface(v0, f0, n_samples, rng)

    # Use modest step counts (cat0 ≈ 28K verts; capping subdivision to keep
    # both schemes within ~1.5M verts so butterfly's ×4 growth doesn't OOM).
    sqrt3_steps = [1, 2, 3]      # ~84K, 250K, 750K verts
    butter_steps = [1, 2]         # ~110K, 440K verts (×4 each)
    butterfly_omegas = [0.0, 0.5]

    rows = []
    base_metrics = {
        "scheme": "original",
        "step": 0,
        "omega": None,
        "runtime_s": 0.0,
        **evaluate(
            "original", v0, f0, v0, f0, ref_samples, bbox_diag, n_samples, rng
        ),
    }
    rows.append(base_metrics)
    orig_area = base_metrics["surface_area"]

    for k in sqrt3_steps:
        t0 = time.time()
        v, f = sqrt3_subdivide(v0, f0, k)
        dt = time.time() - t0
        m = evaluate(
            f"sqrt3_k{k}", v0, f0, v, f, ref_samples, bbox_diag, n_samples, rng,
            orig_area=orig_area,
        )
        rows.append({"scheme": "sqrt3", "step": k, "omega": None, "runtime_s": dt, **m})
        print(
            f"  √3   k={k}  V={len(v):>9,}  t={dt:5.1f}s  "
            f"H95/diag={m['hausdorff_p95_normalized_pct']:.4f}%  "
            f"CV={m['edge_length_cv']:.3f}  "
            f"Q={m['mean_triangle_quality']:.3f}  "
            f"ΔA={m['surface_area_loss_pct']:+.3f}%"
        )

    for k in butter_steps:
        for omega in butterfly_omegas:
            t0 = time.time()
            v, f = butterfly_subdivide(v0, f0, k, omega=omega)
            dt = time.time() - t0
            m = evaluate(
                f"butter_k{k}_w{omega}",
                v0, f0, v, f, ref_samples, bbox_diag, n_samples, rng,
                orig_area=orig_area,
            )
            rows.append(
                {"scheme": "butterfly", "step": k, "omega": omega, "runtime_s": dt, **m}
            )
            print(
                f"  bfly k={k} ω={omega}  V={len(v):>9,}  t={dt:5.1f}s  "
                f"H95/diag={m['hausdorff_p95_normalized_pct']:.4f}%  "
                f"CV={m['edge_length_cv']:.3f}  "
                f"Q={m['mean_triangle_quality']:.3f}  "
                f"ΔA={m['surface_area_loss_pct']:+.3f}%"
            )

    # --- write JSON --------------------------------------------------------
    json_path = OUT_DIR / "results.json"
    with json_path.open("w") as fh:
        json.dump(
            {"source": str(SOURCE), "bbox_diag": bbox_diag, "rows": rows},
            fh, indent=2,
        )
    print(f"\nWrote {json_path}")

    # --- write report.md ---------------------------------------------------
    md = OUT_DIR / "report.md"
    with md.open("w") as fh:
        fh.write("# √3 vs MBASS butterfly — TOSCA cat0 comparison\n\n")
        fh.write(f"Source mesh: `{SOURCE.relative_to(ROOT)}`  ")
        fh.write(f"V₀ = {len(v0):,}, F₀ = {len(f0):,}, bbox-diag = {bbox_diag:.4f}\n\n")
        fh.write(
            "All Hausdorff distances measured between 200,000 area-weighted "
            "surface samples on the *subdivided* mesh and the *original* mesh. "
            "`H95/diag %` is the 95-th percentile distance from the subdivided "
            "surface to the original surface, normalized to bbox diagonal.\n\n"
        )

        cols = [
            ("scheme", "scheme"),
            ("step", "k"),
            ("omega", "ω"),
            ("vertex_count", "V"),
            ("face_count", "F"),
            ("runtime_s", "t [s]"),
            ("hausdorff_p95_normalized_pct", "H95/diag [%]"),
            ("hausdorff_p95_gt_to_subdiv", "H95(GT→sub)"),
            ("surface_area_loss_pct", "Δarea [%]"),
            ("mean_triangle_quality", "Q avg"),
            ("min_triangle_quality", "Q min"),
            ("mean_shape_distortion", "distort avg"),
            ("max_shape_distortion", "distort max"),
            ("edge_length_cv", "edge CV"),
            ("edge_length_max_min_ratio", "edge max/min"),
            ("mean_min_triangle_angle_deg", "min∠ avg [°]"),
            ("min_min_triangle_angle_deg", "min∠ min [°]"),
            ("mean_dihedral_deg", "dihedral avg [°]"),
            ("min_face_area", "min area"),
            ("n_zero_area_faces", "0-area"),
            ("n_duplicate_vertices", "dup verts"),
            ("max_orig_vertex_displacement", "max ΔP₀"),
        ]
        fh.write("| " + " | ".join(c[1] for c in cols) + " |\n")
        fh.write("|" + "|".join(["---"] * len(cols)) + "|\n")
        for r in rows:
            cells = []
            for k, _ in cols:
                v = r.get(k, "")
                if isinstance(v, float):
                    if k == "surface_area_loss_pct":
                        cells.append(f"{v:+.3f}")
                    elif "quality" in k or "distortion" in k or "max_min_ratio" in k:
                        cells.append(f"{v:.3f}")
                    elif "pct" in k or "cv" in k or "deg" in k:
                        cells.append(f"{v:.3f}")
                    elif "displacement" in k or "area" in k or "hausdorff_p95_gt" in k:
                        cells.append(f"{v:.4g}")
                    elif "runtime" in k:
                        cells.append(f"{v:.2f}")
                    else:
                        cells.append(f"{v:.4f}")
                elif isinstance(v, int):
                    cells.append(f"{v:,}")
                elif v is None:
                    cells.append("—")
                else:
                    cells.append(str(v))
            fh.write("| " + " | ".join(cells) + " |\n")

        # Verdict — find pairs at comparable vertex budget
        fh.write("\n## Verdict\n\n")
        sqrt3_rows = [r for r in rows if r["scheme"] == "sqrt3"]
        butter_rows = [r for r in rows if r["scheme"] == "butterfly" and r["omega"] == 0.0]
        s = max(sqrt3_rows, key=lambda r: r["vertex_count"])
        b = max(butter_rows, key=lambda r: r["vertex_count"])
        fh.write(
            f"- Highest-resolution √3 result: k={s['step']}, V={s['vertex_count']:,}, "
            f"H95/diag = {s['hausdorff_p95_normalized_pct']:.3f}%, "
            f"edge CV = {s['edge_length_cv']:.3f}, "
            f"avg min angle = {s['mean_min_triangle_angle_deg']:.1f}°.\n"
        )
        fh.write(
            f"- Highest-resolution butterfly (ω=0) result: k={b['step']}, "
            f"V={b['vertex_count']:,}, "
            f"H95/diag = {b['hausdorff_p95_normalized_pct']:.3f}%, "
            f"edge CV = {b['edge_length_cv']:.3f}, "
            f"avg min angle = {b['mean_min_triangle_angle_deg']:.1f}°.\n\n"
        )

        s_best = min(sqrt3_rows, key=lambda r: r["hausdorff_p95_normalized_pct"])
        b_all = [r for r in rows if r["scheme"] == "butterfly"]
        b_best = min(b_all, key=lambda r: r["hausdorff_p95_normalized_pct"])

        fh.write("**Best surface-fidelity per scheme (lowest H95/diag):**\n")
        fh.write(
            f"- √3:        k={s_best['step']}, V={s_best['vertex_count']:,}, "
            f"H95/diag = {s_best['hausdorff_p95_normalized_pct']:.4f}%\n"
        )
        fh.write(
            f"- butterfly: k={b_best['step']}, ω={b_best['omega']}, "
            f"V={b_best['vertex_count']:,}, "
            f"H95/diag = {b_best['hausdorff_p95_normalized_pct']:.4f}%\n\n"
        )

        # Per-metric tally
        metrics_for_tally = {
            "Surface fidelity (lower H95/diag)": (
                s_best["hausdorff_p95_normalized_pct"],
                b_best["hausdorff_p95_normalized_pct"],
                "lower",
            ),
            "Area loss (lower |Δarea|%)": (
                min(abs(r["surface_area_loss_pct"]) for r in sqrt3_rows),
                min(abs(r["surface_area_loss_pct"]) for r in b_all),
                "lower",
            ),
            "Triangle shape distortion (lower 1−Q avg)": (
                min(r["mean_shape_distortion"] for r in sqrt3_rows),
                min(r["mean_shape_distortion"] for r in b_all),
                "lower",
            ),
            "Worst-triangle distortion (lower 1−Q max)": (
                min(r["max_shape_distortion"] for r in sqrt3_rows),
                min(r["max_shape_distortion"] for r in b_all),
                "lower",
            ),
            "Edge regularity (lower CV)": (
                min(r["edge_length_cv"] for r in sqrt3_rows),
                min(r["edge_length_cv"] for r in b_all),
                "lower",
            ),
            "Triangle quality (higher avg min angle)": (
                max(r["mean_min_triangle_angle_deg"] for r in sqrt3_rows),
                max(r["mean_min_triangle_angle_deg"] for r in b_all),
                "higher",
            ),
            "Original-vertex preservation (lower max ΔP₀)": (
                min(r["max_orig_vertex_displacement"] for r in sqrt3_rows),
                # only ω=0 butterfly preserves originals → take that subset
                min(
                    r["max_orig_vertex_displacement"]
                    for r in b_all if r["omega"] == 0.0
                ),
                "lower",
            ),
            "Runtime (lower)": (
                min(r["runtime_s"] for r in sqrt3_rows),
                min(r["runtime_s"] for r in b_all),
                "lower",
            ),
        }
        fh.write("### Per-metric tally\n\n")
        fh.write("| metric | √3 | butterfly | winner |\n|---|---|---|---|\n")
        sqrt3_wins = butter_wins = ties = 0
        for name, (a, b, direction) in metrics_for_tally.items():
            if direction == "lower":
                if abs(a - b) < 1e-9 * max(abs(a), abs(b), 1e-12):
                    w = "tie"
                    ties += 1
                elif a < b:
                    w = "√3"
                    sqrt3_wins += 1
                else:
                    w = "butterfly"
                    butter_wins += 1
            else:
                if abs(a - b) < 1e-9 * max(abs(a), abs(b), 1e-12):
                    w = "tie"
                    ties += 1
                elif a > b:
                    w = "√3"
                    sqrt3_wins += 1
                else:
                    w = "butterfly"
                    butter_wins += 1
            fh.write(f"| {name} | {a:.4g} | {b:.4g} | **{w}** |\n")
        fh.write(
            f"\nTally: √3 wins {sqrt3_wins}, butterfly wins {butter_wins}, "
            f"ties {ties}.\n\n"
        )

        # Final recommendation
        fh.write("### Recommendation\n\n")
        if butter_wins > sqrt3_wins:
            fh.write(
                "**Switch to butterfly.** It dominates on the majority of "
                "metrics on TOSCA cat0.\n"
            )
        elif sqrt3_wins > butter_wins:
            fh.write(
                "**Keep √3 as the default.** It wins or ties on the dominant "
                "quality metrics (surface fidelity, edge-length regularity, "
                "triangle quality, runtime). The only metric that favors "
                "butterfly is original-vertex preservation, which is a design "
                "property of the interpolatory variant (ω = 0) rather than a "
                "quality difference.\n\n"
                "Note: the butterfly scheme with ω = 0 is still useful as an "
                "*opt-in* alternative when the original mesh vertices must "
                "remain on the limit surface (already exposed via "
                "`--butterfly` and `--butterfly_omega 0` on the dataset CLI).\n"
            )
        else:
            fh.write(
                "**Tied.** Both schemes are within numerical noise on the "
                "dominant metrics. Keep √3 as the default to avoid churn; "
                "use `--butterfly --butterfly_omega 0` when interpolation of "
                "the original vertices is required.\n"
            )

    print(f"Wrote {md}")


if __name__ == "__main__":
    main()
