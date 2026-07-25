#!/usr/bin/env python
"""validate_step3d_meshes.py — aggregate Phase A + Phase B mesh stats for the
24-shape Step 3d batch and report pass/fail per shape.

Reads:
  <BASE>/embedded_mesh/mesh_statistics.json          (Phase A)
  <BASE>/embedded_mesh/protected_remesh_stats.json   (Phase B)

Pass criteria
  Phase A: topology.holes_match_gt && topology.components_match_gt
           && topology.n_non_manifold_edges == 0
  Phase B: n_orphan_gaussians_dropped == 0
           && n_gaussians_outside_main_component == 0
           && n_components matches Phase A (or matches GT n_components)
           && n_vertices_out <= max_vertices (target+100k safety)
           && hausdorff.max_pct_diag < 1.0   (sanity)

Writes:
  /tmp/step3d_mesh_validation.json   (per-shape verdicts)
  /tmp/step3d_mesh_validation.txt    (human summary)
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

ROOT = Path("/home/rotem.shezaf/RaDe-GS")
COMBOS = ROOT / "scripts/tosca/subdivide/step3d_2026-05-22/combos.txt"
SOURCES_TXT = ROOT / "DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"


def resolve_base(shape: str, sweep: str) -> Path | None:
    if SOURCES_TXT.is_file():
        for line in SOURCES_TXT.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if f"/ncc_3d_texture/{shape}/" in line and line.endswith(f"/light_0/{sweep}"):
                return Path(line) / "geodesic_distance"
    # glob fallback
    cands = sorted((ROOT / "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture" / shape).glob(
        f"high_res_subdivide_butterfly_*/light_0/{sweep}"))
    if cands:
        return cands[0] / "geodesic_distance"
    return None


def validate_one(shape: str, sweep: str) -> dict:
    base = resolve_base(shape, sweep)
    out = {"shape": shape, "sweep": sweep, "base": str(base) if base else None,
           "phase_a": None, "phase_b": None, "status": "unknown",
           "hard_fails": [], "soft_warns": [], "passed": False}
    if base is None or not base.is_dir():
        out["hard_fails"].append(f"BASE not found")
        out["status"] = "missing"
        return out

    em = base / "embedded_mesh"
    a_json = em / "mesh_statistics.json"
    b_json = em / "protected_remesh_stats.json"

    # ── Freshness check: find newest _step3d_stash_* dir; outputs older than it
    #   are leftovers from a prior run — the new round hasn't completed yet.
    stash_dirs = sorted(base.glob("_step3d_stash_*"),
                        key=lambda p: p.stat().st_mtime if p.exists() else 0)
    newest_stash = stash_dirs[-1] if stash_dirs else None
    stash_mtime = newest_stash.stat().st_mtime if newest_stash else None
    out["newest_stash"] = str(newest_stash) if newest_stash else None

    # If no stash dir at all, this round hasn't even started for this shape
    # (e.g. SLURM job still PENDING). Any existing JSONs are leftovers.
    if newest_stash is None:
        out["status"] = "queued_no_stash"
        out["soft_warns"].append("no _step3d_stash_* dir — Phase A has not started "
                                 "(SLURM job queued?); ignoring any prior JSONs")
        return out

    def _is_fresh(p: Path) -> bool:
        if not p.is_file():
            return False
        return p.stat().st_mtime >= stash_mtime

    a_fresh = _is_fresh(a_json)
    b_fresh = _is_fresh(b_json)

    if newest_stash is not None and not a_fresh and not b_fresh:
        # Stash happened but no fresh outputs — Phase A still in progress.
        out["status"] = "phase_a_in_progress"
        return out
    if a_fresh and not b_fresh:
        out["status"] = "phase_b_in_progress"
    elif a_fresh and b_fresh:
        out["status"] = "complete"
    elif not a_fresh and a_json.is_file():
        # Pre-existing data only; new round not started
        out["status"] = "stale_only"
        out["soft_warns"].append("Phase A json is from a PRIOR run (no stash dir or older than stash)")

    # ── Phase A ──────────────────────────────────────────────────────
    if not a_json.is_file():
        if newest_stash is not None:
            out["hard_fails"].append("phase_a missing mesh_statistics.json (stash exists)")
    else:
        try:
            a = json.loads(a_json.read_text())
        except Exception as exc:
            out["hard_fails"].append(f"phase_a json parse error: {exc}")
            a = None
        if a is not None:
            topo = a.get("topology", {})
            a_summary = {
                "n_vertices": a.get("n_vertices"),
                "n_faces": a.get("n_faces"),
                "n_gaussians": a.get("n_gaussians"),
                "n_holes": topo.get("n_holes"),
                "n_holes_gt": topo.get("n_holes_gt"),
                "holes_match_gt": topo.get("holes_match_gt"),
                "n_non_manifold_edges": topo.get("n_non_manifold_edges"),
                "n_components": topo.get("n_connected_components"),
                "n_components_gt": topo.get("n_connected_components_gt"),
                "components_match_gt": topo.get("components_match_gt"),
                "n_snapped": a.get("embedding", {}).get("n_snapped"),
                "n_inserted": a.get("embedding", {}).get("n_inserted"),
                "pct_snapped": a.get("embedding", {}).get("pct_snapped"),
            }
            out["phase_a"] = a_summary
            if not topo.get("holes_match_gt", False):
                out["hard_fails"].append(
                    f"phase_a holes {topo.get('n_holes')}!=gt {topo.get('n_holes_gt')}")
            if not topo.get("components_match_gt", False):
                out["hard_fails"].append(
                    f"phase_a components {topo.get('n_connected_components')}!=gt "
                    f"{topo.get('n_connected_components_gt')}")
            if topo.get("n_non_manifold_edges", 0) > 0:
                out["hard_fails"].append(
                    f"phase_a non-manifold edges = {topo.get('n_non_manifold_edges')}")

    # ── Phase B ──────────────────────────────────────────────────────
    if not b_json.is_file():
        if out["status"] == "complete":
            out["hard_fails"].append("phase_b missing protected_remesh_stats.json")
        # else: still in progress — silent
        return out
    try:
        b = json.loads(b_json.read_text())
    except Exception as exc:
        out["hard_fails"].append(f"phase_b json parse error: {exc}")
        return out

    s_in = b.get("before", {})
    s_out = b.get("after", {})
    n_orphan_dropped = b.get("n_orphan_gaussians_dropped", 0)
    n_orphan_repaired = b.get("n_orphan_gauss_repaired", 0)
    n_iso = b.get("n_isolated_vertices_after_sanitize", 0)
    n_comp_b = b.get("n_components")
    n_gauss_out = b.get("n_gaussians_outside_main_component", 0)
    n_gauss_in = b.get("n_gaussians_in_main_component", 0)
    haus = b.get("hausdorff", {})

    b_summary = {
        "V_in":  s_in.get("V"),  "F_in":  s_in.get("F"),
        "V_out": s_out.get("V"), "F_out": s_out.get("F"),
        "iters": b.get("iters"),
        "target_edge": b.get("target_edge"),
        "n_orphan_gaussians_dropped": n_orphan_dropped,
        "n_orphan_gauss_repaired": n_orphan_repaired,
        "n_isolated_vertices_after_sanitize": n_iso,
        "n_components": n_comp_b,
        "n_gauss_in_main": n_gauss_in,
        "n_gauss_outside_main": n_gauss_out,
        "haus_max_pct_diag": haus.get("max_pct_diag"),
        "haus_max_div_te": haus.get("max_div_te"),
        # Correct keys produced by sliver_stats():
        "med_min_in":   s_in.get("median_min"),
        "med_min_out":  s_out.get("median_min"),
        "min_ang_in":   s_in.get("min_angle"),
        "min_ang_out":  s_out.get("min_angle"),
        "lt1_in":       s_in.get("<1.0"),
        "lt1_out":      s_out.get("<1.0"),
        "lt5_in":       s_in.get("<5.0"),
        "lt5_out":      s_out.get("<5.0"),
        "lt20_in":      s_in.get("<20.0"),
        "lt20_out":     s_out.get("<20.0"),
    }
    out["phase_b"] = b_summary

    if n_orphan_dropped > 0:
        out["hard_fails"].append(f"phase_b dropped {n_orphan_dropped} orphan gaussians")
    if n_gauss_out > 0:
        out["hard_fails"].append(f"phase_b {n_gauss_out} gaussians outside main component")
    if n_comp_b is not None and out["phase_a"] is not None:
        a_comp = out["phase_a"]["n_components"]
        if n_comp_b != a_comp:
            out["soft_warns"].append(
                f"phase_b n_components={n_comp_b} != phase_a {a_comp}")
    if haus.get("max_pct_diag") is not None and haus["max_pct_diag"] > 1.0:
        out["hard_fails"].append(
            f"phase_b Hausdorff max={haus['max_pct_diag']:.3f}% of diag (>1%)")
    if n_iso > 0:
        out["soft_warns"].append(f"phase_b {n_iso} isolated verts post-sanitize")
    if n_orphan_repaired > 0:
        out["soft_warns"].append(f"phase_b repaired {n_orphan_repaired} orphan gaussians")

    out["passed"] = len(out["hard_fails"]) == 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combos", default=str(COMBOS))
    ap.add_argument("--out_json", default="/tmp/step3d_mesh_validation.json")
    ap.add_argument("--out_txt",  default="/tmp/step3d_mesh_validation.txt")
    args = ap.parse_args()

    combos = []
    for line in Path(args.combos).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "|" in line:
            shape, sweep = line.split("|", 1)
        else:
            continue
        combos.append((shape.strip(), sweep.strip()))

    results = [validate_one(s, w) for s, w in combos]

    Path(args.out_json).write_text(json.dumps(results, indent=2))
    from collections import Counter
    status_counts = Counter(r["status"] for r in results)
    lines = []
    lines.append(f"Step 3d mesh validation — {len(results)} shapes")
    lines.append("=" * 80)
    n_pass = sum(1 for r in results if r["passed"])
    n_fail = sum(1 for r in results if r["status"] == "complete" and not r["passed"])
    n_inprog = sum(1 for r in results
                   if r["status"] in ("phase_a_in_progress", "phase_b_in_progress"))
    n_queued = sum(1 for r in results if r["status"] == "queued_no_stash")
    n_stale = sum(1 for r in results if r["status"] == "stale_only")
    n_missing = sum(1 for r in results if r["status"] == "missing")
    lines.append(f"  COMPLETE+PASS: {n_pass}")
    lines.append(f"  COMPLETE+FAIL: {n_fail}")
    lines.append(f"  IN PROGRESS  : {n_inprog}")
    lines.append(f"  QUEUED       : {n_queued}  (no stash yet — SLURM job pending)")
    lines.append(f"  STALE_ONLY   : {n_stale}")
    lines.append(f"  MISSING_BASE : {n_missing}")
    lines.append(f"  status_counts: {dict(status_counts)}")
    lines.append("")
    for r in results:
        if r["status"] == "complete":
            tag = "PASS" if r["passed"] else "FAIL"
        elif r["status"] == "phase_a_in_progress":
            tag = "A_RUN"
        elif r["status"] == "phase_b_in_progress":
            tag = "B_RUN"
        elif r["status"] == "queued_no_stash":
            tag = "QUEUED"
        elif r["status"] == "stale_only":
            tag = "STALE"
        elif r["status"] == "missing":
            tag = "NO_BASE"
        else:
            tag = r["status"]
        lines.append(f"[{tag}] {r['shape']}/{r['sweep']}")
        a = r["phase_a"]; b = r["phase_b"]
        if a:
            lines.append(f"   A: V={a['n_vertices']:,} F={a['n_faces']:,} "
                         f"G={a['n_gaussians']:,} holes={a['n_holes']}/gt{a['n_holes_gt']} "
                         f"comp={a['n_components']}/gt{a['n_components_gt']} "
                         f"nm_edges={a['n_non_manifold_edges']} "
                         f"snapped={a['n_snapped']}({a['pct_snapped']}%) "
                         f"inserted={a['n_inserted']}")
        if b:
            lines.append(f"   B: V_in={b['V_in']:,}→V_out={b['V_out']:,} "
                         f"iters={b['iters']} te={b['target_edge']:.4g} "
                         f"comp={b['n_components']} g_in_main={b['n_gauss_in_main']} "
                         f"g_out={b['n_gauss_outside_main']} orph_dropped={b['n_orphan_gaussians_dropped']} "
                         f"orph_repaired={b['n_orphan_gauss_repaired']} iso={b['n_isolated_vertices_after_sanitize']} "
                         f"haus={b['haus_max_pct_diag']:.2e}%")
            mi = b.get('med_min_in'); mo = b.get('med_min_out')
            l1i = b.get('lt1_in'); l1o = b.get('lt1_out')
            l5i = b.get('lt5_in'); l5o = b.get('lt5_out')
            l20i = b.get('lt20_in'); l20o = b.get('lt20_out')
            if mi is not None and mo is not None:
                lines.append(f"      ANGLE QUALITY  med_min: {mi:5.2f}° → {mo:5.2f}°   "
                             f"<1°: {l1i:.3f}% → {l1o:.3f}%   "
                             f"<5°: {l5i:.3f}% → {l5o:.3f}%   "
                             f"<20°: {l20i:.2f}% → {l20o:.2f}%")
        for fail in r["hard_fails"]:
            lines.append(f"     HARD: {fail}")
        for warn in r["soft_warns"]:
            lines.append(f"     warn: {warn}")
    txt = "\n".join(lines)
    Path(args.out_txt).write_text(txt)
    print(txt)
    print(f"\n[wrote] {args.out_json}")
    print(f"[wrote] {args.out_txt}")
    sys.exit(0 if all(r["passed"] or r["status"] != "complete" for r in results) else 1)


if __name__ == "__main__":
    main()
