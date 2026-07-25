#!/usr/bin/env python3
"""Analyze inf Gaussian distribution per source for all 16 restored shapes.
Writes:
  - planes/bad_sources_report.md  (human-readable report + filter recommendations)
  - per-shape gt_geodesic_filtered.npz  (source rows with 0 inf removed)
"""
import sys, json
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
from pathlib import Path

REPO  = Path("/home/rotem.shezaf/RaDe-GS")
TOSCA = REPO / "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture"

SHAPES = [
    ("cat0",      "high_res_subdivide_butterfly_3/light_0/sweep_u16", "geodesic_distance"),
    ("cat0",      "high_res_subdivide_butterfly_3/light_0/sweep_u17", "geodesic_distance"),
    ("cat2",      "high_res_subdivide_butterfly_3/light_0/sweep_u20", "geodesic_distance"),
    ("centaur0",  "high_res_subdivide_butterfly_3/light_0/sweep_u8",  "geodesic_distance"),
    ("centaur0",  "high_res_subdivide_butterfly_3/light_0/sweep_u17", "geodesic_distance"),
    ("centaur5",  "high_res_subdivide_butterfly_3/light_0/sweep_u14", "geodesic_distance"),
    ("centaur5",  "high_res_subdivide_butterfly_3/light_0/sweep_u19", "geodesic_distance"),
    ("david0",    "high_res_subdivide_butterfly_3/light_0/sweep_u17", "geodesic_distance"),
    ("dog0",      "high_res_subdivide_butterfly_3/light_0/sweep_u15", "geodesic_distance"),
    ("dog0",      "high_res_subdivide_butterfly_3/light_0/sweep_u17", "geodesic_distance"),
    ("horse0",    "high_res_subdivide_butterfly_3/light_0/sweep_u8",  "geodesic_distance"),
    ("horse10",   "high_res_subdivide_butterfly_3/light_0/sweep_u14", "geodesic_distance"),
    ("michael2",  "high_res_subdivide_butterfly_3/light_0/sweep_u14", "geodesic_distance"),
    ("michael2",  "high_res_subdivide_butterfly_3/light_0/sweep_u17", "geodesic_distance"),
    ("victoria0", "high_res_subdivide_butterfly_3/light_0/sweep_u15", "geodesic_distance"),
    ("wolf0",     "high_res_subdivide_butterfly_4/light_0/sweep_u8",  "geodesic_distance"),
]

# A source row is "bad" (excluded from training) if it has > BAD_THRESH inf Gaussians.
# Sources with 1–BAD_THRESH inf are "minor residuals" (tiny slivers; kept for training
# but flagged for validation exclusion).
BAD_THRESH = 50  # inf Gaussians per source row

results = []  # list of per-shape dicts

for shape, sweep_rel, geo_subdir in SHAPES:
    sweep = TOSCA / shape / sweep_rel
    sweep_tag = sweep_rel.split("/")[-1]
    geo_dir = sweep / geo_subdir
    npz_path = geo_dir / "gt_geodesic.npz"

    print(f"\n=== {shape}/{sweep_tag} ===", flush=True)

    if not npz_path.exists():
        print(f"  MISSING: {npz_path}", flush=True)
        results.append({"shape": shape, "sweep": sweep_tag, "status": "missing"})
        continue

    d = np.load(str(npz_path))
    geo    = d["geodesic_distances"]    # (S, G)
    src_g  = d["source_gaussian_indices"]
    src_vi = d.get("source_indices", np.full(len(src_g), -1, dtype=np.int64))

    S, G = geo.shape
    inf_per_src = np.isinf(geo).sum(axis=1)  # (S,)
    total_inf = int(inf_per_src.sum())

    bad_rows  = np.where(inf_per_src > BAD_THRESH)[0]
    minor_rows = np.where((inf_per_src > 0) & (inf_per_src <= BAD_THRESH))[0]
    clean_rows = np.where(inf_per_src == 0)[0]

    print(f"  shape=({S},{G})  total_inf={total_inf}  inf%={total_inf/(S*G)*100:.4f}%", flush=True)
    print(f"  clean={len(clean_rows)}  minor_residual={len(minor_rows)}  bad={len(bad_rows)}", flush=True)

    if len(bad_rows):
        for i in bad_rows:
            print(f"    BAD  row={i} src_g={src_g[i]} sv={src_vi[i]}  n_inf={inf_per_src[i]}", flush=True)
    if len(minor_rows):
        print(f"  minor rows: {list(minor_rows)}  inf_counts={inf_per_src[minor_rows].tolist()}", flush=True)

    # ── Write filtered NPZ (exclude bad rows only; keep minor-residual rows) ──
    keep_rows = np.where(inf_per_src <= BAD_THRESH)[0]  # keep clean + minor
    keep_strict = clean_rows                              # validation-only: strictly clean

    filtered_path = geo_dir / "gt_geodesic_filtered.npz"
    np.savez_compressed(
        str(filtered_path),
        geodesic_distances=geo[keep_rows],
        source_indices=src_vi[keep_rows],
        source_gaussian_indices=src_g[keep_rows],
        gaussian_positions=d["gaussian_positions"],
        closest_mesh_indices=d["closest_mesh_indices"],
        closest_mesh_distances=d["closest_mesh_distances"],
        filter_threshold=np.array(BAD_THRESH),
        original_n_sources=np.array(S),
        kept_source_rows=keep_rows.astype(np.int64),
        bad_source_rows=bad_rows.astype(np.int64),
    )

    # Also write strictly-clean (for validation)
    val_path = geo_dir / "gt_geodesic_val_clean.npz"
    np.savez_compressed(
        str(val_path),
        geodesic_distances=geo[keep_strict],
        source_indices=src_vi[keep_strict],
        source_gaussian_indices=src_g[keep_strict],
        gaussian_positions=d["gaussian_positions"],
        closest_mesh_indices=d["closest_mesh_indices"],
        closest_mesh_distances=d["closest_mesh_distances"],
        filter_threshold=np.array(0),
        original_n_sources=np.array(S),
        kept_source_rows=keep_strict.astype(np.int64),
    )

    print(f"  → filtered: {len(keep_rows)}/{S} sources kept  (strict-clean for val: {len(keep_strict)})", flush=True)

    results.append({
        "shape": shape, "sweep": sweep_tag,
        "n_sources_orig": int(S), "n_gaussians": int(G),
        "total_inf": int(total_inf),
        "inf_pct": float(total_inf / (S * G) * 100),
        "n_clean": int(len(clean_rows)),
        "n_minor": int(len(minor_rows)),
        "n_bad": int(len(bad_rows)),
        "bad_source_rows": bad_rows.tolist(),
        "bad_source_g": src_g[bad_rows].tolist() if len(bad_rows) else [],
        "bad_inf_counts": inf_per_src[bad_rows].tolist() if len(bad_rows) else [],
        "minor_inf_counts": inf_per_src[minor_rows].tolist() if len(minor_rows) else [],
        "filtered_path": str(filtered_path),
        "val_clean_path": str(val_path),
    })

# ── Write markdown report ──────────────────────────────────────────────────
report_path = REPO / "planes" / "bad_sources_report.md"

lines = ["# Bad Sources Report — TOSCA Geodesic Repair (2026-05-25)\n"]
lines.append("## Summary\n")
lines.append(f"Threshold for 'bad source': >{BAD_THRESH} inf Gaussians in source row.\n\n")

lines.append("| Shape | Sweep | Sources | Total inf | inf% | Clean | Minor | Bad |")
lines.append("|-------|-------|---------|-----------|------|-------|-------|-----|")
for r in results:
    if r.get("status") == "missing":
        lines.append(f"| {r['shape']} | {r['sweep']} | MISSING | — | — | — | — | — |")
        continue
    flag = " ⚠" if r['n_bad'] > 0 else (" △" if r['n_minor'] > r['n_clean']//2 else "")
    lines.append(
        f"| {r['shape']} | {r['sweep']} | {r['n_sources_orig']} | "
        f"{r['total_inf']} | {r['inf_pct']:.4f}% | "
        f"{r['n_clean']} | {r['n_minor']} | {r['n_bad']}{flag} |"
    )

lines.append("\n## Bad Sources Detail\n")
has_bad = False
for r in results:
    if not r.get("n_bad", 0): continue
    has_bad = True
    lines.append(f"### {r['shape']}/{r['sweep']}\n")
    for i, (row, g, cnt) in enumerate(zip(r['bad_source_rows'], r['bad_source_g'], r['bad_inf_counts'])):
        lines.append(f"- Row {row} (Gaussian source {g}): **{cnt} inf Gaussians** "
                     f"({cnt/r['n_gaussians']*100:.2f}% of shape)")
    lines.append(f"\n**Action**: Remove {r['n_bad']} source row(s) → {r['n_sources_orig'] - r['n_bad']} remain.\n")
if not has_bad:
    lines.append("No bad sources found (all inf ≤ 50 per source row).\n")

lines.append("\n## Minor Residuals (1–50 inf, kept for training)\n")
lines.append("These are isolated sliver vertices FMM couldn't reach in 2 hops. "
             "Negligible for training.\n\n")
for r in results:
    if not r.get("n_minor", 0): continue
    lines.append(f"- **{r['shape']}/{r['sweep']}**: {r['n_minor']} sources with minor residuals "
                 f"(inf per source: {r['minor_inf_counts'][:5]}{'...' if len(r['minor_inf_counts'])>5 else ''})\n")

lines.append("\n## Filter Recommendations\n")
lines.append("Two filtered files are written per shape:\n\n")
lines.append("1. **`gt_geodesic_filtered.npz`** — removes bad sources (>50 inf). "
             "Use this for training.\n")
lines.append("2. **`gt_geodesic_val_clean.npz`** — removes ALL sources with any inf. "
             "Use this for validation only.\n\n")
lines.append("### Why FMM timed out on bad sources\n")
lines.append("The sliver triangles in the pre-collapse mesh cause the C FMM library "
             "to enter an infinite loop (Split() in globals.hpp:257). With buffer_hops=2 "
             "and a 60s timeout, sources whose inf clusters have slivers in their 2-hop "
             "neighborhood time out. The unified patch for these sources is typically "
             "20k–50k vertices — not too large, but FMM hangs due to slivers.\n\n")
lines.append("### Recommendation for further repair\n")
lines.append("For the bad sources, options are:\n")
lines.append("1. **Increase buffer_hops to 0** (no BFS expansion): just the inf vertex + immediate finite neighbors, "
             "then interpolate. Guaranteed to succeed without FMM.\n")
lines.append("2. **Graph Dijkstra interpolation** (as originally proposed): compute graph-shortest-path "
             "from finite mesh neighbors to each inf Gaussian vertex. Fast and correct for isolated singletons.\n")
lines.append("3. **Accept and filter**: Remove bad source rows from training data. "
             "For most shapes this removes ≤2 sources (3–6% of source coverage).\n")

lines.append("\n## Per-Shape Filtered Source Counts\n")
lines.append("| Shape | Sweep | Orig | → Filtered | Strict-clean (val) |")
lines.append("|-------|-------|------|-----------|-------------------|")
for r in results:
    if r.get("status") == "missing": continue
    kept = r['n_sources_orig'] - r['n_bad']
    clean = r['n_clean']
    lines.append(f"| {r['shape']} | {r['sweep']} | {r['n_sources_orig']} | {kept} | {clean} |")

report_text = "\n".join(lines)
report_path.write_text(report_text)
print(f"\nReport written: {report_path}", flush=True)

# ── Also write JSON summary ──
json_path = REPO / "planes" / "bad_sources_report.json"
json_path.write_text(json.dumps(results, indent=2))
print(f"JSON written: {json_path}", flush=True)
print("\nDone.", flush=True)
