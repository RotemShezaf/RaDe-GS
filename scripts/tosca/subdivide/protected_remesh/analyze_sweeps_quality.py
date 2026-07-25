#!/usr/bin/env python3
"""Phase-1 sweep-quality analysis for the TOSCA ncc_3d NEW sweeps.

Reads ``benchmark_report.json`` per sweep (PSNR, Chamfer, MSD, recon topology),
optionally computes GT-mesh topology (connected components + boundary holes)
for a *soft* topology match, applies the soft bars, ranks per shape, and emits:
  - a markdown report   (--report_md)
  - a decisions JSON     (--decisions_json)
  - proposed per-animal _sdf source lists (printed; written only with --write_lists)

Soft bars (decisions are RANK-based; bars only flag, never hard-cut unless --hard):
  PSNR >= 36 dB    Chamfer <= 0.10 (strong <= 0.08)    MSD <= 0.20
  topology: recon #components and #holes match GT

Scope: by default evaluates the NEW poses (all sweeps with a benchmark_report.json
whose shape is NOT an active-seed shape and NOT gorilla).  --all evaluates every shape.
"""
from __future__ import annotations
import argparse, json, re, sys, time
from pathlib import Path
from collections import defaultdict

ROOT = Path("/home/rotem.shezaf/RaDe-GS")
BASE = ROOT / "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture"
ACTIVE_TXT = ROOT / "DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"

# per-animal intended sweep configs (HANDOFF_tosca_ncc3d_sweeps_2026-06-20.md)
INTENDED = {
    "cat": ["u16", "u17", "u20"], "centaur": ["u8", "u14", "u17", "u19"],
    "david": ["u17"], "dog": ["u15", "u17"], "horse": ["u8", "u14"],
    "michael": ["u14", "u17"], "victoria": ["u15"], "wolf": ["u8"],
}
PSNR_MIN, CHAMFER_SOFT, CHAMFER_STRONG, MSD_MAX = 36.0, 0.10, 0.08, 0.20


def animal_of(shape: str) -> str:
    m = re.match(r"[a-z]+", shape)
    return m.group(0) if m else shape


def referenced_shapes() -> set:
    """Shapes referenced (commented OR active) in tosca_all_ncc_3d.txt — these are
    the OLD benchmark/seed shapes, excluded from the NEW-handoff quality universe."""
    shapes = set()
    if ACTIVE_TXT.exists():
        for ln in ACTIVE_TXT.read_text().splitlines():
            ln = ln.strip().lstrip("#").strip()
            if "ncc_3d_texture/" not in ln:
                continue
            m = re.search(r"ncc_3d_texture/([a-z]+[0-9]+)", ln)
            if m:
                shapes.add(m.group(1))
    return shapes


def gt_topology(gt_path: str, cache=True) -> dict | None:
    """#components and #holes (boundary loops) of the GT mesh, cached on disk."""
    if not gt_path:
        return None
    p = Path(gt_path)
    if not p.exists():
        return None
    cache_f = p.with_suffix(p.suffix + ".topo.json")
    if cache and cache_f.exists():
        try:
            return json.loads(cache_f.read_text())
        except Exception:
            pass
    try:
        import trimesh
        import numpy as np
        m = trimesh.load(str(p), process=False)
        comps = trimesh.graph.connected_components(m.edges_unique)
        # boundary loops = edges used by exactly one face
        eu, cnt = np.unique(np.sort(m.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1),
                            axis=0, return_counts=True)
        n_boundary_edges = int((cnt == 1).sum())
        topo = {"num_components": int(len(comps)),
                "num_holes": _num_loops(eu[cnt == 1]) if n_boundary_edges else 0,
                "num_boundary_edges": n_boundary_edges,
                "vertices": int(len(m.vertices)), "faces": int(len(m.faces))}
        if cache:
            try:
                cache_f.write_text(json.dumps(topo))
            except Exception:
                pass
        return topo
    except Exception as e:
        return {"error": str(e)}


def _num_loops(boundary_edges) -> int:
    """Count closed boundary loops from a set of boundary edges (union-find on endpoints)."""
    import numpy as np
    if len(boundary_edges) == 0:
        return 0
    adj = defaultdict(list)
    for a, b in boundary_edges:
        adj[int(a)].append(int(b)); adj[int(b)].append(int(a))
    seen, loops = set(), 0
    for v in adj:
        if v in seen:
            continue
        loops += 1
        stack = [v]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            stack.extend(adj[x])
    return loops


def collect(do_topology: bool, scope_all: bool):
    referenced = referenced_shapes()
    rows = []
    for rep in sorted(BASE.glob("*/high_res_subdivide_butterfly_*/light_0/sweep_u*/benchmark_report.json")):
        parts = rep.parts
        i0 = parts.index("ncc_3d_texture")
        shape = parts[i0 + 1]
        subdiv = parts[i0 + 2]  # high_res_subdivide_butterfly_N (real, from disk)
        sweep = rep.parent.name  # sweep_uNN
        an = animal_of(shape)
        is_ref = shape in referenced  # old benchmark/seed shape
        is_gorilla = an == "gorilla"
        if not scope_all and (is_ref or is_gorilla):
            continue
        try:
            d = json.loads(rep.read_text())
        except Exception as e:
            rows.append(dict(shape=shape, sweep=sweep, animal=an, error=f"bad json: {e}"))
            continue
        if "error" in d:
            rows.append(dict(shape=shape, sweep=sweep, animal=an, error="report error"))
            continue
        cc = d.get("connected_components", {})
        ho = d.get("holes", {})
        g2s = d.get("gaussian_to_recon_mesh_surface", {})
        r = dict(
            shape=shape, sweep=sweep, subdiv=subdiv, animal=an, is_ref=is_ref,
            intended=(sweep.replace("sweep_", "") in INTENDED.get(an, [])),
            psnr=d.get("psnr", {}).get("test_psnr"),
            chamfer=d.get("chamfer_distance"),
            msd=g2s.get("mean_squared"), g2s_max=g2s.get("max"),
            num_g=d.get("num_gaussians"),
            recon_cc=cc.get("num_components"), recon_holes=ho.get("num_holes"),
            watertight=ho.get("is_watertight"),
            gt_path=d.get("gt_mesh_path"), gt_vertices=d.get("gt_vertices"),
        )
        if do_topology:
            t = gt_topology(r["gt_path"])
            if t and "error" not in t:
                r["gt_cc"], r["gt_holes"] = t["num_components"], t["num_holes"]
                r["cc_match"] = (r["recon_cc"] == r["gt_cc"]) if r["recon_cc"] is not None else None
                r["holes_match"] = (r["recon_holes"] == r["gt_holes"]) if r["recon_holes"] is not None else None
            else:
                r["gt_cc"] = r["gt_holes"] = None
        rows.append(r)
    return rows


def score(r) -> float:
    if r.get("error") or r.get("psnr") is None:
        return float("inf")
    s = max(0, PSNR_MIN - r["psnr"]) / PSNR_MIN
    if r.get("chamfer") is not None:
        s += max(0, r["chamfer"] - CHAMFER_STRONG) / CHAMFER_STRONG
    if r.get("msd") is not None:
        s += max(0, r["msd"] - MSD_MAX) / MSD_MAX
    if r.get("cc_match") is False:
        s += 0.5
    if r.get("holes_match") is False:
        s += 0.5
    return s


def passes_soft(r) -> bool:
    if r.get("error") or r.get("psnr") is None:
        return False
    ok = r["psnr"] >= PSNR_MIN
    if r.get("chamfer") is not None:
        ok = ok and r["chamfer"] <= CHAMFER_SOFT
    if r.get("msd") is not None:
        ok = ok and r["msd"] <= MSD_MAX
    return ok


def main():
    global CHAMFER_SOFT
    ap = argparse.ArgumentParser()
    ap.add_argument("--report_md", default=str(ROOT / "plans/report_sweeps_analysis.md"))
    ap.add_argument("--decisions_json", default=str(ROOT / "plans/sweep_decisions.json"))
    ap.add_argument("--no_topology", action="store_true", help="skip GT-mesh topology (fast, JSON-only)")
    ap.add_argument("--all", action="store_true", help="include seed + gorilla shapes")
    ap.add_argument("--intended_only", action="store_true", help="restrict to per-animal intended configs")
    ap.add_argument("--write_lists", action="store_true", help="write per-animal _sdf lists")
    ap.add_argument("--include_fallback", action="store_true",
                    help="also include FALLBACK (borderline best-of-shape) sweeps in the _sdf lists, marked")
    ap.add_argument("--chamfer_soft", type=float, default=None,
                    help="soft Chamfer pass bar (default 0.10; checkpoint-1 chose 0.13)")
    ap.add_argument("--lists_suffix", default="_sdf",
                    help="filename suffix for per-animal save lists: tosca_<animal>_ncc_3d<suffix>.txt")
    args = ap.parse_args()
    if args.chamfer_soft is not None:
        CHAMFER_SOFT = args.chamfer_soft

    rows = collect(do_topology=not args.no_topology, scope_all=args.all)
    if args.intended_only:
        rows = [r for r in rows if r.get("intended") or r.get("error")]
    for r in rows:
        r["score"] = score(r)
        r["pass_soft"] = passes_soft(r)

    by_shape = defaultdict(list)
    for r in rows:
        by_shape[r["shape"]].append(r)

    # decision tiers: SAVE (pass soft) / FALLBACK (best-of-shape, borderline) / DROP.
    # attention = shapes with NO save-able sweep (suspicious-data policy).
    save, fallback, attention = [], [], []
    for shape, rs in by_shape.items():
        rs_ok = [r for r in rs if not r.get("error")]
        if not rs_ok:
            continue
        best = min(rs_ok, key=lambda r: r["score"])
        for r in rs_ok:
            if r["pass_soft"]:
                r["tier"] = "SAVE"; save.append(r)
            elif (r is best and r.get("psnr") is not None and r["psnr"] >= 32.0
                  and (r.get("chamfer") is None or r["chamfer"] <= 0.18)):
                r["tier"] = "FALLBACK"; fallback.append(r)
            else:
                r["tier"] = "DROP"
        # ATTENTION = the shape's BEST sweep is only DROP-grade (no SAVE, no FALLBACK)
        if best.get("tier") == "DROP":
            attention.append((shape, best))

    Path(args.decisions_json).write_text(json.dumps(rows, indent=1, default=str))
    _write_md(args.report_md, rows, by_shape, save, fallback, attention, topo=not args.no_topology)
    if args.write_lists:
        _write_lists(save, fallback, args.include_fallback, args.lists_suffix)
    n_err = sum(1 for r in rows if r.get("error"))
    print(f"sweeps={len(rows)}  pass_soft={sum(r.get('pass_soft') for r in rows)}  "
          f"SAVE={len(save)}  FALLBACK={len(fallback)}  shapes={len(by_shape)}  "
          f"attention={len(attention)}  errors={n_err}")
    print(f"report -> {args.report_md}")


def _write_md(path, rows, by_shape, save, fallback, attention, topo):
    def f(x, s="{}"):
        return "-" if x is None else s.format(x)
    L = []
    L.append("# Phase-1 sweep quality analysis (TOSCA ncc_3d NEW sweeps)")
    L.append(f"_generated: {time.strftime('%Y-%m-%d %H:%M:%S')}_  ")
    L.append(f"_soft bars: PSNR≥{PSNR_MIN}, Chamfer≤{CHAMFER_SOFT} (strong≤{CHAMFER_STRONG}), "
             f"MSD≤{MSD_MAX}; topology(CC+holes) vs GT = soft score penalty only_  ")
    L.append("_scope: NEW handoff poses only — shapes referenced (active OR commented) in "
             "tosca_all_ncc_3d.txt and gorilla are excluded._  ")
    L.append("_tiers: **SAVE**=passes soft bars → _sdf list · **FALLBACK**=best-of-shape but "
             "borderline (review) · **DROP** · **⚠ATTENTION**=shape with no SAVE-able sweep._  ")
    ok = sum(r.get("pass_soft") for r in rows)
    n_save_sh = len({r["shape"] for r in save})
    L.append(f"\n**{len(rows)} sweeps / {len(by_shape)} shapes · pass-soft: {ok} · "
             f"SAVE: {len(save)} ({n_save_sh} shapes) · FALLBACK: {len(fallback)} · "
             f"attention: {len(attention)}**\n")

    # per-animal breakdown
    L.append("## Per-animal breakdown\n")
    L.append("| animal | shapes | SAVE sweeps (shapes) | FALLBACK | ⚠attention | note |")
    L.append("|---|---|---|---|---|---|")
    att_sh = {s for s, _ in attention}
    for an in sorted({r["animal"] for r in rows}):
        a_shapes = {r["shape"] for r in rows if r["animal"] == an}
        a_save = [r for r in save if r["animal"] == an]
        a_fb = [r for r in fallback if r["animal"] == an]
        a_att = att_sh & a_shapes
        save_sh = {r["shape"] for r in a_save}
        # chamfer-bar sensitivity: FALLBACK shapes that would pass if Chamfer bar were 0.13
        relax = sum(1 for r in a_fb if r.get("chamfer") is not None and r["chamfer"] <= 0.13
                    and r.get("psnr", 0) >= PSNR_MIN and r.get("msd", 9) <= MSD_MAX)
        note = "all borderline (chamfer just >0.10)" if not save_sh and a_fb else ""
        if relax and not save_sh:
            note = f"{relax} would SAVE if Chamfer≤0.13"
        L.append(f"| {an} | {len(a_shapes)} | {len(a_save)} ({len(save_sh)}) | "
                 f"{len(a_fb)} | {len(a_att)} | {note} |")

    L.append("\n## Full metrics table\n")
    th = "| shape | sweep | int | PSNR | Chamf | MSD | g2s_max | rCC | rHoles | "
    th += ("gtCC | gtHoles | " if topo else "")
    th += "score | tier |"
    L.append(th)
    L.append("|" + "---|" * (th.count("|") - 1))
    for shape in sorted(by_shape, key=lambda s: (animal_of(s), s)):
        for r in sorted(by_shape[shape], key=lambda r: r.get("score", 9e9)):
            if r.get("error"):
                L.append(f"| {shape} | {r['sweep']} | | ERROR: {r['error']} |")
                continue
            tier = r.get("tier", "DROP")
            tier_s = {"SAVE": "**SAVE**", "FALLBACK": "_FALLBACK_", "DROP": ""}[tier]
            row = f"| {shape} | {r['sweep']} | {'•' if r.get('intended') else ''} | "
            row += f"{f(r.get('psnr'), '{:.2f}')} | {f(r.get('chamfer'), '{:.3f}')} | "
            row += f"{f(r.get('msd'), '{:.3f}')} | {f(r.get('g2s_max'), '{:.2f}')} | "
            row += f"{f(r.get('recon_cc'))} | {f(r.get('recon_holes'))} | "
            if topo:
                row += f"{f(r.get('gt_cc'))} | {f(r.get('gt_holes'))} | "
            row += f"{f(r.get('score'), '{:.3f}')} | {tier_s} |"
            L.append(row)

    L.append("\n## SAVE — sweeps to write to per-animal `_sdf` lists\n")
    _animal_section(L, save, f)
    if fallback:
        L.append("\n## FALLBACK — best-of-shape but borderline (review; included only with --include_fallback)\n")
        _animal_section(L, fallback, f, extra="tier")
    if attention:
        L.append("\n## ⚠ ATTENTION — shapes with NO SAVE-able sweep (suspicious-data policy)\n")
        for shape, best in sorted(attention):
            L.append(f"- **{shape}**: best={best['sweep']} PSNR {f(best.get('psnr'),'{:.1f}')}, "
                     f"Chamf {f(best.get('chamfer'),'{:.3f}')}, MSD {f(best.get('msd'),'{:.3f}')} "
                     f"→ likely poor training/pose; recommend re-train or exclude.")
    Path(path).write_text("\n".join(L))


def _animal_section(L, items, f, extra=None):
    by_an = defaultdict(list)
    for r in items:
        by_an[r["animal"]].append(r)
    for an in sorted(by_an):
        L.append(f"### {an}  →  `tosca_{an}_ncc_3d_sdf.txt`  ({len(by_an[an])})")
        for r in sorted(by_an[an], key=lambda r: (r["shape"], r["score"])):
            tag = f" [{r.get('tier')}]" if extra else ""
            L.append(f"- {r['shape']}/{r['sweep']}{tag}  (PSNR {f(r.get('psnr'),'{:.1f}')}, "
                     f"Chamf {f(r.get('chamfer'),'{:.3f}')}, MSD {f(r.get('msd'),'{:.3f}')}, "
                     f"score {f(r.get('score'),'{:.3f}')})")
        L.append("")


def _write_lists(save, fallback, include_fallback, suffix="_sdf"):
    out_dir = ROOT / "DataSets/configs/tosca/subdivide/gaussian_sources"
    items = list(save) + (list(fallback) if include_fallback else [])
    by_an = defaultdict(list)
    for r in items:
        by_an[r["animal"]].append(r)
    for an, rs in by_an.items():
        lines = [f"# {an} saved sweeps (Phase-1 NEW-pose quality, {time.strftime('%Y-%m-%d')})",
                 f"# SAVE=passes soft bars (PSNR>={PSNR_MIN}, Chamfer<={CHAMFER_SOFT}, MSD<={MSD_MAX}); "
                 f"FALLBACK=borderline best-of-shape (commented)"]
        for r in sorted(rs, key=lambda r: (r["shape"], r["sweep"])):
            sub = r.get("subdiv") or "high_res_subdivide_butterfly_3"
            path = f"{BASE}/{r['shape']}/{sub}/light_0/{r['sweep']}"
            prefix = "# FALLBACK " if r.get("tier") == "FALLBACK" else ""
            lines.append(f"{prefix}{path}")
        fn = f"tosca_{an}_ncc_3d{suffix}.txt"
        (out_dir / fn).write_text("\n".join(lines) + "\n")
        print(f"wrote {fn} ({len(rs)} entries)")


if __name__ == "__main__":
    sys.exit(main())
