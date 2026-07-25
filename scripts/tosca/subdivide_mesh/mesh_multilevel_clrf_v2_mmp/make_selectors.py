"""Generate the v2_84_mmp per-animal + per-shape selectors (9 levels).

Levels = level_1..7 PLUS the TWO COARSEST excluded levels (v435200, v870400), which
exist in 87/87 shapes. The `ex` INDEX varies per shape (2/3/4 excluded levels exist), so
we emit the FULLY-RESOLVED dir name (e.g. `cat0/level_ex3_v435200`) — the patch-gen
resolver matches that directly via `cand.is_dir()`; a bare `level_ex3` token would be
wrong for shapes with a different ex count.

Shape set = all v2 shapes MINUS --exclude, further gated on the Phase-1 validation
verdicts (--gate_dir): any shape whose verdict is not PASS is dropped (reported).
"""
import argparse, json, os
from pathlib import Path

EX_VERTS = [870400, 435200]      # the two coarsest excluded levels (finest -> coarsest)
CORE = [1, 2, 3, 4, 5, 6, 7]


def animal_of(shape: str) -> str:
    return "".join(c for c in shape if not c.isdigit())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--exclude", nargs="*", default=["shark0"])
    ap.add_argument("--gate_dir", default=None,
                    help="dir of per-shape validation verdict JSONs; non-PASS shapes are dropped")
    ap.add_argument("--force_include", nargs="*", default=[],
                    help="shapes to keep DESPITE a non-PASS verdict (use only when the "
                         "failing level is not one this dataset loads; reported explicitly)")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()

    root = Path(a.root)
    shapes = sorted([d.name for d in root.iterdir()
                     if d.is_dir() and not d.name.startswith("_") and "backup" not in d.name])
    dropped = {}
    for s in a.exclude:
        if s in shapes:
            shapes.remove(s); dropped[s] = "excluded by request"

    forced = {}
    if a.gate_dir:
        for s in list(shapes):
            vf = Path(a.gate_dir) / f"{s}.json"
            if not vf.exists():
                shapes.remove(s); dropped[s] = "no validation verdict"; continue
            v = json.loads(vf.read_text())
            if v.get("overall") != "PASS":
                why = (f"validation {v.get('overall')} (levels_ok={v.get('levels_ok')}, "
                       f"deep={v.get('deep_status')}, "
                       f"failing={[f.get('level') for f in (v.get('failing_levels') or [])]})")
                if s in a.force_include:
                    forced[s] = why          # kept ON PURPOSE (failing level is unused here)
                    continue
                shapes.remove(s); dropped[s] = why

    per_animal = {}
    missing = []
    for s in shapes:
        lines = []
        for lv in CORE:
            ds = sorted((root / s).glob(f"level_{lv}_v*"))
            if not ds:
                missing.append(f"{s}/level_{lv}"); continue
            lines.append(f"{s}/{ds[0].name}")
        for v in EX_VERTS:
            ds = sorted((root / s).glob(f"level_ex*_v{v}"))
            if not ds:
                missing.append(f"{s}/level_ex*_v{v}"); continue
            lines.append(f"{s}/{ds[0].name}")
        per_animal.setdefault(animal_of(s), []).extend(lines)

    # SAFETY: a force-included shape's FAILING level must not be one we actually emit,
    # otherwise force-include would silently inject the known defect into the dataset.
    for s, why in forced.items():
        v = json.loads((Path(a.gate_dir) / f"{s}.json").read_text())
        bad_levels = {f.get("level") for f in (v.get("failing_levels") or [])}
        emitted = {l.split("/", 1)[1] for l in per_animal.get(animal_of(s), [])
                   if l.split("/")[0] == s}
        clash = bad_levels & emitted
        if clash:
            raise SystemExit(
                f"REFUSING to force-include {s}: its FAILING level(s) {sorted(clash)} are "
                f"among the levels this dataset loads. Force-include is only valid when the "
                f"defect is on an unused level.")

    print(f"shapes: {len(shapes)}  animals: {len(per_animal)}  levels/shape: {len(CORE)+len(EX_VERTS)}")
    if forced:
        print("FORCE-INCLUDED (non-PASS, but the failing level is NOT loaded by this dataset):")
        for s, why in sorted(forced.items()):
            print(f"   {s}: {why}")
    if dropped:
        print("DROPPED:")
        for s, why in sorted(dropped.items()):
            print(f"   {s}: {why}")
    if missing:
        print(f"WARNING missing level dirs ({len(missing)}): {missing[:10]}")
    if a.dry_run:
        return

    od = Path(a.out_dir); (od / "per_shape").mkdir(parents=True, exist_ok=True)
    for animal, lines in sorted(per_animal.items()):
        n_sh = len({l.split('/')[0] for l in lines})
        hdr = (f"# tosca_mm_clrf_v2_84_mmp selector — animal '{animal}' ({n_sh} shapes), "
               f"9 levels = level_1..7 + the two coarsest EXCLUDED levels (v870400, v435200).\n"
               f"# dataset root: {a.root}\n"
               f"# NOTE: ex dir names are fully resolved (the ex INDEX varies per shape).\n")
        (od / f"{animal}.txt").write_text(hdr + "\n".join(lines) + "\n")
    for s in shapes:
        lines = [l for a_, ls in per_animal.items() for l in ls if l.split("/")[0] == s]
        (od / "per_shape" / f"{s}.txt").write_text(
            f"# tosca_mm_clrf_v2_84_mmp per-shape selector — {s} (9 levels)\n"
            + "\n".join(lines) + "\n")
    (od / "_shapes.txt").write_text("\n".join(shapes) + "\n")
    (od / "_dropped.json").write_text(json.dumps(dropped, indent=1))
    (od / "_force_included.json").write_text(json.dumps(forced, indent=1))
    print(f"wrote {len(per_animal)} animal selectors + {len(shapes)} per-shape selectors -> {od}")


if __name__ == "__main__":
    main()
