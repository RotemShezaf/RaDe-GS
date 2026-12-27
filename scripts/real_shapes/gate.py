#!/usr/bin/env python3
"""gate.py — decisions of scripts/real_shapes/run_shape.sh that need to read a JSON file.

The log ladder (the deliverable, like `tosca_log_v2`) is built from level 0 (mesh + exact
distances) and from `level_1_v217600` of the v2 root ONLY. A defect on another level of the v2
root (an extra level finer than 217,600, or a halving level 2..7) therefore does not stop the
shape: it is recorded, as for TOSCA `michael7` (one shortcut edge on an extra level), and the
shape goes on. A defect on level 0 or on level 1 stops the shape.

    gate.py manifest <v2 shape dir> [--cleanup]   exit 0: manifest exists, level 1 clean, no Inf
    gate.py v2val    <validation json>            exit 0: deep check PASS and level 1 not failing
    gate.py status   <status json> <v2 shape dir> <validation json> <seconds>   write the record
"""
import json, shutil, sys
from pathlib import Path


def manifest_gate(sdir: Path):
    p = sdir / "manifest_decl0_v2.json"
    if not p.exists():
        return False, {"reason": "no manifest"}
    m = json.loads(p.read_text())
    bad = [s["dir"] for s in m["level_stats"]
           if s["shortcut_edges_gt20"] or not s["geo_ok"] or s.get("nonmanifold_edges", 0)]
    l1 = [s for s in m["level_stats"] if s["dir"].startswith("level_1_v")]
    inf = [s["dir"] for s in m["level_stats"] if not s["geo_ok"]]
    ok = bool(l1) and l1[0]["dir"] not in bad and not inf and m["max_new_boundary_frac"] <= 0.04
    return ok, {"manifest_ok": bool(m["ok"]), "defect_levels": bad, "l0_verts": m["l0_verts"]}


def v2val_gate(vj: Path):
    if not vj.exists():
        return False, {"reason": "no validation record"}
    r = json.loads(vj.read_text())
    failing = [f["level"] if isinstance(f, dict) else str(f) for f in r.get("failing_levels", [])]
    ok = r.get("deep_status") == "PASS" and not any(str(f).startswith(("level_1_v", "level_0", "<")) for f in failing)
    return ok, {"v2_overall": r.get("overall"), "deep_status": r.get("deep_status"), "v2_failing_levels": failing}


def main() -> int:
    cmd = sys.argv[1]
    if cmd == "manifest":
        sdir = Path(sys.argv[2])
        ok, info = manifest_gate(sdir)
        print(f"[gate manifest] {sdir.name}: {'go' if ok else 'STOP'} {info}")
        if ok and "--cleanup" in sys.argv:      # what finalize removes when its own verdict is ok
            for d in sdir.glob("level_*"):
                (d / "to0.npy").unlink(missing_ok=True)
            shutil.rmtree(sdir / "_d0_parts", ignore_errors=True)
            (sdir / "_geo_pending.json").unlink(missing_ok=True)
        return 0 if ok else 1
    if cmd == "v2val":
        ok, info = v2val_gate(Path(sys.argv[2]))
        print(f"[gate v2val] {'go' if ok else 'STOP'} {info}")
        return 0 if ok else 1
    if cmd == "status":
        out, sdir, vj, sec = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5])
        _, a = manifest_gate(sdir); _, b = v2val_gate(vj)
        out.write_text(json.dumps({"shape": sdir.name, "ok": True, "seconds": sec, **a, **b}))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
