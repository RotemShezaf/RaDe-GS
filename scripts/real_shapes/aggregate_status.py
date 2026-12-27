#!/usr/bin/env python3
"""aggregate_status.py — one table for a FAUST_r / SMAL_r build (plans/plan_faust_smal_log_v2_2026-12-20.md).

Reads, per shape: `_status/<shape>.json` (gate record), the v2 manifest, the v2 validation
record (`_validation/v2/<shape>.json`: all levels + deep 1M-triple check of level 0) and the log
ladder's `validate_v2.json`; checks the log ladder has the 16 TOSCA levels (217600 -> 850) with a
level-0 link; writes `<dataset>/_status/summary.json` + `summary.md` and prints the table.
    python scripts/real_shapes/aggregate_status.py --dataset SMAL_r
"""
import argparse, json
from pathlib import Path

LOG_TARGETS = [217600, 150352, 103887, 71781, 49598, 34270, 23679, 16361, 11305, 7811, 5397, 3729, 2577, 1780, 1230, 850]


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    D = Path(f"TrainData/{a.dataset}")
    V2, LOGR = D / "mesh_multilevel_subset_cascade_ladder_rf_v2", D / "mesh_multilevel_log_v2"
    shapes = [l.split()[0] for l in (D / "shapes.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
    rows, n_ok = [], 0
    for s in shapes:
        st = load(D / "_status" / f"{s}.json") or {}
        man = load(V2 / s / "manifest_decl0_v2.json")
        vj = load(D / "_validation" / "v2" / f"{s}.json")
        lg = load(LOGR / s / "validate_v2.json")
        log_levels = sorted(LOGR.glob(f"{s}/level_*")) if (LOGR / s).exists() else []
        counts = sorted((int(d.name.split("_v")[1]) for d in log_levels if not d.name.startswith("level_0")), reverse=True)
        l0_link = any(d.name.startswith("level_0") and d.is_symlink() for d in log_levels)
        row = {
            "shape": s, "ok": bool(st.get("ok")), "failed_step": st.get("failed_step"),
            "l0_verts": man["l0_verts"] if man else None,
            "v2_levels": len(man["level_stats"]) if man else 0,
            "v2_defect_levels": [x["dir"] for x in man["level_stats"] if x["shortcut_edges_gt20"] or not x["geo_ok"] or x.get("nonmanifold_edges", 0)] if man else None,
            "v2_overall": vj.get("overall") if vj else None, "deep": vj.get("deep_status") if vj else None,
            "log_levels": len(counts), "log_targets_match": counts == LOG_TARGETS, "log_l0_link": l0_link,
            "log_all_ok": lg.get("all_ok") if lg else None,
            "log_bad_levels": [l["level"] for l in lg.get("levels", []) if not l.get("ok", True)] if lg else None,
            "minutes": round(st["seconds"] / 60, 1) if "seconds" in st else None,
        }
        n_ok += row["ok"]
        rows.append(row)
    summary = {"dataset": a.dataset, "n_shapes": len(shapes), "n_ok": n_ok,
               "n_log_complete": sum(r["log_targets_match"] and r["log_all_ok"] for r in rows),
               "n_v2_defects": sum(bool(r["v2_defect_levels"]) for r in rows),
               "defects": {r["shape"]: r["v2_defect_levels"] for r in rows if r["v2_defect_levels"]},
               "not_ok": [r["shape"] for r in rows if not r["ok"]], "rows": rows}
    (D / "_status" / "summary.json").write_text(json.dumps(summary, indent=1))
    hdr = ["shape", "ok", "failed_step", "l0_verts", "v2_levels", "v2_defect_levels", "v2_overall", "deep", "log_levels", "log_targets_match", "log_all_ok", "minutes"]
    md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        md.append("| " + " | ".join(str(r[h]) if r[h] not in (None, []) else "" for h in hdr) + " |")
    md.append(f"\n**{n_ok} / {len(shapes)} shapes ok**; log ladder complete + ALL PASS on {summary['n_log_complete']}; "
              f"v2 defects on unused levels: {summary['n_v2_defects']} shapes {summary['defects']}; not ok: {summary['not_ok']}")
    (D / "_status" / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
