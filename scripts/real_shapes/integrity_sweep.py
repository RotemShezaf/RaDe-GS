#!/usr/bin/env python3
"""integrity_sweep.py — independent file-level check of a FAUST_r / SMAL_r build (both roots).

For every shape: no 0-byte or unreadable file; every level has mesh.ply + gt_geodesic.npz +
source_map.npz (+ bary_map.npz); dvert is float32 (64, V), finite, >= 0, zero at its own source,
symmetric between sources (max |D[i,s_j] - D[j,s_i]|); source_positions match the mesh vertices;
the log ladder has 16 levels with a resolvable level_0 link and vertex counts equal to the TOSCA
targets (deviations listed, as on TOSCA they come from the retry policy); the two roots share
level 0 and level_1 (same dvert). Writes <dataset>/_validation/integrity_sweep.json.
    python scripts/real_shapes/integrity_sweep.py --dataset SMAL_r
"""
import argparse, json, sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from GenerateData.tosca_mesh.mesh_levels_lib import load_mesh

T = [217600, 150352, 103887, 71781, 49598, 34270, 23679, 16361, 11305, 7811, 5397, 3729, 2577, 1780, 1230, 850]


def check_level(ld, problems, tag):
    need = ["mesh.ply", "gt_geodesic.npz"] + ([] if ld.name.startswith("level_0") else ["source_map.npz", "bary_map.npz"])   # level 0 has no source map (as on TOSCA)
    for f in need:
        p = ld / f
        if not p.exists() or p.stat().st_size == 0: problems.append(f"{tag}/{ld.name}: missing or empty {f}"); return None
    V, F = load_mesh(ld / "mesh.ply")
    z = np.load(ld / "gt_geodesic.npz")
    D = z["dvert"]; si = z["source_vertex_indices"]; sp = z["source_positions"]
    n = int(ld.name.split("_v")[1])
    if len(V) != n: problems.append(f"{tag}/{ld.name}: V={len(V)} != name {n}")
    if D.dtype != np.float32 or D.shape != (64, len(V)): problems.append(f"{tag}/{ld.name}: dvert {D.dtype} {D.shape}")
    if not np.isfinite(D).all(): problems.append(f"{tag}/{ld.name}: non-finite dvert")
    if (D < 0).any(): problems.append(f"{tag}/{ld.name}: negative dvert")
    self_d = float(np.abs(D[np.arange(64), si]).max())
    S = D[:, si]; asym = float(np.abs(S - S.T).max())
    pos_err = float(np.abs(V[si] - sp).max())
    if self_d > 1e-6: problems.append(f"{tag}/{ld.name}: self distance {self_d:.2e}")
    if asym > 1e-3: problems.append(f"{tag}/{ld.name}: source asymmetry {asym:.2e}")
    if pos_err > 1e-6: problems.append(f"{tag}/{ld.name}: source position error {pos_err:.2e}")
    return {"V": len(V), "F": len(F), "self_d": self_d, "asym": asym, "pos_err": pos_err, "dmax": float(D.max())}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); a = ap.parse_args()
    D = Path(f"TrainData/{a.dataset}"); V2 = D / "mesh_multilevel_subset_cascade_ladder_rf_v2"; LG = D / "mesh_multilevel_log_v2"
    shapes = [l.split()[0] for l in (D / "shapes.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
    report = {"dataset": a.dataset, "shapes": {}, "problems": [], "deviating_log_levels": {}}
    for s in shapes:
        pr = []; rec = {"v2_levels": 0, "log_levels": 0}
        for f in list((V2 / s).rglob("*")) + (list((LG / s).rglob("*")) if (LG / s).exists() else []):
            if f.is_file() and not f.is_symlink() and f.stat().st_size == 0: pr.append(f"0-byte file {f}")
        if not (V2 / s / "manifest_decl0_v2.json").exists(): pr.append("v2: no manifest")
        for ld in sorted((V2 / s).glob("level_*")):
            if ld.is_dir(): rec["v2_levels"] += 1; check_level(ld, pr, f"{s}/v2")
        if (LG / s).exists():
            l0 = [d for d in (LG / s).glob("level_0_*")]
            if not (l0 and l0[0].is_symlink() and l0[0].resolve().exists()): pr.append("log: level_0 link missing or dangling")
            lv = {}
            for ld in sorted((LG / s).glob("level_*")):
                if ld.name.startswith("level_0"): continue
                rec["log_levels"] += 1; i = int(ld.name.split("_")[1]); lv[i] = int(ld.name.split("_v")[1]); check_level(ld, pr, f"{s}/log")
            dev = [(i, lv.get(i), T[i - 1]) for i in range(1, 17) if lv.get(i) != T[i - 1]]
            if dev: report["deviating_log_levels"][s] = dev
            # shared level_1 between the roots
            a1, b1 = V2 / s / "level_1_v217600" / "gt_geodesic.npz", LG / s / "level_1_v217600" / "gt_geodesic.npz"
            if a1.exists() and b1.exists():
                if not np.array_equal(np.load(a1)["dvert"], np.load(b1)["dvert"]): pr.append(f"{s}: level_1 dvert differs between the roots")
            else: pr.append(f"{s}: level_1 missing in a root")
            if not (LG / s / "validate_v2.json").exists() or not json.loads((LG / s / "validate_v2.json").read_text()).get("all_ok"):
                pr.append(f"{s}: log validate_v2.json missing or not all_ok")
        else: pr.append("log root missing")
        rec["problems"] = pr; report["shapes"][s] = rec; report["problems"] += pr
        print(f"{s}: v2 levels {rec['v2_levels']}, log levels {rec['log_levels']}, problems {len(pr)}", flush=True)
    report["n_shapes"] = len(shapes); report["n_clean"] = sum(1 for r in report["shapes"].values() if not r["problems"])
    (D / "_validation" / "integrity_sweep.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"CLEAN {report['n_clean']}/{len(shapes)}; problems: {len(report['problems'])}; deviating log levels: {report['deviating_log_levels']}")
    for p in report["problems"]: print("PROBLEM", p)


if __name__ == "__main__":
    main()
