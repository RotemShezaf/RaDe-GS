#!/usr/bin/env python3
"""prepare_inputs.py — put the remeshed FAUST (FAUST_r) and SMAL (SMAL_r) meshes into the
layout that the TOSCA v2 builder reads for a low-resolution ("augmentation") shape:

    TrainData/<DATASET>/processed/<shape>/mesh_low_res_v<V>.ply
    TrainData/<DATASET>/shapes.txt            one shape name per line
    TrainData/<DATASET>/name_map.tsv          shape, original file, class, split
    TrainData/<DATASET>/splits/{train,heldout}.txt

Shape names follow the TOSCA convention (letters + number, no padding):
    FAUST_r  tr_reg_042.off -> faust42      (subject = 42 // 10, pose = 42 % 10)
    SMAL_r   cougar_03.off  -> smalcougar3  ("smal" prefix: TOSCA already has dog/horse/wolf)
Splits are the usual ones of the shape-matching papers:
    FAUST_r  train = shapes 0..79, held out = 80..99 (subjects 8 and 9)
    SMAL_r   train = cow, dog, fox, lion, wolf (29), held out = cougar, hippo, horse (20)
Each mesh is checked: closed, manifold, one component, consistent winding. Coordinates are
written unchanged (float64).

    python scripts/real_shapes/prepare_inputs.py --src <folder with FAUST_r/ and SMAL_r/>
"""
from __future__ import annotations
import argparse, re, sys, os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
SMAL_TRAIN = ("cow", "dog", "fox", "lion", "wolf")
SMAL_TEST = ("cougar", "hippo", "horse")


def name_of(dataset: str, stem: str):
    if dataset == "FAUST_r":
        i = int(re.fullmatch(r"tr_reg_(\d+)", stem).group(1))
        return f"faust{i}", f"subject{i // 10}", ("train" if i < 80 else "heldout")
    cls, i = re.fullmatch(r"([a-z]+)_(\d+)", stem).groups()
    if cls not in SMAL_TRAIN + SMAL_TEST:
        raise ValueError(f"unknown SMAL_r class {cls}")
    return f"smal{cls}{int(i)}", cls, ("train" if cls in SMAL_TRAIN else "heldout")


def main() -> int:
    import trimesh
    from GenerateData.tosca_mesh.mesh_levels_lib import save_mesh
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="TrainData")
    args = ap.parse_args()
    for ds, n_expected in (("FAUST_r", 100), ("SMAL_r", 49)):
        offs = sorted((Path(args.src) / ds / "off").glob("*.off"))
        if len(offs) != n_expected:
            raise RuntimeError(f"{ds}: {len(offs)} OFF files, expected {n_expected}")
        out = Path(args.out) / ds
        rows = []
        for p in offs:
            shape, cls, split = name_of(ds, p.stem)
            m = trimesh.load(p, process=False)
            V = np.asarray(m.vertices, np.float64); F = np.asarray(m.faces, np.int64)
            e = np.sort(m.edges, axis=1); _, c = np.unique(e, axis=0, return_counts=True)
            ok = (m.is_watertight and m.is_winding_consistent and (c == 2).all()
                  and len(np.unique(F)) == len(V) and m.body_count == 1)
            if not ok:
                raise RuntimeError(f"{ds}/{p.name}: not a closed manifold single-component mesh")
            d = out / "processed" / shape
            for old in d.glob("mesh_low_res_*.ply"):
                old.unlink()
            save_mesh(d / f"mesh_low_res_v{len(V)}.ply", V, F)
            rows.append((shape, p.name, cls, split, len(V), len(F)))
        rows.sort(key=lambda r: (re.match(r"[a-z]+", r[0]).group(0), int(re.search(r"\d+$", r[0]).group(0))))
        (out / "shapes.txt").write_text("".join(r[0] + "\n" for r in rows))
        (out / "name_map.tsv").write_text("shape\toriginal_file\tclass\tsplit\tvertices\tfaces\n" +
                                          "".join("\t".join(map(str, r)) + "\n" for r in rows))
        (out / "splits").mkdir(exist_ok=True)
        for s in ("train", "heldout"):
            (out / "splits" / f"{s}.txt").write_text("".join(r[0] + "\n" for r in rows if r[3] == s))
        print(f"{ds}: {len(rows)} shapes -> {out}/processed  "
              f"(train {sum(r[3] == 'train' for r in rows)}, held out {sum(r[3] == 'heldout' for r in rows)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
