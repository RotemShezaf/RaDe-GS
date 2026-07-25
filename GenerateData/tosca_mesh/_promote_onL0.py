"""Promote already-computed onL0/ meshes (from the snap run) INTO PLACE:
back up the level's original mesh.ply -> mesh.orig.ply (+ normals.npz ->
normals.orig.npz) ONCE, move onL0/mesh.ply -> mesh.ply, onL0/normals.npz ->
normals.npz, then remove the onL0/ dir.  Validates vertex count from the dir name
before promoting (skips truncated/partial files).  Idempotent: a level that
already has mesh.orig.ply is left as-is (already promoted/snapped).

Usage: python -m GenerateData.tosca_mesh._promote_onL0
"""
import glob, re, shutil
from pathlib import Path
import trimesh


def main():
    root = Path("TrainData/TOSCA/mesh_multilevel")
    promoted = skipped = 0
    bad = []
    for onl0_mesh in sorted(glob.glob(str(root / "*/level_*/onL0/mesh.ply"))):
        ld = Path(onl0_mesh).parent.parent                   # the level dir
        if (ld / "mesh.orig.ply").exists():                  # already promoted/snapped
            shutil.rmtree(ld / "onL0", ignore_errors=True)
            skipped += 1
            continue
        mexp = re.search(r"_v(\d+)$", ld.name)
        exp = int(mexp.group(1)) if mexp else None
        try:
            nv = len(trimesh.load(onl0_mesh, process=False).vertices)
        except Exception as e:
            bad.append((ld.name, f"load-fail:{e}")); continue
        if exp is not None and nv != exp:
            bad.append((ld.name, f"vcount {nv}!={exp}")); continue
        shutil.copy(ld / "mesh.ply", ld / "mesh.orig.ply")
        if (ld / "normals.npz").exists() and not (ld / "normals.orig.npz").exists():
            shutil.copy(ld / "normals.npz", ld / "normals.orig.npz")
        shutil.move(onl0_mesh, str(ld / "mesh.ply"))
        if (ld / "onL0" / "normals.npz").exists():
            shutil.move(str(ld / "onL0" / "normals.npz"), str(ld / "normals.npz"))
        shutil.rmtree(ld / "onL0", ignore_errors=True)
        promoted += 1

    print(f"promoted={promoted}  already_done_skipped={skipped}  bad={len(bad)}")
    for name, why in bad:
        print(f"  BAD {name}: {why}")


if __name__ == "__main__":
    main()
