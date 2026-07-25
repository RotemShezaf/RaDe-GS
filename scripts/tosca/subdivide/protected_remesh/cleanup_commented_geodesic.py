#!/usr/bin/env python3
"""Cleanup geodesic data for COMMENTED sweeps in tosca_all_ncc_3d.txt.

DRY-RUN by default: builds a manifest (paths + sizes) of the `geodesic_distance*`
dirs that WOULD be deleted.  `--execute --yes` actually removes them.

What gets removed (per commented sweep): every directory named `geodesic_distance*`
directly under the sweep dir.  That single set captures ALL geodesic artifacts the
user asked to delete — `embedded_mesh/` (lives inside geodesic_distance/), the
`*.vtp` / `*.npy` per-source fields, the merged `*.npz` (gt_geodesic etc.), the
`mesh_batch_cache/`, AND the sibling `geodesic_distance_*mmp_debug/` dirs.

GUARDRAILS (never touched):
  - point_cloud/ (trained Gaussians), recon.ply, chkpnt*, *.log, input.ply, *.json
    — they are SIBLINGS of geodesic_distance/, never inside it, so deleting only
    geodesic_distance* dirs leaves them intact.
  - any sweep that is ACTIVE (uncommented) in tosca_all_ncc_3d.txt.
  - any sweep listed (SAVE or FALLBACK) in tosca_*_ncc_3d_new.txt / _sdf.txt.
"""
from __future__ import annotations
import argparse, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path("/home/rotem.shezaf/RaDe-GS")
SRC_DIR = ROOT / "DataSets/configs/tosca/subdivide/gaussian_sources"
ALL_TXT = SRC_DIR / "tosca_all_ncc_3d.txt"
SWEEP_RE = re.compile(r"(/home/\S+?/ncc_3d_texture/[a-z]+[0-9]+/[^/]+/light_0/sweep_[^\s/]+)")


def paths_in(txt: Path, commented: bool | None):
    """Yield sweep paths from a sources file.
    commented=True  → only lines starting with '#'
    commented=False → only active (non-#) lines
    commented=None  → both."""
    if not txt.exists():
        return
    for ln in txt.read_text().splitlines():
        s = ln.strip()
        if not s:
            continue
        is_c = s.startswith("#")
        if commented is True and not is_c:
            continue
        if commented is False and is_c:
            continue
        m = SWEEP_RE.search(s)
        if m:
            yield m.group(1)


def dir_size_bytes(p: Path) -> int:
    try:
        out = subprocess.run(["du", "-sb", str(p)], capture_output=True, text=True, timeout=120)
        return int(out.stdout.split()[0]) if out.returncode == 0 else 0
    except Exception:
        return 0


def human(n: int) -> str:
    for u in ["B", "K", "M", "G", "T"]:
        if n < 1024:
            return f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}P"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=str(ALL_TXT))
    ap.add_argument("--manifest", default=str(ROOT / "plans/cleanup_manifest_2026-06-24.txt"))
    ap.add_argument("--execute", action="store_true", help="actually delete (default: dry-run)")
    ap.add_argument("--yes", action="store_true", help="required with --execute to confirm")
    args = ap.parse_args()
    src = Path(args.sources)

    # protected = active sweeps + everything in the save lists (new + sdf), both tiers
    protected = set(paths_in(src, commented=False))
    for lst in sorted(SRC_DIR.glob("tosca_*_ncc_3d_new.txt")) + sorted(SRC_DIR.glob("tosca_*_ncc_3d_sdf.txt")):
        protected |= set(paths_in(lst, commented=None))

    commented = list(dict.fromkeys(paths_in(src, commented=True)))  # dedup, keep order

    rows, total, n_dirs, skipped_protected, missing = [], 0, 0, [], []
    for sw in commented:
        if sw in protected:
            skipped_protected.append(sw)
            continue
        swp = Path(sw)
        if not swp.exists():
            missing.append(sw)
            continue
        geo_dirs = sorted(d for d in swp.glob("geodesic_distance*") if d.is_dir())
        if not geo_dirs:
            rows.append((sw, [], 0))
            continue
        sz = 0
        targets = []
        for d in geo_dirs:
            b = dir_size_bytes(d)
            sz += b
            targets.append((str(d), b))
            n_dirs += 1
        total += sz
        rows.append((sw, targets, sz))

    # write manifest
    L = [f"# Cleanup manifest — geodesic data for COMMENTED sweeps",
         f"# generated: {time.strftime('%Y-%m-%d %H:%M:%S')}  (DRY-RUN — nothing deleted)",
         f"# sources: {src}",
         f"# commented sweeps parsed: {len(commented)}  ·  with deletable geodesic: "
         f"{sum(1 for _,t,_ in rows if t)}  ·  protected-skipped: {len(skipped_protected)}  ·  "
         f"missing-on-disk: {len(missing)}",
         f"# TOTAL to free: {human(total)} across {n_dirs} dirs", ""]
    for sw, targets, sz in rows:
        if not targets:
            L.append(f"[no geodesic data] {sw}")
            continue
        L.append(f"[{human(sz)}] {sw}")
        for d, b in targets:
            L.append(f"    rm -rf  {d}    # {human(b)}")
    if skipped_protected:
        L.append("\n# PROTECTED (skipped — active or in a save list):")
        L += [f"#   {s}" for s in skipped_protected]
    if missing:
        L.append("\n# MISSING ON DISK (commented but sweep dir absent):")
        L += [f"#   {s}" for s in missing]
    Path(args.manifest).write_text("\n".join(L) + "\n")

    print(f"commented={len(commented)}  deletable_sweeps={sum(1 for _,t,_ in rows if t)}  "
          f"dirs={n_dirs}  total={human(total)}  protected_skipped={len(skipped_protected)}  "
          f"missing={len(missing)}")
    print(f"manifest -> {args.manifest}")

    if args.execute:
        if not args.yes:
            print("\nREFUSING to delete: pass --yes with --execute to confirm.", file=sys.stderr)
            return 2
        deleted = 0
        for sw, targets, _ in rows:
            for d, _b in targets:
                shutil.rmtree(d, ignore_errors=True)
                deleted += 1
        print(f"DELETED {deleted} geodesic dirs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
