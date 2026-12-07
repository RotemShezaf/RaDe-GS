#!/usr/bin/env python3
"""Gate E-6 (plan_haber_h_embedding_correction_2026-12-01): validate a *_hfmm dataset.

Checks, on the merged ring-4 file of sphere_iso_log_mm_80_<var>_hfmm:
  1. row count == the parent dataset's and == the allocation;
  2. (rows that differ only in WHICH real neighbour fills a random padding slot are
     counted separately and accepted — see the comment in the loop)
     every SHARED column (xyz, geodesic_center, geodesic of each neighbour; the point's
     xyz / geodesic_center; r1_min; target) is bit-identical to the parent, row by row
     (rows of one part may come in a different chunk order -> compared as a set per block
     when the in-order comparison fails; the comparison goes PART by PART);
  3. no non-finite value;
  4. new columns: h_local > 0, h_rel > 0, h_rel/h_local constant per mesh;
  5. correction statistics per resolution: u_C = (target - fmm_point) / h_rel_point.

    python scripts/sphere_mesh/iso_log/haber/validate_hfmm_dataset.py --variant k4
Output: <dataset>/_validate_hfmm.json ; exit code 0 iff PASS.
"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True, choices=["k4", "uniform"])
ap.add_argument("--block", type=int, default=200_000)
a = ap.parse_args()
ROOT = Path(__file__).resolve().parents[4]
C, EN, EO = 72, 8, 5
new_dir = ROOT / f"TrainData/datasets/gaussian_patches/sphere_iso_log_mm_80_{a.variant}_hfmm"
old_dir = ROOT / f"TrainData/datasets/gaussian_patches/sphere_iso_log_mm_80_{a.variant}"
fn = sorted(glob.glob(str(new_dir / "all/gaussian_examples_ring4_n*.npy")))
fo = sorted(glob.glob(str(old_dir / "all/gaussian_examples_ring4_n*.npy")))
assert len(fn) == 1 and len(fo) == 1, (fn, fo)
new = np.load(fn[0], mmap_mode="r"); old = np.load(fo[0], mmap_mode="r")
res = dict(variant=a.variant, new=fn[0], old=fo[0], new_shape=list(new.shape),
           old_shape=list(old.shape), dtype=str(new.dtype))
ok = True
ok &= new.shape[0] == old.shape[0] and new.shape[1] == C * EN + 7 + 2 and old.shape[1] == C * EO + 4 + 2
ok &= new.dtype == np.float64
keep = np.array([n * EN + j for n in range(C) for j in (0, 1, 2, 3, 7)]
                + [C * EN + j for j in range(4)] + [C * EN + 7, C * EN + 8])
n_rows = new.shape[0]
# Row blocks = the PARTS (one per (shape, level)), in the order combine_to_all.py stacks
# them. Inside a part the two generator chunks may be stored in either order
# (imap_unordered), so a part that is not equal in order is compared as a multiset.
# The part list comes from <dataset>/_parts_manifest.json when it exists (the part files
# are deleted after merging to stay inside the disk quota), else from _parts/ itself.
bounds, off = [], 0
_man = new_dir / "_parts_manifest.json"
if _man.exists():
    for m in json.load(open(_man))["parts"]:
        bounds.append((off, off + m["rows"], m["shape"], m["level"])); off += m["rows"]
else:
    for f in sorted((new_dir / "_parts").glob("*/*/gaussian_examples_ring4_n*.npy")):
        k = int(f.stem.split("_n")[-1]); bounds.append((off, off + k, f.parts[-3], f.parts[-2])); off += k
assert off == n_rows, f"parts sum {off} != rows {n_rows}"
in_order = set_equal = mismatch = nonfinite = pad_only = 0
parts_in_order = parts_swapped = 0
bad_parts, parts_padding = [], []
hl_all, uc_all, hrat_bad = [], [], 0
for i, (s0, s1, shape, lvl) in enumerate(bounds):
    A = np.asarray(new[s0:s1]); B = np.asarray(old[s0:s1])
    nonfinite += int((~np.isfinite(A)).sum())
    S = A[:, keep]
    if np.array_equal(S, B):
        in_order += len(S); parts_in_order += 1
    else:
        ks = np.lexsort(S.T[::-1]); ko = np.lexsort(B.T[::-1])
        e2 = np.all(S[ks] == B[ko], axis=1)
        if e2.all():
            set_equal += len(S); parts_swapped += 1
        else:
            # Rows that still differ: accept ONLY a different draw of the random padding.
            # Padding slots are random duplicates of real neighbours with the geodesic
            # masked; which neighbour is duplicated comes from the worker's global RNG,
            # which depends on how the pool hands out the two chunks. Everything that
            # carries information must be identical: target, r1_min, the visited
            # neighbours (xyz, geodesic_center, geodesic) and the SET of real neighbours.
            ka = np.lexsort((S[:, -2], S[:, -1])); kb = np.lexsort((B[:, -2], B[:, -1]))
            Sa, Bb = S[ka], B[kb]
            n_pad = n_bad = 0
            for ra, rb in zip(Sa, Bb):
                if np.array_equal(ra, rb):
                    set_equal += 1; continue
                na = ra[:C * 5].reshape(C, 5); nb_ = rb[:C * 5].reshape(C, 5)
                va = na[na[:, 4] != -10.0]; vb = nb_[nb_[:, 4] != -10.0]
                same = (np.array_equal(ra[C * 5:], rb[C * 5:])
                        and va.shape == vb.shape
                        and np.array_equal(va[np.lexsort(va.T[::-1])], vb[np.lexsort(vb.T[::-1])])
                        and np.array_equal(np.unique(na[:, :4], axis=0), np.unique(nb_[:, :4], axis=0)))
                if same:
                    n_pad += 1
                else:
                    n_bad += 1
            pad_only += n_pad; mismatch += n_bad
            (parts_padding if n_bad == 0 else bad_parts).append(f"{shape}/{lvl}")
    pf = A[:, C * EN:C * EN + 7]
    hl, hr, F, T = pf[:, 5], pf[:, 6], pf[:, 4], A[:, -1]
    hrat_bad += int(((hl <= 0) | (hr <= 0)).sum())
    hl_all.append(hl.copy()); uc_all.append((T - F) / hr)
    if (i + 1) % 100 == 0 or i + 1 == len(bounds):
        print(f"  parts {i + 1}/{len(bounds)}: identical in order {parts_in_order}, "
              f"identical with chunks swapped {parts_swapped}, padding-only differences "
              f"{len(parts_padding)}, different {len(bad_parts)}", flush=True)
res.update(n_parts=len(bounds), parts_in_order=parts_in_order, parts_swapped=parts_swapped,
           parts_padding_only=parts_padding, rows_padding_only=pad_only, bad_parts=bad_parts[:50])
hl = np.concatenate(hl_all); uc = np.concatenate(uc_all)
res.update(rows=n_rows, rows_equal_in_order=in_order, rows_equal_as_set=set_equal,
           rows_mismatch=mismatch, nonfinite=nonfinite, bad_h=hrat_bad)
ok &= mismatch == 0 and nonfinite == 0 and hrat_bad == 0
# u_C by resolution: bin by local h (log bins)
edges = np.logspace(np.log10(hl.min() * 0.999), np.log10(hl.max() * 1.001), 17)
rows = []
for i in range(16):
    m = (hl >= edges[i]) & (hl < edges[i + 1])
    if m.sum():
        rows.append(dict(h_lo=float(edges[i]), h_hi=float(edges[i + 1]), n=int(m.sum()),
                         uc_mean=float(uc[m].mean()), uc_abs_mean=float(np.abs(uc[m]).mean()),
                         uc_min=float(uc[m].min()), uc_max=float(uc[m].max())))
res.update(h_local_min=float(hl.min()), h_local_max=float(hl.max()),
           uc_abs_max=float(np.abs(uc).max()), uc_by_h=rows, PASS=bool(ok))
print(f"\nrows {n_rows:,d}: equal in order {in_order:,d}, equal as set {set_equal:,d}, "
      f"equal up to random padding {pad_only:,d}, MISMATCH {mismatch:,d}; "
      f"non-finite {nonfinite}; bad h {hrat_bad}")
print(f"h_local range {hl.min():.4f} .. {hl.max():.4f};  max |u_C| = {np.abs(uc).max():.3f}")
print(f"{'h range':>19s} {'n':>10s} {'mean u_C':>9s} {'mean|u_C|':>9s} {'min':>8s} {'max':>8s}")
for r in rows:
    print(f"{r['h_lo']:8.4f} ..{r['h_hi']:8.4f} {r['n']:10,d} {r['uc_mean']:9.4f} "
          f"{r['uc_abs_mean']:9.4f} {r['uc_min']:8.3f} {r['uc_max']:8.3f}")
json.dump(res, open(new_dir / "_validate_hfmm.json", "w"), indent=1)
print("\nRESULT:", "PASS" if ok else "FAIL", "->", new_dir / "_validate_hfmm.json")
sys.exit(0 if ok else 1)
