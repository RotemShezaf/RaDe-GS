"""VALID-neighbour-count statistics on the generated patches.

The geo-cap (`_model_cap_indices`) sorts invalid/padding rows LAST and keeps the closest
`model_max`. So it only ever discards a VALID neighbour when valid_count > model_cap.
=> the MODEL cap must be chosen from the VALID-count distribution, NOT the ring-size
distribution (ring size drives the SAVED cap only).

Valid row  <=>  source-geodesic column (last of the 5) != mask_constant.
Samples many contiguous BLOCKS spread across each per-animal file (strided single-row
reads over NFS are pathologically slow; blocks are fast AND cover all shapes/levels).
"""
import argparse, json
from pathlib import Path
import numpy as np

ENTRY = 5
MAXBIN = 512


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--caps", required=True, help="ring:savedcap,... e.g. 2:59,3:119,4:200")
    ap.add_argument("--blocks", type=int, default=120)
    ap.add_argument("--block_rows", type=int, default=1500)
    ap.add_argument("--mask", type=float, default=-10.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    caps = {int(k): int(v) for k, v in (s.split(":") for s in a.caps.split(","))}
    root = Path(a.root)
    animals = sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("_"))
    out = {"root": a.root, "per_ring": {}}

    for ring, cap in sorted(caps.items()):
        hist = np.zeros(MAXBIN, np.int64)
        per_animal = {}
        for an in animals:
            f = sorted((root / an).glob(f"gaussian_examples_ring{ring}_n*.npy"))
            if not f:
                continue
            arr = np.load(f[0], mmap_mode="r")
            n = arr.shape[0]
            nb = min(a.blocks, max(1, n // a.block_rows))
            starts = np.linspace(0, max(0, n - a.block_rows), nb).astype(int)
            vs = []
            for s in starts:
                ch = np.asarray(arr[s:s + a.block_rows, :cap * ENTRY])
                ch = ch.reshape(len(ch), cap, ENTRY)
                v = (ch[:, :, 4] != a.mask).sum(1)
                vs.append(v)
            v = np.concatenate(vs)
            hist += np.bincount(np.clip(v, 0, MAXBIN - 1), minlength=MAXBIN)
            per_animal[an] = {"max": int(v.max()), "mean": float(v.mean()), "n": int(v.size)}
            print(f"  ring{ring} {an:9s} valid: max={int(v.max()):3d} mean={v.mean():5.1f} "
                  f"p99={np.percentile(v,99):5.1f} (n={v.size:,})", flush=True)
        vals = np.arange(MAXBIN)
        tot = int(hist.sum())
        c = np.cumsum(hist)
        def pct(q): return int(np.searchsorted(c, q / 100.0 * tot))
        nz = np.nonzero(hist)[0]
        s = {"saved_cap": cap, "n_sampled": tot, "max": int(nz.max()),
             "mean": float((hist * vals).sum() / tot),
             "p50": pct(50), "p90": pct(90), "p95": pct(95), "p99": pct(99),
             "p99.9": pct(99.9), "p99.99": pct(99.99),
             "per_animal": per_animal, "trunc_rate_at_model_cap": {},
             "mean_frac_valid_kept": {}}
        cands = [16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80, 83, 88, 96, 104, 112, 120, 128, cap]
        for m in sorted(set(x for x in cands if x <= cap)):
            s["trunc_rate_at_model_cap"][str(m)] = float(hist[m + 1:].sum() / tot)
            s["mean_frac_valid_kept"][str(m)] = float(
                (hist * np.minimum(vals, m)).sum() / max((hist * vals).sum(), 1))
        out["per_ring"][str(ring)] = s
        print(f"  ring{ring} AGG: n={tot:,} MAX={s['max']} p99.99={s['p99.99']} p99.9={s['p99.9']} "
              f"p99={s['p99']} p95={s['p95']} p90={s['p90']} p50={s['p50']} mean={s['mean']:.1f}\n", flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("=== VALID-count truncation at candidate MODEL caps ===")
    for ring in sorted(caps):
        s = out["per_ring"][str(ring)]
        print(f"\nring{ring} (saved={s['saved_cap']}, max valid={s['max']}):")
        print("   model_cap : % patches losing VALID nbrs : mean % of valid kept")
        for m, tr in s["trunc_rate_at_model_cap"].items():
            fk = s["mean_frac_valid_kept"][m]
            print(f"   {int(m):>9} : {tr*100:10.4f}%              {fk*100:7.3f}%")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
