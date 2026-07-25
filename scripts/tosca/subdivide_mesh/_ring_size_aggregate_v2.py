"""Aggregate the per-shape EXACT ring-size histograms into dataset-wide statistics.

Histograms are exact and additive, so the aggregate max / percentiles / truncation
rates are EXACT over every vertex of every shape & level (no sampling).
"""
import argparse, glob, json
from pathlib import Path
import numpy as np

CANDS = [20, 22, 24, 28, 32, 36, 40, 44, 46, 48, 50, 56, 60, 64, 70, 72, 80, 85, 88,
         90, 96, 100, 104, 112, 120, 128, 136, 146, 152, 160, 176, 192]


def pct_from_hist(h, q):
    c = np.cumsum(h); tot = c[-1]
    return int(np.searchsorted(c, q / 100.0 * tot))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rings", nargs="+", type=int, default=[2, 3, 4])
    a = ap.parse_args()

    files = sorted(glob.glob(f"{a.in_dir}/*.json"))
    agg = {r: np.zeros(512, np.int64) for r in a.rings}
    per_level = {}          # (ring, level) -> hist
    worst = {r: [] for r in a.rings}
    shapes = []
    for f in files:
        d = json.loads(Path(f).read_text()); shapes.append(d["shape"])
        for lv, lvd in d["levels"].items():
            for r in a.rings:
                h = np.asarray(lvd["rings"][str(r)]["hist"], np.int64)
                agg[r] += h
                key = (r, str(lv))
                per_level.setdefault(key, np.zeros(512, np.int64))
                per_level[key] += h
                worst[r].append((lvd["rings"][str(r)]["max"], d["shape"], str(lv)))

    out = {"n_shapes": len(shapes), "shapes": shapes, "per_ring": {}, "per_ring_level": {}}
    print(f"=== EXACT ring-size stats over {len(shapes)} shapes, ALL vertices ===\n")
    for r in a.rings:
        h = agg[r]; n = int(h.sum())
        nz = np.nonzero(h)[0]
        mx = int(nz.max()); mn = int(nz.min())
        vals = np.arange(512)
        mean = float((h * vals).sum() / n)
        s = {"n_vertices": n, "max": mx, "min": mn, "mean": mean,
             "p50": pct_from_hist(h, 50), "p90": pct_from_hist(h, 90),
             "p95": pct_from_hist(h, 95), "p99": pct_from_hist(h, 99),
             "p99.9": pct_from_hist(h, 99.9), "p99.99": pct_from_hist(h, 99.99),
             "trunc_rate_at_cap": {}, "mean_frac_kept_at_cap": {}}
        for c in CANDS:
            s["trunc_rate_at_cap"][str(c)] = float(h[c + 1:].sum() / n)
            s["mean_frac_kept_at_cap"][str(c)] = float((h * np.minimum(vals, c)).sum() / (h * vals).sum())
        out["per_ring"][str(r)] = s
        top = sorted(worst[r], reverse=True)[:5]
        out["per_ring"][str(r)]["worst_shape_levels"] = [
            {"max": m, "shape": sh, "level": lv} for m, sh, lv in top]
        print(f"ring {r}: n={n:,}  MAX={mx}  p99.99={s['p99.99']} p99.9={s['p99.9']} "
              f"p99={s['p99']} p95={s['p95']} p90={s['p90']} p50={s['p50']} mean={mean:.1f}")
        print(f"   worst: " + ", ".join(f"{sh}/L{lv}={m}" for m, sh, lv in top))
    print()
    for r in a.rings:
        print(f"--- ring {r}: cap -> % patches truncated / mean % neighbours kept ---")
        s = out["per_ring"][str(r)]
        for c in CANDS:
            tr = s["trunc_rate_at_cap"][str(c)]; fk = s["mean_frac_kept_at_cap"][str(c)]
            if tr > 0 or c <= s["max"] + 8:
                print(f"   {c:>4}: {tr*100:8.4f}%   {fk*100:7.3f}%")
        print()
    # per-level maxima (does level depth change the tail?)
    for r in a.rings:
        row = []
        for lv in sorted({l for (rr, l) in per_level if rr == r}):
            h = per_level[(r, lv)]
            nm = lv.replace("level_ex*_v", "ex")
            row.append(f"{nm}:max={int(np.nonzero(h)[0].max())}")
            out["per_ring_level"][f"{r}_{lv}"] = {"max": int(np.nonzero(h)[0].max()),
                                                  "p99": pct_from_hist(h, 99)}
        print(f"ring {r} per-level max: " + "  ".join(row))
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
