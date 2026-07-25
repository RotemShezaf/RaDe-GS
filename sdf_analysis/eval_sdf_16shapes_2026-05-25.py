"""
Evaluate Mode A K=2 + floater recovery SDF predictions across 16 valid TOSCA shapes.
GT SDF computed on-the-fly from raw .off files via trimesh.

Usage:
    python sdf_analysis/eval_sdf_16shapes_2026-05-25.py
"""
import os, sys
import numpy as np
from pathlib import Path
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from plyfile import PlyData
except ImportError:
    raise SystemExit("pip install plyfile")

try:
    import trimesh
except ImportError:
    raise SystemExit("pip install trimesh")

TOSCA_BASE = Path("/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture")
OFF_BASE   = Path("/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/matlab/high_res_off_files")
PLY_REL    = "point_cloud/iteration_45000"
SUFFIX     = "mode_a_k2_rec"
BASELINE   = "mode_a_k2"

SHAPES = [
    ("cat0",      "high_res_subdivide_butterfly_3", "sweep_u16"),
    ("cat0",      "high_res_subdivide_butterfly_3", "sweep_u17"),
    ("cat2",      "high_res_subdivide_butterfly_3", "sweep_u20"),
    ("centaur0",  "high_res_subdivide_butterfly_3", "sweep_u17"),
    ("centaur0",  "high_res_subdivide_butterfly_3", "sweep_u8"),
    ("centaur5",  "high_res_subdivide_butterfly_3", "sweep_u14"),
    ("centaur5",  "high_res_subdivide_butterfly_3", "sweep_u19"),
    ("david0",    "high_res_subdivide_butterfly_3", "sweep_u17"),
    ("dog0",      "high_res_subdivide_butterfly_3", "sweep_u15"),
    ("dog0",      "high_res_subdivide_butterfly_3", "sweep_u17"),
    ("horse0",    "high_res_subdivide_butterfly_3", "sweep_u8"),
    ("horse10",   "high_res_subdivide_butterfly_3", "sweep_u14"),
    ("michael2",  "high_res_subdivide_butterfly_3", "sweep_u14"),
    ("michael2",  "high_res_subdivide_butterfly_3", "sweep_u17"),
    ("victoria0", "high_res_subdivide_butterfly_3", "sweep_u15"),
    ("wolf0",     "high_res_subdivide_butterfly_4", "sweep_u8"),
]

_gt_cache: dict[str, np.ndarray] = {}

def get_gt_sdf(shape: str, centers: np.ndarray) -> np.ndarray:
    if shape not in _gt_cache:
        off_path = OFF_BASE / f"{shape}.off"
        if not off_path.exists():
            # wolf0 → might need different name
            candidates = list(OFF_BASE.glob(f"{shape}*.off"))
            if not candidates:
                raise FileNotFoundError(f"No .off file for {shape} in {OFF_BASE}")
            off_path = candidates[0]
        print(f"  Loading GT mesh: {off_path.name} ...", flush=True)
        mesh = trimesh.load(str(off_path), process=False)
        # trimesh.proximity.signed_distance returns positive inside (opposite our convention)
        raw = trimesh.proximity.signed_distance(mesh, centers.astype(np.float64))
        _gt_cache[shape] = -raw.astype(np.float64)   # negate: neg=inside, pos=outside
    else:
        # centers differ per sweep — can't cache across sweeps for same shape
        off_path = OFF_BASE / f"{shape}.off"
        if not off_path.exists():
            candidates = list(OFF_BASE.glob(f"{shape}*.off"))
            off_path = candidates[0]
        mesh = trimesh.load(str(off_path), process=False)
        raw = trimesh.proximity.signed_distance(mesh, centers.astype(np.float64))
        _gt_cache[shape] = -raw.astype(np.float64)
    return _gt_cache[shape]


def evaluate_ply(ply_path: Path, shape: str):
    if not ply_path.exists():
        return None
    ply = PlyData.read(str(ply_path))
    v = ply['vertex']
    centers = np.stack([np.array(v['x']), np.array(v['y']), np.array(v['z'])], axis=1).astype(np.float64)
    sdf_pred = np.array(v['sdf'], dtype=np.float64)

    sdf_gt = get_gt_sdf(shape, centers)
    assert len(sdf_gt) == len(sdf_pred)

    n = len(sdf_pred)
    n_inf = (~np.isfinite(sdf_pred)).sum()
    mask = np.isfinite(sdf_pred) & np.isfinite(sdf_gt)
    sdf_p = sdf_pred[mask]; sdf_g = sdf_gt[mask]
    rmse = float(np.sqrt(np.mean((sdf_p - sdf_g)**2)))
    mae  = float(np.mean(np.abs(sdf_p - sdf_g)))
    r, _ = pearsonr(sdf_p, sdf_g)
    sign = float(100.0 * (np.sign(sdf_p) == np.sign(sdf_g)).mean())
    return dict(n=n, float_pct=100*n_inf/n, rmse=rmse, mae=mae, pearson=float(r), sign=sign)


def main():
    rows_rec  = []
    rows_base = []

    print(f"\n{'Shape':<14} {'Sweep':<12} {'N':>7} | "
          f"{'f%':>5} {'RMSE':>8} {'MAE':>8} {'pear':>7} {'sign%':>6} | "
          f"{'f%_base':>7} {'RMSE_base':>10} {'delta_rmse':>11}")
    print("-" * 100)

    for shape, subdiv, sweep in SHAPES:
        sweep_dir = TOSCA_BASE / shape / subdiv / "light_0" / sweep / PLY_REL
        rec_ply  = sweep_dir / f"centers_sdf_{SUFFIX}.ply"
        base_ply = sweep_dir / f"centers_sdf_{BASELINE}.ply"

        print(f"{shape:<14} {sweep:<12}", end=" ", flush=True)

        m_rec  = evaluate_ply(rec_ply,  shape)
        m_base = evaluate_ply(base_ply, shape)

        if m_rec is None:
            print("  [MISSING rec PLY]")
            continue

        rows_rec.append(m_rec)
        base_str = ""
        delta_str = ""
        if m_base is not None:
            rows_base.append(m_base)
            delta = m_rec['rmse'] - m_base['rmse']
            delta_str = f"{delta:+.4f}"
            base_str  = f"{m_base['float_pct']:>7.1f} {m_base['rmse']:>10.4f}"

        print(f"  n={m_rec['n']:>7} | "
              f"{m_rec['float_pct']:>5.1f} {m_rec['rmse']:>8.4f} {m_rec['mae']:>8.4f} "
              f"{m_rec['pearson']:>7.4f} {m_rec['sign']:>6.1f} | "
              f"{base_str} {delta_str}")

    if rows_rec:
        print("-" * 100)
        agg = lambda key: np.mean([r[key] for r in rows_rec])
        print(f"{'MEAN (rec)':<28} "
              f"f%={agg('float_pct'):.1f}  RMSE={agg('rmse'):.4f}  "
              f"MAE={agg('mae'):.4f}  pearson={agg('pearson'):.4f}  sign={agg('sign'):.1f}%")
        if rows_base:
            agg_b = lambda key: np.mean([r[key] for r in rows_base])
            print(f"{'MEAN (baseline)':<28} "
                  f"f%={agg_b('float_pct'):.1f}  RMSE={agg_b('rmse'):.4f}  "
                  f"MAE={agg_b('mae'):.4f}  pearson={agg_b('pearson'):.4f}  sign={agg_b('sign'):.1f}%")


if __name__ == "__main__":
    main()
