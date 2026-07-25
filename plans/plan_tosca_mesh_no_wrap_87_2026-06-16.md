# PLAN — TOSCA mesh-vertex: drop alpha-wrap, rebuild clean 87-shape dataset (2026-06-16)

## Decision
Alpha-wrap surfaces are rejected (for low-only shapes the geodesic VTP reference IS
the wrapped surface → GT computed on a distorted mesh). Rebuild a **no-wrap** dataset.

User choice: **"87 clean = keep 68 + add 19"**.

## Classification (current code, `_make_low_base`)
A shape is **clean (no-wrap)** iff it has a high-res base (decimate-from-high) OR its
low base is a single manifold component (`largest_frac >= 0.97` AND `nm_edges == 0`
AND `face_comps == 1`). Otherwise it needs alpha-wrap → **excluded**.

## Shapes
- **KEEP 68** = the 90-list minus the 22 wrap shapes.
- **DROP 22 wrap** (in-list): david7; gorilla 2,7,11,13,15,20; lioness 2,3,4,5,7,13,14,15,16 (all);
  seahorse 0,1,2,3,4,5 (all). lioness + seahorse have NO clean data anywhere → categories gone.
- **ADD 19 free clean**: cat10; horse 9,12,13,16; michael 9,10,11,12,13,14,15,16,17,18,19;
  victoria 19,24,25.
- **NEW 87** by animal: cat10 centaur6 david8 dog9 gorilla4 horse13 michael20 shark1 victoria13 wolf3.
  (No lioness, no seahorse. michael heavy at 23%.)

## Steps
1. [x] Classify all processed shapes; confirm 22 wrap / 19 free clean.
2. [x] Back up `tosca_mesh90_shapes.txt` (→ `*.OLD_2026-06-16.txt`); wrote
   `tosca_mesh87_clean_shapes.txt` (87 shapes + header).
3. [x] Deleted 57 dirs (22 wrap + 35 leftover) from `mesh_multilevel/`; 68 clean dirs kept.
4. [x] Built the 19 added shapes (butterfly, srun) — all `ok=1 fail=0`.
5. [x] Validated all 87 (mesh-only): **87/87 PASS, 0 non-manifold, sources pinned,
   normals in every level.** dirs == 87-list exactly.
6. [x] **Launched** geodesic GT on all 87 via `_launch_geodesic_87.sh` inside tmux
   session `geo87` (srun/shape, round-robin gipdeep12/9/7/10/6, num_sources=64
   current=64 time=24h). 36 running + 51 queued at launch; running jobs computing
   VTP cleanly (no crashes). Logs: `_mesh_geodesic_logs/<shape>.log`.

## Monitoring (geodesic, in progress)
- `squeue -u $USER | grep geo_`  (state) ; `tmux attach -t geo87`  (dispatcher)
- per-shape: `_mesh_geodesic_logs/<shape>.log`; output `gt_geodesic.npz` per level.
- Heavy shapes (L0~3.0–3.5M, may run longest): david3, horse8/9/12/13/16, shark0,
  victoria19, michael9-19, victoria24/25. Resumable (`current_sources` merge) if any time out.

## Code state
`mesh_levels_lib.py`: added `count_nonmanifold_edges`, `decimate_pro_manifold`;
extended `_make_low_base` wrap trigger (nm>0 / comps>1) + topology-preserving decimate.
Kept (inert for the clean dataset; improves any future wrap build). Not reverted.

## Notes / risks
- Geodesic is HEAVY (VTP: 1.78M ≈ 100s/src; clean-low-only L0 ≈ 3.48M heavier). 87×64 sources.
- Downstream (training patches / dataset+model configs) still reference dataset_90 — update
  later when training is wired (out of scope for this task: build + geodesic only).
