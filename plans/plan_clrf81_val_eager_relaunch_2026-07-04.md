# Plan — clrf-81 tight trainings: val-eager loader fix + resume-relaunch on fast nodes

**Date:** 2026-07-04
**Branch:** feat/geodesic-neighbors
**Related:** [report_clrf81_geodesic_pe_2026-06-30.md](report_clrf81_geodesic_pe_2026-06-30.md),
`scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_tight/README.md`
**Status:** DONE — fix applied, 4 jobs relaunched & RUNNING (see report section below)

## Trigger
User reported the clrf-81 tight trainings as slow ("disk calls"), opened
`checkpoints/subdivide_mesh/tosca_mm_clrf_81_tight_geo_ring3_2layer/train.log`
(~74 min/epoch). Asked to (1) fix, (2) kill current jobs, (3) relaunch 4 as
2×gipdeep9 + 2×gipdeep10 (2 GPUs each).

## Diagnosis (evidence)
Per-epoch train/val timings captured from the 4 tmux sessions:

| Job | Node (GPU) | Train | Val | Epoch |
|-----|-----------|-------|-----|-------|
| gr3 | gipdeep11 (A40, alone) | 26:24 (5.59 it/s) | 6:25 | ~33 min |
| gr4 | gipdeep9 (A40, alone) | 27:22 (5.39 it/s) | 6:38 | ~34 min |
| gr3_2L | **gipdeep6 (1080ti, shared)** | 60:07 (2.46 it/s) | 13:40 | ~74 min |
| nr4 | **gipdeep6 (1080ti, shared)** | 3:07:29 (1.27 s/it) | 15:00 | ~3.4 hr |

- The slow runs were the two that **shared gipdeep6** (old **1080ti** GPUs, 32
  cores, 128 GB). The two on A40 nodes ran identical code 2–7× faster.
- **Train data is loaded eager (into RAM)**; only **validation uses
  `lazy_loading=True` (NFS mmap)** — the only genuine per-item disk-call path.
  On the fast nodes val runs at ~train it/s, so NFS mmap is **not** the dominant
  cost. Root cause = slow GPU node + 2-jobs-per-node contention, not a disk bug.
- Storage: `TrainData` is on NFS (`132.68.39.207:/nfs_homes`). Fast nodes have
  505 GB (gipdeep9) / 1 TB (gipdeep10) RAM — plenty for eager val.

## Decisions (user)
1. **Fix = make validation eager** (remove the NFS-mmap per-item reads) as cheap
   insurance for 2-jobs-per-node, then relaunch on the fast nodes.
2. **Resume from checkpoints** (`--resume`). Best-model epochs: gr3=22, gr4=79,
   gr3_2L=38, nr4=11 → resume from 23/80/39/12 to 100 (early-stop patience 20).
3. Write this plan + a final report.

## Steps
1. [x] Diagnose (above).
2. [x] **Code fix**: `models/train_gaussian_patch_transformer.py` — val_dataset
   `lazy_loading=True → False` (+ comment + log line). Confirmed in logs:
   `Loaded ring N: ... (eager ... torch.float32)` now printed for the val copy.
3. [x] **Kill** stale tmux train sessions (SLURM jobs already dead — squeue was 0).
4. [x] **Relaunch** with `--resume`, 2 jobs/node (all RUNNING):
   - gipdeep9 (A40): c81_gr4 (90876) + c81_gr3 (90877)
   - gipdeep10 (A6000): c81_gr32L (90875) + c81_nr4 (90878)
   - Each `--gpus 1 --cpus 6`; 2 GPUs + 12 cores per node.
5. [x] Verified resume epochs (81/24/40/13) + ~13× / ~3.4× speedups (see report).

## Final report (2026-07-04)
All 4 jobs relaunched, resumed at the correct epochs, and are training at full
speed on the fast nodes. Val-eager confirmed active (`Loaded ring N: … (eager …
torch.float32)` now printed for the val copy; startup does one extra sequential
ring load instead of per-item NFS reads).

| Job | JobID | Node (GPU) | Resumed at | Old it/s (node) | New it/s | Speedup |
|-----|-------|-----------|-----------|-----------------|----------|---------|
| gr4 | 90876 | gipdeep9 (A40) | ep 81/100 | 5.39 (A40 alone) | 6.00 | — |
| gr3 | 90877 | gipdeep9 (A40) | ep 24/100 | 5.59 (A40 alone) | 7.48 | — |
| gr3_2L | 90875 | gipdeep10 (A6000) | ep 40/100 | 2.46 (1080ti) | 8.49 | ~3.4× |
| nr4 | 90878 | gipdeep10 (A6000) | ep 13/100 | 0.79 (1080ti) | 10.36 | ~13× |

- Per-epoch train time dropped from ~74 min (gr3_2L) / ~3.4 hr (nr4) on gipdeep6
  to ~12–21 min on the A6000; the A40 pair runs ~19–21 min.
- **2 jobs/node caused no contention** — throughput ≥ the old "alone on A40"
  numbers. Root cause of the original slowness was the gipdeep6 **1080ti GPU**,
  not disk I/O. The val-eager change is a clean latent-NFS win regardless.
- Attach: `tmux attach -t train_c81_{gr4,gr3,gr3_2L,nr4}`.

## Risks / notes
- Eager val doubles the resident ring (train + val copies) — acceptable on these
  nodes. If ever run on a small-RAM node, revert or gate behind a flag.
- Resume restores optimizer LR from the checkpoint; no LR override applied.
- Relaunch reuses the existing `*_tmux.sh` wrappers with `--node` + `--extra "--resume"`.
