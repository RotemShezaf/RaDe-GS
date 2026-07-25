#!/usr/bin/env bash
# ============================================================================
# TOSCA Benchmark Sweep — Round 12
# ============================================================================
# 6 configs per animal (17 shapes × 6 = 102 configs)
# ALL configs use --resolution 2 (half-resolution training).
#
# Config format:
#   "target_shape  name  bpsf  mop  lmvg  ldist  dgt  ldn  ldssim  psa  pd  pmst"
#   (all configs implicitly use --lambda_multi_view_ncc 0.3 and --resolution 2)
#
# Naming: _ac through _ah (continuing from R11's _t through _ab)
#
# Key design rationale (based on R1-R11 analysis, all 391 runs):
#
#   RESOLUTION EFFECT (-r 2):
#   - Reduces GS count ~1.5-2.5× vs full resolution.
#   - Shapes with OOS-high GS at full res (centaurs ~300K, horses ~220K)
#     become IN-RANGE at half res (~100-130K) → unlocks best hyperparams!
#   - Shapes already in-range at full res need lower mop to compensate.
#
#   UNIVERSAL RULES:
#   - ldist=0.10 is CATASTROPHIC for all shapes (PSNR drops 5-15 dB) — never use
#   - ldssim=0.2 hurts g2s_max on cat0 — avoid
#   - psa ONLY helps david0 and dog0; catastrophic elsewhere
#   - ldn=0.01 best for PSNR; ldn=0.015-0.02 sometimes helps g2s_max shape-specifically
#   - lmvg=2.0 consistently helps g2s_max and MSD across most shapes
#   - mvncc=0.3 fixed baseline
#
#   PER-SHAPE STRATEGIES:
#   - cat0: sw6 baseline almost at target (g2s=5.06); push chamfer 0.109→0.10 via lmvg=2.0
#   - cat2: hard shape; keep pd=0.05 (pd=0.15 kills GS); explore lmvg=2.0
#   - centaurs: use low mop (0.40-0.50) — gives ~100-150K at -r2 (in range!)
#   - david0: psa=5 + pd=0.15 + mop=0.45-0.50 is the winning combo; try lmvg=2.0
#   - dog0: psa=3 + mop=0.35-0.40; g2s already near target (5.48); push chamfer
#   - gorillas: gorilla5 sw6-like; gorilla8 very low mop=0.15-0.20 needed for -r2
#   - horses: low mop=0.25-0.30 at -r2 brings sw-class configs into range
#   - michaels: mic0/mic16 lmvg=2.0; mic2 needs low mop for -r2; mic16 avoid lmvg>1.5
#   - victorias: vic0/vic2 excellent metrics; push lmvg=2.0 for g2s improvement
#   - wolf0: mop=0.25-0.30 for -r2 (full res 76K → ~38-45K at -r2)
#
# Usage:
#   bash scripts/tosca/benchmark/benchmark_sweep_r12.sh [options]
#   bash scripts/tosca/benchmark/benchmark_sweep_r12.sh --dry_run
#   bash scripts/tosca/benchmark/benchmark_sweep_r12.sh --shapes cat0,cat2 --dry_run
#   bash scripts/tosca/benchmark/benchmark_sweep_r12.sh --evaluate_only
# ============================================================================
set -euo pipefail

# ============================================================================
# R12 Sweep Configurations — 102 configs (6 per shape)
# ALL trained at resolution=2 (half resolution)
# ============================================================================
# Column order: target_shape name bpsf mop lmvg ldist dgt ldn ldssim psa pd pmst
SWEEP_CONFIGS=(



    # ── cat2 (best full-res: sw6=PSNR 44.15, chamfer 0.142; pd=0.15 KILLS GS) ──
    # At -r2: sw6 (104K) → ~52-60K. Keep pd=0.05. Hard shape fundamentally.
    # Strategy: lmvg=2.0 for g2s improvement; keep mop=0.30-0.35.
    "cat2  cat2_ac  0.005  0.35  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # sw6 at -r2
    "cat2  cat2_ad  0.005  0.35  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # push lmvg=2.0
    "cat2  cat2_ae  0.005  0.30  0.1  0.05  0.001  0.010  0.1  0  0.05  0"     # lower mop + lmvg=1.5
    "cat2  cat2_af  0.005  0.35  0.1  0.05  0.001  0.015  0.1  0  0.05  0"     # ldn=0.015 + lmvg=1.5
    "cat2  cat2_ag  0.005  0.25  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # very low mop + strong lmvg
    "cat2  cat2_ah  0.005  0.30  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # moderate mop + strong lmvg

    # ── centaur0 (sw6=307K OOS → -r2 ~100-130K IN RANGE; sw metrics PSNR=45.8/chamfer=0.095) ──
    # KEY INSIGHT: at -r2, sw-like params (mop=0.40) become valid → best metrics unlocked!
    # Try mop=0.40-0.50 to control GS count at -r2; NO psa.
    "centaur0  cen0_ac  0.005  0.40  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # sw6-like at -r2 (~100K expected)
    "centaur0  cen0_ad  0.005  0.40  0.1  0.05  0.001  0.010  0.1  0  0.05  0"     # add lmvg=1.5
    "centaur0  cen0_ae  0.005  0.45  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # higher mop to reduce GS at -r2
    "centaur0  cen0_af  0.005  0.45  0.1  0.05  0.001  0.010  0.1  0  0.10  0"     # mop=0.45 + quality push
    "centaur0  cen0_ag  0.005  0.50  0.1  0.05  0.001  0.010  0.1  0  0.05  0"     # mop=0.50 to tighten GS count
    "centaur0  cen0_ah  0.005  0.40  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # sw6-mop + lmvg=2.0 for g2s

    # ── centaur1 (sw6=328K OOS → -r2 ~110-140K IN RANGE; same strategy as centaur0) ──
    "centaur1  cen1_ac  0.005  0.40  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # sw6-like at -r2
    "centaur1  cen1_ad  0.005  0.40  0.1  0.05  0.001  0.010  0.1  0  0.05  0"     # add lmvg=1.5
    "centaur1  cen1_ae  0.005  0.45  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # higher mop
    "centaur1  cen1_af  0.005  0.45  0.1  0.05  0.001  0.010  0.1  0  0.10  0"     # mop=0.45 + quality
    "centaur1  cen1_ag  0.005  0.50  0.1  0.05  0.001  0.010  0.1  0  0.05  0"     # mop=0.50 tight GS
    "centaur1  cen1_ah  0.005  0.40  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # lmvg=2.0 for g2s

    # ── centaur5 (sw6=334K OOS → -r2 ~110-150K IN RANGE; cen5_u(mop=0.45) best in-range) ──
    "centaur5  cen5_ac  0.005  0.45  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # cen5_n-like (best g2s_max in-range)
    "centaur5  cen5_ad  0.005  0.45  0.1  0.05  0.001  0.010  0.1  0  0.05  0"     # cen5_u baseline at -r2
    "centaur5  cen5_ae  0.005  0.45  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # push lmvg=2.0
    "centaur5  cen5_af  0.005  0.50  0.1  0.05  0.001  0.010  0.1  0  0.05  0"     # higher mop for tighter GS
    "centaur5  cen5_ag  0.005  0.40  0.1  0.05  0.001  0.010  0.1  0  0.05  0"     # lower mop for more GS at -r2
    "centaur5  cen5_ah  0.005  0.45  0.1  0.05  0.001  0.015  0.1  0  0.05  0"     # ldn=0.015 variant

    # ── david0 (best: dav0_s PSNR=48.27/g2s=6.98; psa=5+pd=0.15 KEY; at -r2 ~52K) ──
    # psa=5 and pd=0.15 essential for david0. mop=0.40-0.50 for GS balance.
    "david0  dav0_ac  0.005  0.50  0.05  0.05  0.001  0.010  0.1  5  0.15  0"     # dav0_s at -r2
    "david0  dav0_ad  0.005  0.45  0.05  0.05  0.001  0.010  0.1  5  0.15  0"     # lower mop=0.45 for more GS at -r2
    "david0  dav0_ae  0.005  0.50  0.2  0.05  0.001  0.010  0.1  5  0.15  0"     # dav0_ab-like: lmvg=2.0 for g2s
    "david0  dav0_af  0.005  0.45  0.2  0.05  0.001  0.010  0.1  5  0.15  0"     # lower mop + lmvg=2.0
    "david0  dav0_ag  0.005  0.50  0.1  0.05  0.001  0.010  0.1  3  0.10  0"     # lighter psa=3 + pd=0.10
    "david0  dav0_ah  0.005  0.40  0.1  0.05  0.001  0.010  0.1  3  0.15  0"     # mop=0.40 for more GS + psa=3



    # ── gorilla5 (best: sw6 chamfer=0.533/g2s=7.17; at -r2 sw6 ~72K in range) ──
    # Chamfer ~0.53 is fundamental to this shape. Explore lmvg=2.0.
    "gorilla5  gor5_ac  0.005  0.35  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # sw6 at -r2
    "gorilla5  gor5_ad  0.005  0.35  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # push lmvg=2.0
    "gorilla5  gor5_ae  0.005  0.30  0.1  0.05  0.001  0.010  0.1  0  0.05  0"     # lower mop for more GS
    "gorilla5  gor5_af  0.005  0.30  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # lower mop + strong lmvg
    "gorilla5  gor5_ag  0.005  0.35  0.1  0.05  0.001  0.015  0.1  0  0.05  0"     # ldn=0.015
    "gorilla5  gor5_ah  0.005  0.40  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # higher mop + strong lmvg

    # ── gorilla8 (very hard; full-res ~55K → -r2 ~25-30K OOS; need ultra-low mop) ──
    # Only 15 runs done. Need mop=0.15-0.20 to stay in 40K range at -r2.
    "gorilla8  gor8_ac  0.005  0.20  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # very low mop for -r2
    "gorilla8  gor8_ad  0.005  0.15  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # ultra-low mop
    "gorilla8  gor8_ae  0.005  0.20  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # very low mop + lmvg=2.0
    "gorilla8  gor8_af  0.005  0.20  0.1  0.05  0.001  0.015  0.1  0  0.10  0"     # ldn + lmvg + mild pd
    "gorilla8  gor8_ag  0.005  0.15  0.1  0.05  0.001  0.010  0.1  0  0.05  0"     # ultra-low + lmvg=1.5
    "gorilla8  gor8_ah  0.005  0.25  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # moderate mop + strong lmvg

    # ── horse0 (hardest shape; sw7=226K OOS → -r2 ~90-110K IN RANGE; chamfer≥0.54) ──
    # KEY: SW-class low mop (0.25) at -r2 → in range AND best chamfer (0.54 vs 1.0 in-range)
    "horse0  hrs0_ac  0.005  0.25  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # sw5-like at -r2 (~90K expected)
    "horse0  hrs0_ad  0.005  0.25  0.1  0.05  0.001  0.010  0.1  0  0.05  0"     # add lmvg=1.5
    "horse0  hrs0_ae  0.005  0.25  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # push lmvg=2.0 for chamfer/g2s
    "horse0  hrs0_af  0.005  0.30  0.1  0.05  0.001  0.010  0.1  0  0.05  0"     # slightly higher mop
    "horse0  hrs0_ag  0.005  0.30  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # mop=0.30 + strong lmvg
    "horse0  hrs0_ah  0.005  0.25  0.1  0.05  0.001  0.015  0.1  0  0.10  0"     # ldn=0.015 + pd push

    # ── horse10 (best: hrs10_ab PSNR=39.95/chamfer=0.35; lmvg=2.0 helps chamfer) ──
    # At -r2: hrs10_ab (131K) → ~65K. Explore lmvg=2.0 systematically.
    "horse10  hrs10_ac  0.005  0.40  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # hrs10_n at -r2
    "horse10  hrs10_ad  0.005  0.40  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # hrs10_ab-like: best chamfer
    "horse10  hrs10_ae  0.005  0.35  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # lower mop + strong lmvg
    "horse10  hrs10_af  0.005  0.40  0.1  0.05  0.001  0.010  0.1  0  0.10  0"     # mild pd push
    "horse10  hrs10_ag  0.005  0.30  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # lower mop for more GS
    "horse10  hrs10_ah  0.005  0.35  0.1  0.05  0.001  0.015  0.1  0  0.05  0"     # ldn=0.015

    # ── michael0 (best: mic0_ab lmvg=2.0 g2s=9.51; chamfer=0.091 ✅; needs g2s 9.5→5) ──
    # At -r2: mic0_ab (128K) → ~64K. Use lmvg=2.0 as best param.
    "michael0  mic0_ac  0.005  0.35  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # mic0_k baseline at -r2
    "michael0  mic0_ad  0.005  0.35  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # mic0_ab-like: lmvg=2.0 (best!)
    "michael0  mic0_ae  0.005  0.40  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # higher mop + lmvg=2.0
    "michael0  mic0_af  0.005  0.30  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # lower mop + lmvg=2.0
    "michael0  mic0_ag  0.005  0.35  0.2  0.05  0.001  0.010  0.1  0  0.10  0"     # lmvg=2.0 + mild pd
    "michael0  mic0_ah  0.005  0.35  0.2  0.05  0.001  0.015  0.1  0  0.05  0"     # lmvg=2.0 + ldn=0.015

    # ── michael2 (best: mic2_t mop=0.30 g2s=8.12; at -r2 82K→~40K borderline) ──
    # Need lower mop=0.20-0.25 for safe GS count at -r2. mic2_t showed mop=0.30 helps.
    "michael2  mic2_ac  0.005  0.25  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # lower mop for safe -r2
    "michael2  mic2_ad  0.005  0.25  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # lower mop + lmvg=2.0
    "michael2  mic2_ae  0.005  0.30  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # mic2_t + lmvg=2.0
    "michael2  mic2_af  0.005  0.25  0.1  0.05  0.001  0.015  0.1  0  0.05  0"     # ldn=0.015
    "michael2  mic2_ag  0.005  0.20  0.1  0.05  0.001  0.010  0.1  0  0.05  0"     # very low mop
    "michael2  mic2_ah  0.005  0.30  0.1  0.05  0.001  0.010  0.1  0  0.10  0"     # mic2_t + lmvg=1.5 + mild pd

    # ── michael16 (best: mic16_n mop=0.40/g2s=6.96; lmvg=1.0 sweet spot; avoid lmvg>1.5) ──
    # At -r2: mic16_n (112K) → ~56K. Keep mop=0.35-0.45. lmvg=1.0 is best here.
    "michael16  mic16_ac  0.005  0.40  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # mic16_n at -r2 (best full-res config)
    "michael16  mic16_ad  0.005  0.40  0.1  0.05  0.001  0.010  0.1  0  0.05  0"     # mild lmvg push
    "michael16  mic16_ae  0.005  0.35  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # lower mop for more GS at -r2
    "michael16  mic16_af  0.005  0.35  0.1  0.05  0.001  0.010  0.1  0  0.05  0"     # lower mop + lmvg=1.5
    "michael16  mic16_ag  0.005  0.40  0.05  0.05  0.001  0.010  0.1  0  0.10  0"     # mild pd push
    "michael16  mic16_ah  0.005  0.45  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # higher mop to reduce GS at -r2

    # ── victoria0 (best: vic0_o PSNR=48.38/chamfer=0.080 ✅; g2s=6.84 needs 6.84→5) ──
    # At -r2: vic0_o (98K) → ~49K. Push lmvg=2.0 for g2s reduction.
    "victoria0  vic0_ac  0.005  0.45  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # vic0_o at -r2
    "victoria0  vic0_ad  0.005  0.45  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # push lmvg=2.0 for g2s
    "victoria0  vic0_ae  0.005  0.40  0.1  0.05  0.001  0.010  0.1  0  0.05  0"     # lower mop + lmvg=1.5
    "victoria0  vic0_af  0.005  0.40  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # lower mop + lmvg=2.0
    "victoria0  vic0_ag  0.005  0.45  0.1  0.05  0.001  0.015  0.1  0  0.05  0"     # ldn=0.015 (slightly worse g2s but test at -r2)
    "victoria0  vic0_ah  0.005  0.50  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # higher mop to tighten GS count

    # ── victoria2 (best: vic2_p PSNR=49.06/chamfer=0.095 ✅; vic2_m ldn=0.02 best g2s) ──
    # UNIQUE: ldn=0.02 gives lowest g2s_max (7.47) for this shape. Explore at -r2.
    "victoria2  vic2_ac  0.005  0.40  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # vic2_m mop + std ldn at -r2
    "victoria2  vic2_ad  0.005  0.40  0.05  0.05  0.001  0.020  0.1  0  0.05  0"     # vic2_m: unique ldn=0.02 best g2s
    "victoria2  vic2_ae  0.005  0.40  0.2  0.05  0.001  0.020  0.1  0  0.05  0"     # ldn=0.02 + lmvg=2.0 for g2s push
    "victoria2  vic2_af  0.005  0.40  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # std ldn + lmvg=2.0
    "victoria2  vic2_ag  0.005  0.35  0.1  0.05  0.001  0.020  0.1  0  0.05  0"     # lower mop + vic2 ldn
    "victoria2  vic2_ah  0.005  0.45  0.1  0.05  0.001  0.020  0.1  0  0.05  0"     # higher mop + vic2 ldn

    # ── wolf0 (best: wolf0_l lmvg=1.5+ldn=0.015+pd=0.15 g2s=10.19; full-res 76K→-r2 ~38K) ──
    # Need mop=0.25-0.30 at -r2. wolf0_l combo (lmvg=1.5+ldn=0.015+pd=0.15) is proven best.
    "wolf0  wolf0_ac  0.005  0.30  0.1  0.05  0.001  0.015  0.1  0  0.15  0"     # wolf0_t-like (lower mop for -r2)
    "wolf0  wolf0_ad  0.005  0.30  0.2  0.05  0.001  0.015  0.1  0  0.15  0"     # push lmvg=2.0
    "wolf0  wolf0_ae  0.005  0.25  0.1  0.05  0.001  0.015  0.1  0  0.15  0"     # even lower mop
    "wolf0  wolf0_af  0.005  0.30  0.1  0.05  0.001  0.010  0.1  0  0.05  0"     # wolf0_v-like at lower mop
    "wolf0  wolf0_ag  0.005  0.25  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # lowest mop + strong lmvg
    "wolf0  wolf0_ah  0.005  0.30  0.1  0.05  0.001  0.015  0.1  0  0.05  0"     # wolf0_l without pd penalty


        # ── cat0 (best full-res: sw6=g2s_max 5.06; chamfer 0.109 needs work) ──
    # At -r2: sw6-like (83K) → ~42K GS. Use mop=0.30-0.35 for safe GS count.
    # Key: keep ldn=0.01; push lmvg=2.0 for chamfer; lower mop for more GS at -r2.
    "cat0  cat0_ac  0.005  0.35  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # sw6 baseline at -r2
    "cat0  cat0_ad  0.005  0.35  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # push lmvg=2.0 for chamfer (r6_c02 style)
    "cat0  cat0_ae  0.005  0.30  0.05  0.05  0.001  0.010  0.1  0  0.05  0"     # lower mop=0.30 for more GS at -r2
    "cat0  cat0_af  0.005  0.30  0.2  0.05  0.001  0.010  0.1  0  0.05  0"     # lower mop + strong lmvg=2.0
    "cat0  cat0_ag  0.005  0.35  0.1  0.05  0.001  0.010  0.1  0  0.10  0"     # lmvg=1.5 + mild pd=0.10
    "cat0  cat0_ah  0.005  0.30  0.1  0.05  0.001  0.015  0.1  0  0.05  0"     # lower mop + ldn=0.015 (cat0_o variant)

        # ── dog0 (best: dog0_r g2s=5.48 ≈ target; psa=3 KEY; chamfer=0.131 needs work) ──
    # At -r2: dog0_r (96K) → ~48K. Keep psa=3. Push lmvg for chamfer.
    "dog0  dog0_ac  0.005  0.40  0.05  0.05  0.001  0.010  0.1  3  0.05  0"     # dog0_r baseline at -r2
    "dog0  dog0_ad  0.005  0.40  0.2  0.05  0.001  0.010  0.1  3  0.05  0"     # dog0_ab-like: lmvg=2.0
    "dog0  dog0_ae  0.005  0.35  0.1  0.05  0.001  0.010  0.1  3  0.05  0"     # lower mop=0.35 for more GS at -r2
    "dog0  dog0_af  0.005  0.40  0.1  0.05  0.001  0.010  0.1  3  0.10  0"     # mild pd=0.10
    "dog0  dog0_ag  0.005  0.35  0.2  0.05  0.001  0.010  0.1  3  0.05  0"     # lower mop + strong lmvg
    "dog0  dog0_ah  0.005  0.45  0.05  0.05  0.001  0.010  0.1  3  0.05  0"     # higher mop to reduce GS at -r2
)

# ============================================================================
# Helpers
# ============================================================================
# Build the find -name glob used to locate the GT mesh for a given shape
# resolution. Plain TOSCA meshes are named
#   mesh_<colmap_res>_arc<N>.ply
# while √3-subdivided meshes follow
#   mesh_<colmap_res>_arc<N>_subdivide_<scheme>_<level>_res_<N>.ply
# but the resolution string passed by the subdivide wrappers is e.g.
# "high_res_subdivide_butterfly_3" (with no arc/res tokens). Detect the
# subdivide form and emit a glob that tolerates the extra arc/res tokens.
build_gt_mesh_glob() {
    local res="$1"
    if [[ "$res" == *_subdivide_* ]]; then
        local prefix="${res%%_subdivide_*}"
        local suffix="_subdivide_${res#*_subdivide_}"
        echo "mesh_${prefix}_*${suffix}_*.ply"
    else
        echo "mesh_${res}_*.ply"
    fi
}

# ============================================================================
# Default values
# ============================================================================
PROCESSED_BASE="TrainData/TOSCA/processed"
SYNTH_DATA_BASE="TrainData/TOSCA/SyntheticColmapData"
GT_DATA_ROOT="TrainData/TOSCA/processed"
SHAPES="gorilla8,horse0,horse10,gorilla5,centaur1,centaur0,centaur5,cat2,wolf0,michael2,michael0,victoria2,michael16,david0,dog0,victoria0,cat0"
ANIMALS="" # "cat,centaur,david,dog,gorilla,horse,michael,victoria,wolf"
TEXTURES="blue"
COLMAP_RESOLUTIONS="high_res"
LIGHT_ID="0"
ITERATIONS=45000
MAX_PARALLEL=3
MAX_PARALLEL_CPU=30
WANDB_PROJECT="tosca-sweep"
USE_WANDB=true
SKIP_EXISTING=false
EVALUATE_ONLY=false
DRY_RUN=false

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --processed_base)       PROCESSED_BASE="$2";              shift 2 ;;
        --synth_data_base)      SYNTH_DATA_BASE="$2";             shift 2 ;;
        --gt_data_root)         GT_DATA_ROOT="$2";                shift 2 ;;
        --shapes)               SHAPES="$2";                      shift 2 ;;
        --animals)              ANIMALS="$2";                     shift 2 ;;
        --textures)             TEXTURES="$2";                    shift 2 ;;
        --colmap_resolutions)   COLMAP_RESOLUTIONS="$2";          shift 2 ;;
        --light_id)             LIGHT_ID="$2";                    shift 2 ;;
        --iterations)           ITERATIONS="$2";                  shift 2 ;;
        --max_parallel)         MAX_PARALLEL="$2";                shift 2 ;;
        --max_parallel_cpu)     MAX_PARALLEL_CPU="$2";            shift 2 ;;
        --wandb_project)        WANDB_PROJECT="$2";               shift 2 ;;
        --no_wandb)             USE_WANDB=false;                  shift   ;;
        --skip_existing)        SKIP_EXISTING=true;               shift   ;;
        --evaluate_only)        EVALUATE_ONLY=true;               shift   ;;
        --dry_run)              DRY_RUN=true;                     shift   ;;
        --help|-h)
            sed -n '2,/^set -/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ============================================================================
# Setup paths
# ============================================================================
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"

TRAIN_SCRIPT="$PROJECT_ROOT/train.py"
MESH_EXTRACT_SCRIPT="$PROJECT_ROOT/mesh_extract_tetrahedra.py"
EVAL_SCRIPT="$PROJECT_ROOT/scripts/tosca/benchmark/evaluate_benchmark.py"

CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
PYTHON3="$CONDA_BASE/envs/geo_splat/bin/python3"
if [ ! -x "$PYTHON3" ]; then PYTHON3=python3; fi

for f in "$TRAIN_SCRIPT" "$MESH_EXTRACT_SCRIPT" "$EVAL_SCRIPT"; do
    [ -f "$f" ] || { echo "Error: script not found: $f"; exit 1; }
done

# ============================================================================
# Expand animals → shape list
# ============================================================================
if [ -n "$ANIMALS" ] && [ -z "$SHAPES" ]; then
    SHAPES="$(expand_animals "$ANIMALS")"
    [ -n "$SHAPES" ] || { echo "Error: No shapes found for animals: $ANIMALS"; exit 1; }
fi

IFS=',' read -ra SHAPE_ARRAY        <<< "$SHAPES"
IFS=',' read -ra TEXTURE_ARRAY      <<< "$TEXTURES"
IFS=',' read -ra RESOLUTION_ARRAY   <<< "$COLMAP_RESOLUTIONS"

# ============================================================================
# GPU detection
# ============================================================================
NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l) || NUM_GPUS=0
[ "$NUM_GPUS" -lt 1 ] && NUM_GPUS=1
if [ "$MAX_PARALLEL" -gt "$NUM_GPUS" ]; then
    echo "  [INFO] Clamping MAX_PARALLEL from $MAX_PARALLEL → $NUM_GPUS (NUM_GPUS)"
    MAX_PARALLEL=$NUM_GPUS
fi

# ============================================================================
# Print configuration
# ============================================================================
TOTAL_SHAPES=${#SHAPE_ARRAY[@]}
TOTAL_CONFIGS=${#SWEEP_CONFIGS[@]}

# Count actual jobs (per-shape configs only match their target shape)
TOTAL_JOBS=0
for shape in "${SHAPE_ARRAY[@]}"; do
    for config_line in "${SWEEP_CONFIGS[@]}"; do
        read -r target_shape _rest <<< "$config_line"
        [[ "$shape" == "$target_shape" ]] && TOTAL_JOBS=$((TOTAL_JOBS + ${#TEXTURE_ARRAY[@]} * ${#RESOLUTION_ARRAY[@]}))
    done
done

echo "============================================================"
echo "TOSCA Benchmark Sweep R12 — ${TOTAL_CONFIGS} per-shape configs × ${TOTAL_SHAPES} shapes"
echo "  All configs train at --resolution 2 (half resolution)"
echo "============================================================"
echo "  Shapes:              ${SHAPE_ARRAY[*]}"
echo "  Textures:            ${TEXTURE_ARRAY[*]}"
echo "  Resolutions:         ${RESOLUTION_ARRAY[*]}"
echo "  Iterations:          $ITERATIONS"
echo "  Config entries:      $TOTAL_CONFIGS (per-shape)"
echo "  Total jobs:          $TOTAL_JOBS"
echo "  Max parallel GPU:    $MAX_PARALLEL"
echo "  Max parallel CPU:    $MAX_PARALLEL_CPU"
echo "  GPUs detected:       $NUM_GPUS"
echo "  Light ID:            $LIGHT_ID"
echo "  Skip existing:       $SKIP_EXISTING"
echo "  Evaluate only:       $EVALUATE_ONLY"
echo "  Dry run:             $DRY_RUN"
echo ""

# ============================================================================
# Core single-run function
# ============================================================================
run_single_sweep() {
    local shape="$1"
    local texture="$2"
    local resolution="$3"
    local config_name="$4"
    local extra_args="$5"
    local gpu_id="$6"
    local gt_mesh_path="$7"

    export CUDA_VISIBLE_DEVICES="$gpu_id"

    # Construct source/model paths
    SOURCE_PATH="$SYNTH_DATA_BASE/${texture}_texture/$shape/$resolution/light_${LIGHT_ID}"
    MODEL_PATH="$SOURCE_PATH/sweep_${config_name}"

    local JOB_NAME="$shape/$resolution/$config_name"
    echo "------------------------------------------------------------"
    echo "JOB: $JOB_NAME  [GPU $gpu_id]"

    # Check processed mesh exists
    local _mesh_glob
    _mesh_glob=$(build_gt_mesh_glob "$resolution")
    if ! ls "$PROCESSED_BASE/$shape/"$_mesh_glob > /dev/null 2>&1; then
        echo "  [SKIP] No ${resolution} mesh in $PROCESSED_BASE/$shape/"
        return 0
    fi

    # Check source data exists
    local img_count
    img_count=$(ls "$SOURCE_PATH/images/" 2>/dev/null | wc -l)
    if [ ! -d "$SOURCE_PATH" ] || [ "$img_count" -eq 0 ]; then
        echo "  [SKIP] Source not rendered: $SOURCE_PATH"
        return 0
    fi

    mkdir -p "$MODEL_PATH"

    # Skip if already done
    if [ "$SKIP_EXISTING" = true ] && [ -f "$MODEL_PATH/benchmark_report.json" ]; then
        echo "  [SKIP] Already has benchmark_report.json"
        return 0
    fi

    # --- Training ---
    local train_done_marker="$MODEL_PATH/chkpnt${ITERATIONS}.txt"
    local training_ran=false

    if [ -f "$train_done_marker" ]; then
        echo "  [TRAIN] Already done — skipping"
    else
        local latest_ckpt
        latest_ckpt=$(ls -t "$MODEL_PATH"/chkpnt*.pth 2>/dev/null | head -1 || true)

        local train_cmd="$PYTHON3 $TRAIN_SCRIPT \
            -s $SOURCE_PATH \
            -m $MODEL_PATH \
            --eval \
            --iterations $ITERATIONS \
            $extra_args"

        if [ -n "$latest_ckpt" ]; then
            echo "  [TRAIN] Resuming from $(basename "$latest_ckpt")"
            train_cmd="$train_cmd --start_checkpoint $latest_ckpt"
        else
            echo "  [TRAIN] Starting fresh"
        fi

        if [ "$DRY_RUN" = true ]; then
            echo "  [DRY RUN] $train_cmd"
            training_ran=true
        else
            # Save args
            echo "$extra_args" > "$MODEL_PATH/benchmark_args.txt"
            if eval "$train_cmd" > "$MODEL_PATH/train.log" 2>&1; then
                echo "  [TRAIN] Done: $JOB_NAME"
                training_ran=true
            else
                echo "  [TRAIN FAIL] $JOB_NAME"
                return 1
            fi
        fi
    fi

    # --- Mesh extraction ---
    if [ -f "$MODEL_PATH/recon.ply" ] && [ "$training_ran" = false ]; then
        echo "  [MESH] Already done — skipping"
    else
        local mesh_cmd="$PYTHON3 $MESH_EXTRACT_SCRIPT \
            -s $SOURCE_PATH \
            -m $MODEL_PATH \
            --eval"

        if [ "$DRY_RUN" = true ]; then
            echo "  [DRY RUN] $mesh_cmd"
        else
            if eval "$mesh_cmd" > "$MODEL_PATH/mesh_extract.log" 2>&1; then
                echo "  [MESH] Done: $JOB_NAME"
            else
                echo "  [MESH FAIL] $JOB_NAME"
                return 1
            fi
        fi
    fi

    # --- Evaluation deferred to CPU phase ---
    return 0
}

export -f run_single_sweep
export -f build_gt_mesh_glob
export PROCESSED_BASE SYNTH_DATA_BASE PYTHON3 TRAIN_SCRIPT MESH_EXTRACT_SCRIPT EVAL_SCRIPT
export ITERATIONS DRY_RUN SKIP_EXISTING LIGHT_ID

# ============================================================================
# Parallel job manager
# ============================================================================
RUNNING_PIDS=()
RUNNING_JOBS=()
RUNNING_GPU_SLOTS=()
RUNNING_MODEL_PATHS=()
RUNNING_GT_MESHES=()
COMPLETED=0
FAILED_JOBS=()

# Pending CPU evaluations (populated as GPU jobs complete)
PENDING_EVAL_DIRS=()
PENDING_EVAL_GT=()
PENDING_EVAL_NAMES=()

FREE_GPU_SLOTS=()
for ((g=0; g<NUM_GPUS; g++)); do FREE_GPU_SLOTS+=($g); done

_pop_gpu_slot() {
    ASSIGNED_GPU="${FREE_GPU_SLOTS[0]}"
    FREE_GPU_SLOTS=("${FREE_GPU_SLOTS[@]:1}")
}

_release_gpu_slot() {
    FREE_GPU_SLOTS+=("$1")
}

wait_for_slot() {
    while [ ${#RUNNING_PIDS[@]} -ge "$MAX_PARALLEL" ] || [ ${#FREE_GPU_SLOTS[@]} -eq 0 ]; do
        local NEW_PIDS=() NEW_JOBS=() NEW_GPU_SLOTS=() NEW_MDLS=() NEW_GTS=()
        for i in "${!RUNNING_PIDS[@]}"; do
            local pid="${RUNNING_PIDS[$i]}" job="${RUNNING_JOBS[$i]}" gpu_slot="${RUNNING_GPU_SLOTS[$i]}"
            local mdl="${RUNNING_MODEL_PATHS[$i]}" gt="${RUNNING_GT_MESHES[$i]}"
            if kill -0 "$pid" 2>/dev/null; then
                NEW_PIDS+=("$pid"); NEW_JOBS+=("$job"); NEW_GPU_SLOTS+=("$gpu_slot")
                NEW_MDLS+=("$mdl"); NEW_GTS+=("$gt")
            else
                _release_gpu_slot "$gpu_slot"
                if wait "$pid"; then
                    echo "  [GPU DONE] $job"
                    COMPLETED=$((COMPLETED + 1))
                    PENDING_EVAL_DIRS+=("$mdl")
                    PENDING_EVAL_GT+=("$gt")
                    PENDING_EVAL_NAMES+=("$job")
                else
                    echo "  [FAILED] $job"
                    FAILED_JOBS+=("$job")
                fi
            fi
        done
        RUNNING_PIDS=("${NEW_PIDS[@]}")
        RUNNING_JOBS=("${NEW_JOBS[@]}")
        RUNNING_GPU_SLOTS=("${NEW_GPU_SLOTS[@]}")
        RUNNING_MODEL_PATHS=("${NEW_MDLS[@]}")
        RUNNING_GT_MESHES=("${NEW_GTS[@]}")
        if [ ${#RUNNING_PIDS[@]} -ge "$MAX_PARALLEL" ] || [ ${#FREE_GPU_SLOTS[@]} -eq 0 ]; then
            sleep 5
        fi
    done
    return 0
}

wait_for_all() {
    for i in "${!RUNNING_PIDS[@]}"; do
        local pid="${RUNNING_PIDS[$i]}" job="${RUNNING_JOBS[$i]}"
        local mdl="${RUNNING_MODEL_PATHS[$i]}" gt="${RUNNING_GT_MESHES[$i]}"
        if wait "$pid"; then
            echo "  [GPU DONE] $job"
            COMPLETED=$((COMPLETED + 1))
            PENDING_EVAL_DIRS+=("$mdl")
            PENDING_EVAL_GT+=("$gt")
            PENDING_EVAL_NAMES+=("$job")
        else
            echo "  [FAILED] $job"
            FAILED_JOBS+=("$job")
        fi
    done
    RUNNING_PIDS=(); RUNNING_JOBS=(); RUNNING_GPU_SLOTS=()
    RUNNING_MODEL_PATHS=(); RUNNING_GT_MESHES=()
}

# ============================================================================
# Main loop
# ============================================================================
START_TIME=$(date +%s)
CURRENT_JOB=0

if [ "$EVALUATE_ONLY" = true ]; then
    echo "============================================================"
    echo "EVALUATE-ONLY MODE: Scanning for runs needing evaluation..."
    echo "============================================================"
    for shape in "${SHAPE_ARRAY[@]}"; do
        for texture in "${TEXTURE_ARRAY[@]}"; do
            for resolution in "${RESOLUTION_ARRAY[@]}"; do
                GT_MESH_GLOB=$(build_gt_mesh_glob "$resolution")
                GT_MESH=$(find "$GT_DATA_ROOT/$shape" -name "$GT_MESH_GLOB" 2>/dev/null | sort | head -1)
                for config_line in "${SWEEP_CONFIGS[@]}"; do
                    read -r target_shape cfg_name _rest <<< "$config_line"
                    [[ "$shape" != "$target_shape" ]] && continue
                    LOCAL_SOURCE="$SYNTH_DATA_BASE/${texture}_texture/$shape/$resolution/light_${LIGHT_ID}"
                    LOCAL_MODEL="$LOCAL_SOURCE/sweep_${cfg_name}"
                    if [ -f "$LOCAL_MODEL/recon.ply" ] && [ ! -f "$LOCAL_MODEL/benchmark_report.json" ]; then
                        PENDING_EVAL_DIRS+=("$LOCAL_MODEL")
                        PENDING_EVAL_GT+=("$GT_MESH")
                        PENDING_EVAL_NAMES+=("$shape/$resolution/$cfg_name")
                    fi
                done
            done
        done
    done
    echo "  Found ${#PENDING_EVAL_DIRS[@]} runs to evaluate"
else
# --- Begin GPU phase ---

for shape in "${SHAPE_ARRAY[@]}"; do
    for texture in "${TEXTURE_ARRAY[@]}"; do
        for resolution in "${RESOLUTION_ARRAY[@]}"; do
            # Find GT mesh for this shape+resolution
            GT_MESH_GLOB=$(build_gt_mesh_glob "$resolution")
            GT_MESH=$(find "$GT_DATA_ROOT/$shape" -name "$GT_MESH_GLOB" 2>/dev/null | sort | head -1)
            if [ -z "$GT_MESH" ]; then
                echo "[WARN] No GT mesh for $shape/$resolution — skipping shape"
                continue
            fi

            for config_line in "${SWEEP_CONFIGS[@]}"; do
                # Parse per-shape config line
                read -r target_shape cfg_name bpsf mop lmvg ldist dgt ldn ldssim psa pd pmst <<< "$config_line"
                [[ "$shape" != "$target_shape" ]] && continue
                CURRENT_JOB=$((CURRENT_JOB + 1))

                # Build extra args — all R12 configs use --resolution 2.
                # NOTE on memory: with the multi-view loss now actually active
                # (factor-based neighbour bounds), `lambda_multi_view_ncc=0.3`
                # on uniform-texture shapes (e.g. blue gorillas) injects pure
                # NCC noise that triggers runaway densification, blowing past
                # torch.quantile()'s 2^24 element cap and OOMing the rasterizer.
                # We therefore (a) drop NCC weight to 0.05, and (b) cap
                # densification at iter 15k so it cannot grow past ~10M splats.
                local_args="--big_point_scale_factor $bpsf \
                    --min_opacity_prune $mop \
                    --lambda_multi_view_geo $lmvg \
                    --lambda_distortion $ldist \
                    --densify_grad_threshold $dgt \
                    --lambda_depth_normal $ldn \
                    --lambda_dssim $ldssim \
                    --prune_scale_anisotropy $psa \
                    --percent_dense $pd \
                    --prune_min_scale_threshold ${pmst:-0} \
                    --lambda_multi_view_ncc 0.05 \
                    --densify_until_iter 15000 \
                    --resolution 2"

                JOB_NAME="$shape/$resolution/$cfg_name"
                LOG_DIR="$PROJECT_ROOT/logs/benchmark_sweep"
                mkdir -p "$LOG_DIR"
                LOG_FILE="$LOG_DIR/${shape}_${texture}_${resolution}_${cfg_name}.log"

                # Compute model path for tracking
                LOCAL_SOURCE="$SYNTH_DATA_BASE/${texture}_texture/$shape/$resolution/light_${LIGHT_ID}"
                LOCAL_MODEL="$LOCAL_SOURCE/sweep_${cfg_name}"

                if [ "$MAX_PARALLEL" -gt 1 ]; then
                    wait_for_slot
                    _pop_gpu_slot
                    (run_single_sweep "$shape" "$texture" "$resolution" \
                        "$cfg_name" "$local_args" "$ASSIGNED_GPU" "$GT_MESH") \
                        >> "$LOG_FILE" 2>&1 &
                    RUNNING_PIDS+=($!)
                    RUNNING_JOBS+=("$JOB_NAME")
                    RUNNING_GPU_SLOTS+=("$ASSIGNED_GPU")
                    RUNNING_MODEL_PATHS+=("$LOCAL_MODEL")
                    RUNNING_GT_MESHES+=("$GT_MESH")
                    echo "[$CURRENT_JOB/$TOTAL_JOBS] Launched: $JOB_NAME  (PID $! GPU $ASSIGNED_GPU)"
                else
                    _pop_gpu_slot
                    echo "============================================================"
                    echo "[$CURRENT_JOB/$TOTAL_JOBS] $JOB_NAME  [GPU $ASSIGNED_GPU]"
                    echo "============================================================"
                    if run_single_sweep "$shape" "$texture" "$resolution" \
                            "$cfg_name" "$local_args" "$ASSIGNED_GPU" "$GT_MESH"; then
                        COMPLETED=$((COMPLETED + 1))
                        PENDING_EVAL_DIRS+=("$LOCAL_MODEL")
                        PENDING_EVAL_GT+=("$GT_MESH")
                        PENDING_EVAL_NAMES+=("$JOB_NAME")
                    else
                        FAILED_JOBS+=("$JOB_NAME")
                    fi
                    _release_gpu_slot "$ASSIGNED_GPU"
                fi
            done
        done
    done
done

if [ "$MAX_PARALLEL" -gt 1 ]; then
    wait_for_all
fi

fi  # end of GPU phase (evaluate_only check)

# ============================================================================
# Phase 2: CPU-only evaluation (no GPU required)
# ============================================================================
echo ""
echo "============================================================"
echo "Phase 2: CPU Evaluation — ${#PENDING_EVAL_DIRS[@]} jobs, max $MAX_PARALLEL_CPU parallel"
echo "============================================================"

EVAL_RUNNING_PIDS=()
EVAL_RUNNING_NAMES=()
CPU_COMPLETED=0
CPU_FAILED=0

_wait_for_cpu_slot() {
    while [ ${#EVAL_RUNNING_PIDS[@]} -ge "$MAX_PARALLEL_CPU" ]; do
        local NEW_PIDS=() NEW_NAMES=()
        for i in "${!EVAL_RUNNING_PIDS[@]}"; do
            local pid="${EVAL_RUNNING_PIDS[$i]}" name="${EVAL_RUNNING_NAMES[$i]}"
            if kill -0 "$pid" 2>/dev/null; then
                NEW_PIDS+=("$pid"); NEW_NAMES+=("$name")
            else
                if wait "$pid"; then
                    echo "  [EVAL DONE] $name"
                    CPU_COMPLETED=$((CPU_COMPLETED + 1))
                else
                    echo "  [EVAL FAIL] $name"
                    CPU_FAILED=$((CPU_FAILED + 1))
                fi
            fi
        done
        EVAL_RUNNING_PIDS=("${NEW_PIDS[@]}")
        EVAL_RUNNING_NAMES=("${NEW_NAMES[@]}")
        if [ ${#EVAL_RUNNING_PIDS[@]} -ge "$MAX_PARALLEL_CPU" ]; then
            sleep 2
        fi
    done
}

for i in "${!PENDING_EVAL_DIRS[@]}"; do
    local_model="${PENDING_EVAL_DIRS[$i]}"
    local_gt="${PENDING_EVAL_GT[$i]}"
    local_name="${PENDING_EVAL_NAMES[$i]}"

    # Skip if the model dir was never created (e.g. upstream [SKIP]) or has no recon
    if [ ! -d "$local_model" ] || [ ! -f "$local_model/recon.ply" ]; then
        echo "  [EVAL SKIP] $local_name — no recon.ply in $local_model"
        continue
    fi

    # Skip if eval already done
    if [ "$SKIP_EXISTING" = true ] && [ -f "$local_model/benchmark_report.json" ]; then
        echo "  [EVAL SKIP] $local_name — already has report"
        CPU_COMPLETED=$((CPU_COMPLETED + 1))
        continue
    fi

    _wait_for_cpu_slot

    gt_arg=""
    [ -n "$local_gt" ] && gt_arg="--gt_mesh $local_gt"

    (
        CUDA_VISIBLE_DEVICES="" $PYTHON3 "$EVAL_SCRIPT" \
            --output_dir "$local_model" \
            $gt_arg \
            --iteration "$ITERATIONS" > "$local_model/eval.log" 2>&1
    ) &
    EVAL_RUNNING_PIDS+=($!)
    EVAL_RUNNING_NAMES+=("$local_name")
    echo "  [EVAL] Launched: $local_name (PID $!)"
done

# Wait for remaining CPU evals
for i in "${!EVAL_RUNNING_PIDS[@]}"; do
    pid="${EVAL_RUNNING_PIDS[$i]}" name="${EVAL_RUNNING_NAMES[$i]}"
    if wait "$pid"; then
        echo "  [EVAL DONE] $name"
        CPU_COMPLETED=$((CPU_COMPLETED + 1))
    else
        echo "  [EVAL FAIL] $name"
        CPU_FAILED=$((CPU_FAILED + 1))
    fi
done

# ============================================================================
# Summary
# ============================================================================
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
echo ""
echo "============================================================"
echo "Benchmark Sweep R12 Complete"
echo "============================================================"
echo "  Total time:   ${ELAPSED}s ($(( ELAPSED / 60 ))m $(( ELAPSED % 60 ))s)"
echo "  GPU jobs:     $CURRENT_JOB  (completed: $COMPLETED, failed: ${#FAILED_JOBS[@]})"
echo "  CPU evals:    $((CPU_COMPLETED + CPU_FAILED))  (completed: $CPU_COMPLETED, failed: $CPU_FAILED)"

if [ ${#FAILED_JOBS[@]} -gt 0 ]; then
    echo ""
    echo "Failed jobs:"
    for j in "${FAILED_JOBS[@]}"; do echo "  - $j"; done
fi
