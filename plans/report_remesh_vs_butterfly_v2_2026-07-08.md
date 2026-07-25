# Remesh-vs-butterfly decimation comparison — cascade_ladder_rf_v2 (Phase 3, 2026-07-08)

For each experiment shape: build the v2 cascade from the **isotropically-remeshed L0** vs the **raw butterfly L0** (no remesh). Both use no-lock decimation + FPS-on-coarsest + index transfer + 16-source VTP. Question: does remeshing L0 improve decimation quality (slivers / Hausdorff / shortcuts) and geodesic triangle-inequality?

## L0 remesh effect (sliver removal + densify)

| shape | L0 verts (butterfly→remesh) | densify% | L0 <10° slivers before→after |
|---|---|---|---|
| cat0 | 1,783,088 → 2,087,826 | +17.1% | 0.57% → 0.00% |
| victoria0 | 2,919,103 → 3,073,062 | +5.3% | 0.28% → 0.00% |
| centaur0 | 1,009,026 → 1,171,763 | +16.1% | 3.47% → 0.00% |
| horse0 | 1,231,746 → 1,439,624 | +16.9% | 2.04% → 0.00% |
| shark0 | 2,926,594 → 3,067,830 | +4.8% | 12.00% → 0.01% |
| david3 | 3,470,719 → 3,783,840 | +9.0% | 1.13% → 0.00% |

## Decimated-levels quality (worst-case over levels)

| shape | variant | lvls | ok | hausMx% | slivMx% | slivMean% | minAng° | sc>20 | folds | nm | nestEsc | srcOK | triV | symm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cat0 | remesh | 10 | OK | 0.393 | 0.08 | 0.036 | 0.647 | 0 | 0 | 0 | 0 | Y | 0 | 0.0e+00 |
| cat0 | butterfly | 10 | OK | 0.399 | 0.21 | 0.109 | 0.105 | 0 | 0 | 0 | 0 | Y | 0 | 0.0e+00 |
| victoria0 | remesh | 10 | OK | 0.506 | 0.10 | 0.054 | 0.129 | 0 | 0 | 0 | 0 | Y | 0 | 0.0e+00 |
| victoria0 | butterfly | 10 | OK | 0.434 | 0.30 | 0.115 | 0.236 | 0 | 0 | 0 | 0 | Y | 0 | 0.0e+00 |
| centaur0 | remesh | 9 | OK | 0.698 | 0.13 | 0.062 | 0.024 | 0 | 0 | 0 | 0 | Y | 0 | 0.0e+00 |
| centaur0 | butterfly | 9 | OK | 0.660 | 1.31 | 0.396 | 0.115 | 0 | 0 | 0 | 0 | Y | 0 | 0.0e+00 |
| horse0 | remesh | 9 | OK | 0.766 | 0.17 | 0.077 | 0.293 | 0 | 0 | 0 | 0 | Y | 0 | 0.0e+00 |
| horse0 | butterfly | 9 | OK | 0.946 | 0.78 | 0.235 | 0.163 | 0 | 0 | 0 | 0 | Y | 0 | 0.0e+00 |
| shark0 | remesh | 10 | OK | 0.594 | 0.85 | 0.376 | 0.223 | 0 | 0 | 0 | 0 | Y | 0 | 0.0e+00 |
| shark0 | butterfly | 10 | OK | 0.527 | 4.19 | 1.164 | 0.017 | 0 | 0 | 0 | 0 | Y | 0 | 0.0e+00 |
| david3 | remesh | 11 | OK | 0.575 | 0.13 | 0.055 | 0.215 | 0 | 0 | 0 | 0 | Y | 0 | 0.0e+00 |
| david3 | butterfly | 10 | XX | 2.994 | 51.39 | 9.295 | 0.087 | 0 | 0 | 0 | 0 | Y | 0 | 0.0e+00 |

## Verdict (auto-heuristic)

- **cat0**: remesh BETTER/EQUAL (sliverMean 0.036 vs 0.109; hausMx 0.393 vs 0.399; sc>20 0 vs 0)
- **victoria0**: remesh WORSE (sliverMean 0.054 vs 0.115; hausMx 0.506 vs 0.434; sc>20 0 vs 0)
- **centaur0**: remesh WORSE (sliverMean 0.062 vs 0.396; hausMx 0.698 vs 0.660; sc>20 0 vs 0)
- **horse0**: remesh BETTER/EQUAL (sliverMean 0.077 vs 0.235; hausMx 0.766 vs 0.946; sc>20 0 vs 0)
- **shark0**: remesh WORSE (sliverMean 0.376 vs 1.164; hausMx 0.594 vs 0.527; sc>20 0 vs 0)
- **david3**: remesh BETTER/EQUAL (sliverMean 0.055 vs 9.295; hausMx 0.575 vs 2.994; sc>20 0 vs 0)

**Remesh better/equal on 3/6 shapes.**

_Decision (user gate): whether to remesh ALL L0s (group 3 incl. clean high-res) or only slivery/new/corrupt shapes._

## Corrected verdict (manual — the auto-heuristic is misled by trivial Hausdorff deltas)

The auto-heuristic flags "WORSE" purely on sub-0.15%-bbox Hausdorff differences; the
**intended metric (slivers) improves on ALL 6 shapes**, and topology/geodesic are perfect
(sc>20=0, folds=0, nm=0, nestEsc=0, triV=0, symm=0) in every build, both variants.

- **Slivers (the point of Step 2): remesh wins on every shape.** L0 <10° slivers → ~0 %
  after remesh (cat 0.57→0, centaur 3.47→0, horse 2.04→0, **shark 12.0→0.01**, david3
  1.13→0). Decimated-level mean slivers roughly halve on clean shapes and collapse on
  slivery ones (shark 1.16→0.38 %, **david3 9.30→0.055 %**).
- **david3 RESCUED.** Butterfly david3 = `ok=False`, 51 % max sliver, 2.99 % Hausdorff,
  87 % new boundary (the original drop reason). Remesh david3 = `ok=True`, 0.13 % sliver,
  0.575 % Hausdorff. ⇒ remesh very likely rescues horse9/12/13/16 too (same L0 class).
- **Hausdorff cost negligible** — remesh ≤0.15 % bbox worse on victoria0/centaur0/shark0,
  BETTER on cat0/horse0/david3; every value stays <0.8 % bbox.
- **Corrupt-geo (centaur0, horse0) clean now** under fresh 16-source VTP (symm=0, triV=0)
  in BOTH variants — the Phase-0 corruption was stale data, fixed by the rebuild.

**Recommendation: remesh ALL L0s (full/group-3).** Massive sliver reduction everywhere +
rescues the dropped slivery shapes, negligible (<0.15 % bbox) Hausdorff cost, no
topology/geodesic downside. Cost = +5–17 % vertices + remesh compute.
