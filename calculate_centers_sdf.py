"""Per-Gaussian signed distance via normal-aligned binary search.

For each Gaussian the signed distance to the implicit surface (defined by
``sdf = 0.5 - alpha_integrated = 0``) is found by:

1. Extracting the surface normal from the Gaussian's covariance: the column
   of its rotation matrix R that corresponds to the **minimum scale axis**
   (the flattest direction of the Gaussian ellipsoid).

2. Orienting the normal outward by evaluating the alpha-SDF at the two probe
   points  ``center ± 6·min_scale · normal``  and checking which side is
   inside (sdf < 0).

3. Running an 8-step binary search between those two probe points — identical
   in structure to the binary search in
   ``mesh_extract_tetrahedra.marching_tetrahedra_with_binary_search`` — to
   find the zero-crossing.

4. Computing the signed distance as  ``-t``  where
   ``t = (surface_point - center) · normal``  (positive t → surface is in the
   outward direction → center is inside → negative SDF).

Floaters are detected by two criteria and returned as ``inf``:
  B) No zero-crossing exists within the ±3·min_scale range.
  A) The found crossing is further than 3·min_scale (sanity guard).
"""

from __future__ import annotations

import os
import numpy as np
import torch

from mesh_extract_tetrahedra import evaluage_alpha
from mesh_extract_tetrahedra_polynum_dataset import evaluage_alpha_surface_aware
from utils.general_utils import build_rotation

# ---------------------------------------------------------------------------
# Tuning constants
# ---------------------------------------------------------------------------
# K_RADIUS_BRACKET : bracket radius = K_RADIUS_BRACKET × max_scale
#   The bracket must place p_left/p_right OUTSIDE the Gaussian cloud in the
#   normal direction.  The cloud extends ~1-2 max_scale in that direction, so
#   8×max_scale guarantees the endpoints are outside.
#
# K_RADIUS_BRACKET_LADDER (Mode A only): comma-separated env var listing the
#   per-Gaussian adaptive ladder of multipliers, e.g. "4,8,16".  Mode A tries
#   the smallest k first; if no valid bracket (esdf_left<0 AND esdf_right>0),
#   widens to the next k.  Reduces phantom self-surface latches at the wide
#   K=8 boundary on outside-of-mesh Gaussians.  Default = [K_RADIUS_BRACKET]
#   (single rung — no behavior change).  Normal orientation always uses the
#   largest k in the ladder (most reliable probe).
# --- Mode B derivative search constants ---
# K_DERIV : Mode B bracket half-width = K_DERIV × max_scale.
#   Debug profile (Step 2): bell HWHM ≈ 0.41×max_scale.  k=0.5 gives 86%
#   valid brackets; k=1.0 gives 67%.  Use 0.5 to stay inside the gradient zone.
# K_EPS_DERIV : Mode B finite-difference step = K_EPS_DERIV × max_scale.
#   At bracket ±0.5×max_scale, k_eps=0.5 gives 80%/76% lo/hi ok.
#   Using the same scale as bracket keeps the step proportional.
K_RADIUS_BRACKET = float(os.environ.get("RADEGS_K_RADIUS_BRACKET", "8.0"))


def _parse_ladder(env_name: str, default_single: float) -> list[float]:
    """Parse comma-separated env var into a sorted ascending list of floats."""
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return [default_single]
    out = sorted({float(x) for x in raw.split(",") if x.strip()})
    if not out:
        return [default_single]
    return out


K_RADIUS_BRACKET_LADDER = _parse_ladder(
    "RADEGS_K_RADIUS_BRACKET_LADDER", K_RADIUS_BRACKET
)
K_DERIV          = 0.5   # Mode B bracket: center ± K_DERIV×max_scale·n
K_EPS_DERIV      = 0.5   # Mode B finite-diff: ε = K_EPS_DERIV×max_scale
# --- Mode C Laplacian search constants ---
# K_LAP : Mode C bracket = [center, center + K_LAP × max_scale × n].
#   One-sided bracket: searches for the OUTWARD inflection (between peak and
#   the +n exterior).  Per plan Phase 5 will tune; initial guess 0.5 (matches
#   K_DERIV — bracket spans the slope of the bell into the convex tail).
# K_EPS_LAP : Mode C 3-point stencil step = K_EPS_LAP × max_scale.
#   Smaller than Mode B (0.25 vs 0.5) because second differences amplify
#   noise; we want the stencil narrow enough to resolve the inflection.
K_LAP            = float(os.environ.get("RADEGS_K_LAP",     "0.5"))
K_EPS_LAP        = float(os.environ.get("RADEGS_K_EPS_LAP", "0.25"))
_K_EPS_SWEEP     = False


# ---------------------------------------------------------------------------
# Three-way split + sparse second-bracket fork
# ---------------------------------------------------------------------------
#
# When both T0 (lower sub-interval) and T2 (upper sub-interval) satisfy the
# sign-change predicate, the MAIN bracket descends into T0 and a SECOND
# bracket (NaN-init, populated only on fork) is set to T2.  Both brackets are
# refined by subsequent binary-search steps; the SECOND bracket is stepped
# only on rows where it was populated.  At the end we pick between the two
# converged crossings via a swappable heuristic (furthest / nearest / mean
# / max_grad).
#
# Per-Gaussian reasoning: if T0 *and* T2 are both valid, T1 cannot also be
# valid (mutual exclusivity built into both predicates), so the fork can
# fire at most once per Gaussian for any single binary search.
# ---------------------------------------------------------------------------

VALID_FORK_HEURISTICS = ("furthest", "nearest", "mean", "max_grad")


def _pick_three_way_main(
    valid_T0: torch.Tensor,
    valid_T1: torch.Tensor,
    valid_T2: torch.Tensor,
):
    """Return (pick_T0, pick_T1, pick_T2) for the MAIN bracket.

    Main always prefers T0 when both T0 and T2 are valid (T2 then goes into
    the second bracket via the caller).  T1 is mutually exclusive with both.
    """
    pick_T0 = valid_T0
    pick_T1 = valid_T1
    pick_T2 = valid_T2 & ~valid_T0
    return pick_T0, pick_T1, pick_T2


def _select_by_heuristic(
    s_main:    torch.Tensor,   # (N, 3) main converged surface point
    s_alt:     torch.Tensor,   # (N, 3) alt converged surface point (NaN where unset)
    forked:    torch.Tensor,   # (N,) bool
    centers:   torch.Tensor,   # (N, 3)
    normals:   torch.Tensor,   # (N, 3)
    heuristic: str,
    grad_eval=None,            # optional callable: pts (M,3) -> grad_mag (M,)
):
    """Resolve forked rows by the chosen heuristic.  Returns (chosen, used_alt).

    Non-forked rows always take s_main.  Forked rows compare s_main vs s_alt:
      - 'furthest' : pick the one with larger |t·n|
      - 'nearest'  : pick the one with smaller |t·n|
      - 'mean'     : average the two surface points
      - 'max_grad' : pick the one with larger |dα/dt| (requires grad_eval)
    """
    if heuristic not in VALID_FORK_HEURISTICS:
        raise ValueError(f"Unknown fork heuristic {heuristic!r}; "
                         f"expected one of {VALID_FORK_HEURISTICS}")

    used_alt = torch.zeros_like(forked)
    chosen   = s_main.clone()
    if not forked.any():
        return chosen, used_alt

    if heuristic == "mean":
        avg = 0.5 * (s_main + s_alt)
        chosen = torch.where(forked.unsqueeze(-1), avg, s_main)
        used_alt = forked.clone()  # both contributed
        return chosen, used_alt

    if heuristic == "max_grad":
        if grad_eval is None:
            raise ValueError("heuristic='max_grad' requires grad_eval callable")
        idx = forked.nonzero(as_tuple=True)[0]
        g_main = grad_eval(s_main[idx])  # (M,)
        g_alt  = grad_eval(s_alt[idx])
        prefer_alt = g_alt > g_main      # (M,)
        used_alt[idx] = prefer_alt
    else:
        t_main_abs = ((s_main - centers) * normals).sum(dim=1).abs()
        t_alt_abs  = ((s_alt  - centers) * normals).sum(dim=1).abs()
        if heuristic == "furthest":
            prefer_alt_full = t_alt_abs > t_main_abs
        else:  # 'nearest'
            prefer_alt_full = t_alt_abs < t_main_abs
        used_alt = forked & prefer_alt_full

    chosen = torch.where(used_alt.unsqueeze(-1), s_alt, s_main)
    return chosen, used_alt


# ---------------------------------------------------------------------------
# Normal extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def get_gaussian_normals(gaussians) -> torch.Tensor:
    """Extract per-Gaussian surface normals (unoriented) from the covariance.

    The normal direction is the column of the rotation matrix R that belongs
    to the **minimum-scale axis** — the shortest axis of the Gaussian ellipsoid,
    which points perpendicular to the locally represented surface patch.

    This is the Python equivalent of the CUDA ``find_min_from_triple`` +
    column-extraction inside ``computeCov2D`` in the diff-gaussian-rasterizer.
    ``find_min_from_triple`` is a ``__device__ __forceinline__`` function and
    has no Python binding; the equivalent here is a single ``argmin`` call.

    Returns
    -------
    (N, 3) unit float32 tensor on CUDA.
    """
    # R: (N, 3, 3)  columns are the principal axes of the Gaussian ellipsoid
    R = build_rotation(gaussians.get_rotation)           # uses existing util

    # Scaling: (N, 3) — exp already applied by get_scaling
    scales = gaussians.get_scaling                       # (N, 3) on CUDA

    # Index of the smallest scale per Gaussian
    min_idx = scales.argmin(dim=1)                       # (N,)

    N = R.shape[0]
    # Gather the column of R at min_idx[i] for each Gaussian i
    # R[:, :, min_idx[i]]  →  expand min_idx to (N, 3, 1) for gather
    idx = min_idx[:, None, None].expand(N, 3, 1)        # (N, 3, 1)
    normals = R.gather(2, idx).squeeze(2)                # (N, 3)
    return normals                                       # already unit-length


# ---------------------------------------------------------------------------
# SDF via binary search
# ---------------------------------------------------------------------------

@torch.no_grad()
def calculate_centers_sdf(
    gaussians,
    views,
    pipeline,
    background: torch.Tensor,
    kernel_size: float,
    n_binary_steps: int = 15,
    surface_type: str | None = None,
    mesh_path: str | None = None,
    raw_data_path: str | None = None,
    force_surface_aware: bool = True,
    tau: float = 0.5,
    off_normal_eps: float = 0.0,
    side_override: str | None = None,
    search_mode: str | None = None,
    fork_heuristic: str = "furthest",
) -> torch.Tensor:
    """Compute signed distance for each Gaussian center via binary search.

    The surface is the implicit iso-surface of the alpha-SDF field
    (``evaluage_alpha == 0.5``, i.e. ``alpha_integrated == 0.5``).

    Parameters
    ----------
    gaussians : GaussianModel
    views : list of training cameras
    pipeline, background, kernel_size : rendering parameters
    n_binary_steps : number of binary-search refinement steps (default 12)
    surface_type : polynomial surface type — if given, uses
        ``evaluage_alpha_surface_aware`` for majority-side camera filtering.
    mesh_path : path to GT mesh — if given, also uses
        ``evaluage_alpha_surface_aware`` for trimesh-based side filtering.
    raw_data_path : root of raw polynomial data (used with surface_type for
        trimesh camera filtering).
    force_surface_aware : if True, always use surface-aware evaluator
        (requires surface_type or mesh_path).

    Returns
    -------
    (N,) float32 tensor on CPU.  ``inf`` entries are floaters.
    """
    # ---- Choose alpha evaluator based on parameters -------------------------
    use_surface_aware = force_surface_aware or bool(surface_type or mesh_path)
    
    if use_surface_aware and not (surface_type or mesh_path):
        raise ValueError(
            "force_surface_aware=True requires surface_type or mesh_path to be set"
        )

    def alpha_eval(pts: torch.Tensor, side: str | None = None) -> torch.Tensor:
        """Return sdf tensor (N,) for arbitrary points.
        side: None = use side_override (or majority if also None), 'above'/'below' = explicit."""
        effective_side = side if side is not None else side_override
        if use_surface_aware:
            return evaluage_alpha_surface_aware(
                pts, views, gaussians, pipeline, background, kernel_size,
                surface_type=surface_type,
                mesh_path=mesh_path,
                raw_data_path=raw_data_path,
                side_override=effective_side,
                tau=tau,
            )
        else:
            return evaluage_alpha(pts, views, gaussians, pipeline, background, kernel_size)

    # ---- Normals and probe points -------------------------------------------
    centers = gaussians.get_xyz.detach().contiguous()    # (N, 3) on CUDA
    normals = get_gaussian_normals(gaussians)             # (N, 3) on CUDA, unoriented

    min_scale = gaussians.get_scaling.min(dim=1).values  # (N,) on CUDA
    max_scale = gaussians.get_scaling.max(dim=1).values  # (N,) on CUDA
    # Orientation uses K_RADIUS_BRACKET (the tuned single-rung default, e.g. 8).
    # The ladder is a per-Gaussian refinement applied AFTER orientation: it tries
    # each k in K_RADIUS_BRACKET_LADDER from smallest to largest and picks the
    # FIRST valid bracket per Gaussian.  Going much beyond K_RADIUS_BRACKET puts
    # both probes outside the alpha-bell (eff_sdf=+0.5 on both sides) → bracket
    # invalid; going much under it puts both probes inside (eff_sdf<0 on both
    # sides).  The ladder lets us pick the right rung per Gaussian.
    k_orient = float(K_RADIUS_BRACKET)
    radius = k_orient * max_scale                         # bracket: k_orient × max_scale
    print(f"  Bracket radius ({k_orient}×max_scale, ladder={K_RADIUS_BRACKET_LADDER}): "
          f"min={radius.min():.5f}  median={radius.median():.5f}  max={radius.max():.5f}")
    print(f"  Deriv eps_0 ({K_EPS_DERIV}×min_scale): "
          f"min={(K_EPS_DERIV*min_scale).min():.6f}  median={(K_EPS_DERIV*min_scale).median():.6f}")

    print(f"  Using tau={tau:.4f}")

    # =========================================================================
    # STEP 1: Orient normal outward.
    #
    # Surface case (side_override is not None — polynomial surface):
    #   The outward normal of z=f(x,y) always has N_z > 0.  Flip any normal
    #   whose z-component is negative.  This works for both 'below' and 'above'
    #   since the mathematical outward normal is surface-geometry-defined, not
    #   camera-side-defined.
    #
    # General case (side_override is None — TOSCA / mesh_path):
    #   Use SDF-consistency: probe center±radius·n and flip if the lo-probe
    #   is more inside than the hi-probe.  Cache the probe evaluations for
    #   reuse in Step 2.
    # =========================================================================
    _sdf_lo_cached: torch.Tensor | None = None
    _sdf_hi_cached: torch.Tensor | None = None

    if side_override is not None:
        # Surface case: z-component flip to ensure N_z > 0.
        flip = normals[:, 2] < 0
        normals = torch.where(flip[:, None], -normals, normals)
        n_flipped = int(flip.sum())
        print(f"  Normal orientation (z-flip): flipped {n_flipped}/{normals.shape[0]} "
              f"normals to ensure N_z > 0")
    else:
        # General case: SDF-consistency orientation.
        p_lo_probe = centers - radius[:, None] * normals
        p_hi_probe = centers + radius[:, None] * normals
        print("  Evaluating bracket probes for normal orientation...")
        sdf_lo_probe = alpha_eval(p_lo_probe)   # 0.5 − alpha at center−r·n
        sdf_hi_probe = alpha_eval(p_hi_probe)   # 0.5 − alpha at center+r·n
        # Well-oriented normal n points OUTWARD from the body, so:
        #   p_lo = center − r·n is INSIDE  → alpha high → sdf_lo_probe < 0
        #   p_hi = center + r·n is OUTSIDE → alpha low  → sdf_hi_probe > 0
        # i.e. correct orientation has sdf_lo < sdf_hi.  Flip when sdf_lo > sdf_hi.
        # Mirror the swap so that after flip the (lo, hi) pair refers to the
        # bracket along the NEW (post-flip) normal direction.
        flip = sdf_lo_probe > sdf_hi_probe
        normals = torch.where(flip[:, None], -normals, normals)
        sdf_lo_probe_final = torch.where(flip, sdf_hi_probe, sdf_lo_probe)
        sdf_hi_probe_final = torch.where(flip, sdf_lo_probe, sdf_hi_probe)
        n_flipped = int(flip.sum())
        print(f"  Normal orientation (sdf-consistency): flipped {n_flipped}/{normals.shape[0]}")
        N_orient = normals.shape[0]
        both_out = (sdf_lo_probe > 0) & (sdf_hi_probe > 0)
        both_in  = (sdf_lo_probe < 0) & (sdf_hi_probe < 0)
        print(f"  Orientation quality: both_outside={int(both_out.sum())}/{N_orient}  "
              f"both_inside={int(both_in.sum())}/{N_orient}  "
              f"(ambiguous — flip unreliable for these; both_outside=k too large, "
              f"both_inside=k too small)")
        # Cache for Step 2 reuse
        _sdf_lo_cached = sdf_lo_probe_final
        _sdf_hi_cached = sdf_hi_probe_final

    # =========================================================================
    # STEP 2: Find the surface crossing along the normal axis.
    #
    # evaluage_alpha_surface_aware returns (0.5 − alpha) with min aggregation
    # over all cameras.  A point outside the Gaussian cloud (above the surface
    # when normal points outward) has low alpha → high (0.5−alpha) → eff_sdf>0.
    # A point inside the cloud has high alpha → eff_sdf < 0.
    # sign_factor = +1 throughout (no camera-side inversion needed).
    # =========================================================================
    sign_factor = 1.0

    def eff_sdf_at(pts: torch.Tensor) -> torch.Tensor:
        """Effective SDF: positive = outside, negative = inside."""
        return sign_factor * alpha_eval(pts)

    p_left  = centers - radius[:, None] * normals   # in −normal direction
    p_right = centers + radius[:, None] * normals   # in +normal direction

    # Reuse cached bracket evaluations from Step 1 when available.
    if _sdf_lo_cached is not None:
        esdf_left  = sign_factor * _sdf_lo_cached
        esdf_right = sign_factor * _sdf_hi_cached
    else:
        print("  Evaluating eff_sdf at left bracket (center − r·n)...")
        esdf_left  = eff_sdf_at(p_left)
        print("  Evaluating eff_sdf at right bracket (center + r·n)...")
        esdf_right = eff_sdf_at(p_right)

    print("  Evaluating eff_sdf at Gaussian centers...")
    esdf_center = eff_sdf_at(centers)

    # Diagnostic: what fraction of brackets have the expected sign pattern?
    n_left_outside  = int((esdf_left  > 0).sum())
    n_right_outside = int((esdf_right > 0).sum())
    n_center_inside = int((esdf_center < 0).sum())
    print(f"  eff_sdf bracket diagnostics (k={k_orient}): "
          f"left>0={n_left_outside}/{centers.shape[0]}  "
          f"right>0={n_right_outside}/{centers.shape[0]}  "
          f"center<0={n_center_inside}/{centers.shape[0]}")

    # ---- Adaptive bracket ladder (Mode A) ----------------------------------
    # Per-Gaussian: try each k in K_RADIUS_BRACKET_LADDER from smallest to
    # largest; assign the FIRST valid bracket (esdf_left<0 AND esdf_right>0).
    # Rationale:
    #   - At k too large, both probes leave the alpha-bell → both eff_sdf>0 →
    #     bracket invalid.
    #   - At k too small, both probes stay inside the bell → both eff_sdf<0 →
    #     bracket invalid.
    #   - The right k depends on per-Gaussian max_scale vs the local mesh
    #     geometry, hence the per-Gaussian ladder.
    # Gaussians with no valid bracket at any rung remain with esdf at the last
    # tried rung (still invalid) → caught by floater_A downstream.
    # Modes B/C are unaffected (they use their own brackets and don't touch
    # esdf_left/right).
    if len(K_RADIUS_BRACKET_LADDER) > 1 or K_RADIUS_BRACKET_LADDER[0] != k_orient:
        ladder = sorted(K_RADIUS_BRACKET_LADDER)
        N = centers.shape[0]
        # assigned[i] = True once a valid bracket has been locked in for row i.
        assigned = torch.zeros(N, dtype=torch.bool, device=centers.device)
        k_used   = torch.full((N,), float('nan'),
                              dtype=max_scale.dtype, device=centers.device)
        # Start from the orient bracket: it will be the (likely) candidate for
        # rung == k_orient and reused via the cache.
        p_left_per  = p_left.clone()
        p_right_per = p_right.clone()
        el_per      = esdf_left.clone()
        er_per      = esdf_right.clone()
        for k_try in ladder:
            if k_try == k_orient:
                el_k, er_k = esdf_left, esdf_right
                p_l_k, p_r_k = p_left, p_right
            else:
                r_try = float(k_try) * max_scale
                p_l_k = centers - r_try[:, None] * normals
                p_r_k = centers + r_try[:, None] * normals
                print(f"  [Ladder] Probing bracket at k={k_try} ...")
                el_k = eff_sdf_at(p_l_k)
                er_k = eff_sdf_at(p_r_k)
            valid_k = (el_k < 0) & (er_k > 0)
            take = valid_k & (~assigned)
            n_take = int(take.sum())
            n_valid = int(valid_k.sum())
            print(f"    k={k_try}: valid={n_valid}/{N}  newly_assigned={n_take}")
            if n_take > 0:
                p_left_per  = torch.where(take[:, None], p_l_k, p_left_per)
                p_right_per = torch.where(take[:, None], p_r_k, p_right_per)
                el_per      = torch.where(take, el_k, el_per)
                er_per      = torch.where(take, er_k, er_per)
                k_used      = torch.where(take, torch.full_like(k_used, float(k_try)), k_used)
                assigned    = assigned | take
        # Fall-back for never-assigned rows: keep the orient bracket so the
        # downstream floater check (esdf_left>0 | esdf_right<0) still flags them.
        # Replace working bracket with the per-Gaussian selection.
        p_left, p_right, esdf_left, esdf_right = p_left_per, p_right_per, el_per, er_per
        n_unassigned = int((~assigned).sum())
        uniq = sorted({float(k) for k in K_RADIUS_BRACKET_LADDER})
        hist = {k: int((k_used == k).sum()) for k in uniq}
        print(f"  [Ladder] k_used histogram: {hist}  unassigned(floaters)={n_unassigned}")

    # ---- Standard path: center is OUTSIDE (esdf_center >= 0) ---------------
    # Centres outside the Gaussian cloud are floaters: there is no surface
    # near them in either bracket direction.
    center_inside = esdf_center < 0                    # (N,) bool

    floater_left_out   = esdf_left  > 0                 # left bracket outside
    floater_right_in  = esdf_right < 0                 # right bracket inside
    use_standard      = torch.zeros_like(center_inside) # standard path disabled

    print(f"  Gaussian routing: center_inside={int(center_inside.sum())}  "
          f"left_outside={int(floater_left_out.sum())}  "
          f"right_inside={int(floater_right_in.sum())}")

    # Allocate output surface_pt tensor; fill with center initially.
    surface_pt = centers.clone()

    # ---- Resolve search mode -------------------------------------------------
    # `search_mode` is the new, decoupled selector ('alpha' / 'derivative' /
    # 'laplacian').  When None, fall back to the historical dispatch:
    # side_override == 'all_cameras' → Mode B (derivative); else → Mode A.
    if search_mode is None:
        resolved_mode = 'derivative' if side_override == 'all_cameras' else 'alpha'
    else:
        if search_mode not in ('alpha', 'derivative', 'laplacian'):
            raise ValueError(f"Unknown search_mode={search_mode!r}; "
                             "expected 'alpha', 'derivative', or 'laplacian'.")
        resolved_mode = search_mode
    print(f"  Search mode: {resolved_mode}  (side_override={side_override})")
    if fork_heuristic not in VALID_FORK_HEURISTICS:
        raise ValueError(f"fork_heuristic={fork_heuristic!r} not in {VALID_FORK_HEURISTICS}")
    print(f"  Fork heuristic: {fork_heuristic}")

    # Floater masks initialised; only the running-mode's mask is populated.
    floater_A = torch.zeros(centers.shape[0], dtype=torch.bool, device=centers.device)
    floater_B = torch.zeros(centers.shape[0], dtype=torch.bool, device=centers.device)
    floater_C = torch.zeros(centers.shape[0], dtype=torch.bool, device=centers.device)

    if resolved_mode == 'derivative':
        # =====================================================================
        # MODE B: Derivative zero-crossing search (all cameras, 360°).
        #
        # With all cameras + min aggregation the alpha field is bell-shaped
        # along the outward normal: it peaks at the GT surface.  We binary-
        # search for the zero of d_alpha/dt (equivalently d_esdf/dt = 0).
        #
        # d = esdf(p+ε·n) − esdf(p−ε·n)
        #   = [tau−alpha(p+ε·n)] − [tau−alpha(p−ε·n)]
        #   = alpha(p−ε·n) − alpha(p+ε·n)
        #
        # At q_lo (alpha rising in +n): alpha(q_lo+ε·n)>alpha(q_lo−ε·n) → d<0
        # At q_hi (alpha falling in +n): alpha(q_hi+ε·n)<alpha(q_hi−ε·n) → d>0
        # So the bracket [q_lo, q_hi] straddles the zero derivative.
        #
        # center_outside Gaussians have no bell-peak signal → floater.
        # =====================================================================
        # Mode B bracket: center ± K_DERIV×max_scale·n
        # Chosen to sit inside the bell's gradient zone (HWHM ≈ 0.41×max_scale).
        # At k=0.5: lo is on the ascending slope, hi is on the descending slope
        # for any Gaussian within 0.5×max_scale of the surface.
        q_lo = centers - K_DERIV * max_scale[:, None] * normals
        q_hi = centers + K_DERIV * max_scale[:, None] * normals
        eps_deriv = K_EPS_DERIV * max_scale   # (N,) finite-diff step

        print("  [Mode B] Checking derivative signs at bracket endpoints...")
        eps_n_b = eps_deriv[:, None] * normals
        d_lo = eff_sdf_at(q_lo + eps_n_b) - eff_sdf_at(q_lo - eps_n_b)
        d_hi = eff_sdf_at(q_hi + eps_n_b) - eff_sdf_at(q_hi - eps_n_b)
        # Valid bracket: d_lo < 0 (ascending) AND d_hi > 0 (descending)
        # i.e. peak is bracketed between q_lo and q_hi
        valid_bracket = center_inside & (d_lo < 0) & (d_hi > 0)
        floater_B = ~valid_bracket
        print(f"  [Mode B] Derivative bracket: "
              f"valid={int(valid_bracket.sum())}/{int(center_inside.sum())}  "
              f"no_bracket_floater={int(floater_B.sum())}")

        # ---- Derivative binary search (sparse fork second-bracket) ---------
        #
        # Maintain ONE main bracket (bs_lo, bs_hi) initialised to (q_lo, q_hi).
        # On the FIRST step where T0 AND T2 are both valid for a row, the
        # main bracket descends into T0 and (sec_lo, sec_hi) — NaN-init —
        # is populated with T2 for that row.  On every subsequent step the
        # main bracket steps as usual; the second bracket is stepped (using
        # the same routine) only on rows where it is populated (`forked`).
        bs_lo = q_lo.clone()
        bs_hi = q_hi.clone()
        nan = float("nan")
        sec_lo  = torch.full_like(bs_lo, nan)
        sec_hi  = torch.full_like(bs_hi, nan)
        forked_b = torch.zeros(centers.shape[0], dtype=torch.bool, device=centers.device)
        # ε fixed at K_EPS_DERIV×max_scale (no halving) — keeps the finite
        # difference proportional to the bell width throughout the search.
        eps_fixed = eps_deriv[:, None] * normals        # (N, 3)

        def _step_mode_b(bs_lo: torch.Tensor, bs_hi: torch.Tensor,
                          row_mask: torch.Tensor):
            """One Mode B binary-search step restricted to rows in row_mask.

            Updates bs_lo/bs_hi in-place.  Returns (both_full, q_lo_full,
            q_hi_full) where both_full is the per-row 'both T0 & T2 valid'
            mask (full N-length, False outside row_mask & center_inside_b),
            and q_lo_full / q_hi_full are the inner three-way midpoints
            (NaN where unused).  These are needed by the caller to populate
            the SECOND bracket on a fork.
            """
            N = bs_lo.shape[0]
            both_full = torch.zeros(N, dtype=torch.bool, device=bs_lo.device)
            q_lo_full = torch.full_like(bs_lo, float("nan"))
            q_hi_full = torch.full_like(bs_hi, float("nan"))

            if not row_mask.any():
                return both_full, q_lo_full, q_hi_full

            center_inside_b = torch.zeros(N, dtype=torch.bool, device=bs_lo.device)
            t_lo = ((bs_lo - centers) * normals).sum(dim=1)
            t_hi = ((bs_hi - centers) * normals).sum(dim=1)
            center_inside_b = row_mask & (t_lo * t_hi < 0)

            # --- Three-interval path -----------------------------------------
            in_idx = center_inside_b
            if in_idx.any():
                q_lo_s = (bs_lo[in_idx] + centers[in_idx]) / 2.0
                q_hi_s = (centers[in_idx] + bs_hi[in_idx]) / 2.0
                eps_in = eps_fixed[in_idx]
                d_lo_s = (eff_sdf_at(q_lo_s + eps_in / 2) -
                          eff_sdf_at(q_lo_s - eps_in / 2))
                d_hi_s = (eff_sdf_at(q_hi_s + eps_in / 2) -
                          eff_sdf_at(q_hi_s - eps_in / 2))

                valid_T0 = d_lo_s > 0
                valid_T1 = (d_lo_s < 0) & (d_hi_s > 0)
                valid_T2 = d_hi_s < 0
                both_in  = valid_T0 & valid_T2

                pick_T0, pick_T1, pick_T2 = _pick_three_way_main(
                    valid_T0, valid_T1, valid_T2
                )

                new_lo = bs_lo[in_idx].clone()
                new_hi = bs_hi[in_idx].clone()
                new_lo = torch.where(pick_T1.unsqueeze(-1), q_lo_s, new_lo)
                new_lo = torch.where(pick_T2.unsqueeze(-1), q_hi_s, new_lo)
                new_hi = torch.where(pick_T0.unsqueeze(-1), q_lo_s, new_hi)
                new_hi = torch.where(pick_T1.unsqueeze(-1), q_hi_s, new_hi)
                bs_lo[in_idx] = new_lo
                bs_hi[in_idx] = new_hi

                both_full[in_idx]  = both_in
                q_lo_full[in_idx] = q_lo_s
                q_hi_full[in_idx] = q_hi_s

            # --- Two-interval fallback ---------------------------------------
            out = row_mask & (~center_inside_b)
            if out.any():
                q_mid = (bs_lo[out] + bs_hi[out]) / 2.0
                eps_out = eps_fixed[out]
                d_mid = (eff_sdf_at(q_mid + eps_out) -
                         eff_sdf_at(q_mid - eps_out))
                ascending_mid = (d_mid < 0).unsqueeze(-1)
                bs_lo[out] = torch.where(ascending_mid,  q_mid, bs_lo[out])
                bs_hi[out] = torch.where(~ascending_mid, q_mid, bs_hi[out])
            return both_full, q_lo_full, q_hi_full

        all_rows = torch.ones(centers.shape[0], dtype=torch.bool, device=centers.device)
        for step in range(n_binary_steps):
            # Snapshot original upper of the MAIN bracket — we need it to
            # populate the SECOND bracket on a fresh fork (T2 = [q_hi_s, bs_hi_orig]).
            bs_hi_orig = bs_hi.clone()
            both_main, q_lo_full, q_hi_full = _step_mode_b(bs_lo, bs_hi, all_rows)
            new_fork = both_main & (~forked_b)
            if new_fork.any():
                sec_lo[new_fork] = q_hi_full[new_fork]   # T2 lower endpoint
                sec_hi[new_fork] = bs_hi_orig[new_fork]  # T2 upper endpoint
                forked_b = forked_b | new_fork
            # Step the second bracket only on rows where it is populated.
            if forked_b.any():
                _step_mode_b(sec_lo, sec_hi, forked_b)

        mid_main = (bs_lo + bs_hi) / 2.0
        mid_alt  = (sec_lo + sec_hi) / 2.0   # NaN where not forked

        def _grad_mag_b(pts: torch.Tensor) -> torch.Tensor:
            """|dα/dt| ≈ |esdf(p+ε·n) − esdf(p−ε·n)| / (2ε); used by 'max_grad'."""
            # pts is a subset of forked rows (M, 3); look up matching ε via index
            # is impossible here — instead use a fixed ε proportional to the
            # local max_scale of those rows.  We pass the precomputed eps_fixed
            # in via closure; align by re-deriving the row indices from sec_lo
            # NaN check is awkward.  Simpler: caller filters and supplies M-aligned
            # eps_fixed via partial — done below.
            raise NotImplementedError  # supplanted by inline lambda

        # Build a row-aligned grad evaluator for the forked subset.
        def _grad_mag_at(pts: torch.Tensor, row_idx: torch.Tensor) -> torch.Tensor:
            eps_n_g = eps_fixed[row_idx]   # (M, 3)
            d = eff_sdf_at(pts + eps_n_g) - eff_sdf_at(pts - eps_n_g)
            return d.abs()

        # Wrap to match _select_by_heuristic's grad_eval(pts) signature.
        # We need to know which row each pt corresponds to.  _select_by_heuristic
        # calls grad_eval(s_main[idx]) and grad_eval(s_alt[idx]); both are indexed
        # by the SAME `idx = forked.nonzero(as_tuple=True)[0]`.  So we capture
        # that idx here once.
        forked_idx_b = forked_b.nonzero(as_tuple=True)[0]
        grad_eval_b = (lambda pts: _grad_mag_at(pts, forked_idx_b))

        deriv_pt, used_alt_b = _select_by_heuristic(
            mid_main, mid_alt, forked_b, centers, normals,
            heuristic=fork_heuristic, grad_eval=grad_eval_b,
        )
        print(f"  [Mode B] Fork ({fork_heuristic}): "
              f"forked={int(forked_b.sum())}  alt_chosen={int(used_alt_b.sum())}")

        write_deriv = valid_bracket
        surface_pt  = torch.where(write_deriv.unsqueeze(-1), deriv_pt, surface_pt)

    elif resolved_mode == 'alpha':
        # =====================================================================
        # MODE A: Cone cameras (side_override in ('below','above') or None).
        #
        # • center_inside  → 4-probe dual-crossing (midpoint ≈ GT surface)
        # • center_outside → single alpha=tau crossing if bracket has sign flip
        # =====================================================================
        floater_A = (esdf_left > 0) | (esdf_right < 0)
        fixable_floaters = floater_A & center_inside
        genuine_floaters = floater_A & (~center_inside)
        print(f"  Mode A floater breakdown: "
              f"fixable(bracket_miss)={int(fixable_floaters.sum())}  "
              f"genuine(no_alpha_coverage)={int(genuine_floaters.sum())}")

        # ---- Alpha=tau binary search (sparse fork second-bracket) ----------
        #
        # Single MAIN bracket (p_left, p_right, esdf_l, esdf_r); NaN-init
        # SECOND bracket (sec_l, sec_r, sec_esdf_l, sec_esdf_r) populated
        # only on T0&T2 fork.  Each bracket carries its OWN cached endpoint
        # esdf values, kept in lockstep with the endpoints — needed because
        # the second bracket spans T2 = [q_hi_s, p_right_orig] which has
        # endpoint esdf values different from the main bracket's.
        nan = float("nan")
        bs_l = p_left.clone();    bs_r = p_right.clone()
        esdf_bl = esdf_left.clone();  esdf_br = esdf_right.clone()
        sec_l = torch.full_like(bs_l, nan)
        sec_r = torch.full_like(bs_r, nan)
        sec_esdf_l = torch.full((centers.shape[0],), nan, device=bs_l.device)
        sec_esdf_r = torch.full((centers.shape[0],), nan, device=bs_l.device)
        forked_a = torch.zeros(centers.shape[0], dtype=torch.bool, device=centers.device)

        # ---- Floater recovery: shifted and midpoint bracket search -----------
        # For Gaussians where [center-r·n, center+r·n] has no sign flip, try:
        #   up  = [center+r·n,   center+2r·n]   (surface above, reuse p_right)
        #   dn  = [center-2r·n,  center-r·n]    (surface below, reuse p_left)
        #   mid = [center-0.5r·n, center+0.5r·n] (half-width around center)
        # r = k_orient × max_scale per Gaussian.  Priority: up > dn > mid.
        # Recovered floaters update bs_l/bs_r and join the main binary search.
        if floater_A.any():
            f_idx = floater_A.nonzero(as_tuple=True)[0]   # (n_f,) global indices
            r_f   = radius[f_idx]                          # (n_f,) per-Gaussian radii

            # Up bracket: left = p_right (cached), right = center + 2r·n
            esdf_up_l = esdf_right[f_idx]                  # reuse cached value
            p_up_r_f  = centers[f_idx] + 2.0 * r_f[:, None] * normals[f_idx]
            esdf_up_r = eff_sdf_at(p_up_r_f)
            up_valid  = (esdf_up_l < 0) & (esdf_up_r > 0)

            # Down bracket: left = center - 2r·n, right = p_left (cached)
            esdf_dn_r = esdf_left[f_idx]                   # reuse cached value
            p_dn_l_f  = centers[f_idx] - 2.0 * r_f[:, None] * normals[f_idx]
            esdf_dn_l = eff_sdf_at(p_dn_l_f)
            dn_valid  = (~up_valid) & (esdf_dn_l < 0) & (esdf_dn_r > 0)

            # Mid bracket: [center - 0.5r·n, center + 0.5r·n]
            p_mid_l_f  = centers[f_idx] - 0.5 * r_f[:, None] * normals[f_idx]
            p_mid_r_f  = centers[f_idx] + 0.5 * r_f[:, None] * normals[f_idx]
            esdf_mid_l = eff_sdf_at(p_mid_l_f)
            esdf_mid_r = eff_sdf_at(p_mid_r_f)
            mid_valid  = (~up_valid) & (~dn_valid) & (esdf_mid_l < 0) & (esdf_mid_r > 0)

            recovered = up_valid | dn_valid | mid_valid
            n_up   = int(up_valid.sum())
            n_dn   = int(dn_valid.sum())
            n_mid  = int(mid_valid.sum())
            n_still = int((~recovered).sum())
            print(f"  Floater recovery: up={n_up}  dn={n_dn}  mid={n_mid}  "
                  f"still_floater={n_still}")
            if n_dn > 0:
                print(f"  WARNING: {n_dn} floaters recovered via down bracket "
                      f"(surface in -normal direction, check orientation)")

            # Update binary-search starting brackets for recovered floaters
            if n_up > 0:
                g = f_idx[up_valid]
                bs_l[g]    = p_right[g]
                bs_r[g]    = p_up_r_f[up_valid]
                esdf_bl[g] = esdf_right[g]
                esdf_br[g] = esdf_up_r[up_valid]
            if n_dn > 0:
                g = f_idx[dn_valid]
                bs_l[g]    = p_dn_l_f[dn_valid]
                bs_r[g]    = p_left[g]
                esdf_bl[g] = esdf_dn_l[dn_valid]
                esdf_br[g] = esdf_left[g]
            if n_mid > 0:
                g = f_idx[mid_valid]
                bs_l[g]    = p_mid_l_f[mid_valid]
                bs_r[g]    = p_mid_r_f[mid_valid]
                esdf_bl[g] = esdf_mid_l[mid_valid]
                esdf_br[g] = esdf_mid_r[mid_valid]

            # Remove recovered floaters from floater mask
            floater_A[f_idx[recovered]] = False

        def _step_mode_a(pL: torch.Tensor, pR: torch.Tensor,
                          eL: torch.Tensor, eR: torch.Tensor,
                          row_mask: torch.Tensor):
            """One Mode A step on a single bracket restricted to row_mask.
            Mutates pL/pR/eL/eR in place.  Returns
            (both_full, q_lo_full, q_hi_full, esdf_qlo_full, esdf_qhi_full)
            so the caller can populate the SECOND bracket on a fresh fork."""
            N = pL.shape[0]
            both_full   = torch.zeros(N, dtype=torch.bool, device=pL.device)
            q_lo_full   = torch.full_like(pL, float("nan"))
            q_hi_full   = torch.full_like(pR, float("nan"))
            eqlo_full   = torch.full((N,), float("nan"), device=pL.device)
            eqhi_full   = torch.full((N,), float("nan"), device=pL.device)
            if not row_mask.any():
                return both_full, q_lo_full, q_hi_full, eqlo_full, eqhi_full

            t_lo = ((pL - centers) * normals).sum(dim=1)
            t_hi = ((pR - centers) * normals).sum(dim=1)
            center_inside = row_mask & (t_lo * t_hi < 0)

            in_idx = center_inside
            if in_idx.any():
                q_lo = (pL[in_idx] + centers[in_idx]) / 2.0
                q_hi = (centers[in_idx] + pR[in_idx]) / 2.0
                esdf_q_lo = eff_sdf_at(q_lo)
                esdf_q_hi = eff_sdf_at(q_hi)
                eL_in = eL[in_idx]
                eR_in = eR[in_idx]
                valid_T0 = (eL_in     < 0) & (esdf_q_lo > 0)
                valid_T1 = (esdf_q_lo < 0) & (esdf_q_hi > 0)
                valid_T2 = (esdf_q_hi < 0) & (eR_in     > 0)
                both_in  = valid_T0 & valid_T2
                pick_T0, pick_T1, pick_T2 = _pick_three_way_main(valid_T0, valid_T1, valid_T2)

                new_l = pL[in_idx].clone();  new_r = pR[in_idx].clone()
                new_eL = eL_in.clone();      new_eR = eR_in.clone()
                # T1: shrink to (q_lo, q_hi)
                new_l  = torch.where(pick_T1.unsqueeze(-1), q_lo, new_l)
                new_r  = torch.where(pick_T1.unsqueeze(-1), q_hi, new_r)
                new_eL = torch.where(pick_T1, esdf_q_lo, new_eL)
                new_eR = torch.where(pick_T1, esdf_q_hi, new_eR)
                # T0 (main pick): shrink to (pL, q_lo)  → only update right
                new_r  = torch.where(pick_T0.unsqueeze(-1), q_lo, new_r)
                new_eR = torch.where(pick_T0, esdf_q_lo, new_eR)
                # T2: shrink to (q_hi, pR)  → only update left
                new_l  = torch.where(pick_T2.unsqueeze(-1), q_hi, new_l)
                new_eL = torch.where(pick_T2, esdf_q_hi, new_eL)
                pL[in_idx] = new_l;  pR[in_idx] = new_r
                eL[in_idx] = new_eL; eR[in_idx] = new_eR

                both_full[in_idx] = both_in
                q_lo_full[in_idx] = q_lo
                q_hi_full[in_idx] = q_hi
                eqlo_full[in_idx] = esdf_q_lo
                eqhi_full[in_idx] = esdf_q_hi

            # Two-interval fallback
            out = row_mask & (~center_inside)
            if out.any():
                q_mid = (pL[out] + pR[out]) / 2.0
                q_mid_esdf = eff_sdf_at(q_mid)
                eL_out = eL[out]; eR_out = eR[out]
                v_T0 = (eL_out     < 0) & (q_mid_esdf > 0)
                v_T1 = (q_mid_esdf < 0) & (eR_out     > 0)
                pL[out]  = torch.where(v_T1.unsqueeze(-1), q_mid, pL[out])
                pR[out]  = torch.where(v_T0.unsqueeze(-1), q_mid, pR[out])
                eL[out]  = torch.where(v_T1, q_mid_esdf, eL_out)
                eR[out]  = torch.where(v_T0, q_mid_esdf, eR_out)
            return both_full, q_lo_full, q_hi_full, eqlo_full, eqhi_full

        all_rows_a = torch.ones(centers.shape[0], dtype=torch.bool, device=centers.device)
        for step in range(n_binary_steps):
            pR_orig    = bs_r.clone()
            esdf_R_orig = esdf_br.clone()
            both_main, q_lo_full, q_hi_full, eq_lo_full, eq_hi_full = \
                _step_mode_a(bs_l, bs_r, esdf_bl, esdf_br, all_rows_a)
            new_fork = both_main & (~forked_a)
            if new_fork.any():
                sec_l[new_fork]      = q_hi_full[new_fork]
                sec_r[new_fork]      = pR_orig[new_fork]
                sec_esdf_l[new_fork] = eq_hi_full[new_fork]
                sec_esdf_r[new_fork] = esdf_R_orig[new_fork]
                forked_a = forked_a | new_fork
            if forked_a.any():
                _step_mode_a(sec_l, sec_r, sec_esdf_l, sec_esdf_r, forked_a)

        mid_main_a = (bs_l  + bs_r ) / 2.0
        mid_alt_a  = (sec_l + sec_r) / 2.0   # NaN where not forked

        # max_grad heuristic: use a local epsilon tied to the final bracket
        # width (after binary refinement), with conservative clamping.
        width_main_a = ((bs_r - bs_l) * normals).sum(dim=1).abs()   # (N,)
        width_alt_a  = ((sec_r - sec_l) * normals).sum(dim=1).abs() # (N,)
        eps_local_a  = 0.5 * torch.maximum(width_main_a, width_alt_a)
        eps_floor_a  = 0.01 * max_scale
        eps_cap_a    = 0.05 * max_scale
        eps_local_a  = torch.minimum(torch.maximum(eps_local_a, eps_floor_a), eps_cap_a)
        forked_idx_a = forked_a.nonzero(as_tuple=True)[0]
        def _grad_mag_a(pts: torch.Tensor) -> torch.Tensor:
            eps_n_g = eps_local_a[forked_idx_a, None] * normals[forked_idx_a]
            d = eff_sdf_at(pts + eps_n_g) - eff_sdf_at(pts - eps_n_g)
            return d.abs()

        surface_pt, used_alt_a = _select_by_heuristic(
            mid_main_a, mid_alt_a, forked_a, centers, normals,
            heuristic=fork_heuristic, grad_eval=_grad_mag_a,
        )
        print(f"  [Mode A] Fork ({fork_heuristic}): "
              f"forked={int(forked_a.sum())}  alt_chosen={int(used_alt_a.sum())}")
        if forked_a.any():
            t_main_fork = ((mid_main_a - centers) * normals).sum(dim=1)
            t_alt_fork  = ((mid_alt_a  - centers) * normals).sum(dim=1)
            far_main = t_main_fork.abs() > 3 * min_scale
            far_alt  = t_alt_fork.abs()  > 3 * min_scale
            n_forked = int(forked_a.sum())
            print(f"  [Mode A Fork] far_main(>3×min_scale)={int(far_main[forked_a].sum())}/{n_forked}  "
                  f"far_alt={int(far_alt[forked_a].sum())}/{n_forked}  "
                  f"(large values suggest phantom crossing on opposite body wall)")

    else:  # resolved_mode == 'laplacian'
        # =====================================================================
        # MODE C: Laplacian zero-crossing search (symmetric bracket + fork).
        #
        # With side='all_cameras' α(t) along the outward normal is a symmetric
        # bell.  Its Laplacian is positive in the concave (peak) region and
        # negative in the convex tails on BOTH sides → TWO inflections (max
        # |dα/dt| points), one inward, one outward.  The bracket is symmetric
        # [c − K_LAP·n, c + K_LAP·n] so both inflections fall inside it.
        #
        # Initial split is at the center: T0 = [left, center], T2 = [center, right].
        # If the bell is concave at the center (E_center > 0) and convex at
        # both endpoints (E_left < 0, E_right < 0) → BOTH halves contain a
        # zero-crossing of E → FORK.  Main bracket descends T0 (inner
        # inflection); SECOND bracket populated with T2 (outer inflection).
        # If only one half has a sign change → no fork; main bracket = that half.
        #
        # E(p) = esdf(p−ε·n) + esdf(p+ε·n) − 2·esdf(p)   (>0 concave, <0 convex)
        # =====================================================================
        eps_lap = K_EPS_LAP * max_scale            # (N,)
        eps_n   = eps_lap[:, None] * normals        # (N, 3)
        cl_lo   = centers - K_LAP * max_scale[:, None] * normals     # (N, 3)
        cl_hi   = centers + K_LAP * max_scale[:, None] * normals     # (N, 3)

        def _lap_esdf(p: torch.Tensor, eps_n_p: torch.Tensor | None = None) -> torch.Tensor:
            """E(p) = esdf(p−ε·n) + esdf(p+ε·n) − 2·esdf(p).  When p is a
            row-subset, eps_n_p must be the matching slice of eps_n."""
            if eps_n_p is None:
                eps_n_p = eps_n
            return (eff_sdf_at(p - eps_n_p) + eff_sdf_at(p + eps_n_p)
                    - 2.0 * eff_sdf_at(p))

        print("  [Mode C] Probing E at left/center/right of symmetric bracket...")
        E_lo  = _lap_esdf(cl_lo)
        E_mid = _lap_esdf(centers)
        E_hi  = _lap_esdf(cl_hi)

        # Sign-change predicates per half-bracket
        sc_inner = (E_lo  < 0) & (E_mid > 0)   # inflection in [left, center]
        sc_outer = (E_mid > 0) & (E_hi  < 0)   # inflection in [center, right]
        # Floater: NEITHER half has a clean sign change (peak missing or shifted)
        floater_C = center_inside & ~(sc_inner | sc_outer)
        floater_C = floater_C | (~center_inside)
        valid_lap = ~floater_C
        forked_c  = sc_inner & sc_outer
        print(f"  [Mode C] Symmetric Laplacian bracket: "
              f"valid={int(valid_lap.sum())}/{centers.shape[0]}  "
              f"sc_inner={int(sc_inner.sum())}  sc_outer={int(sc_outer.sum())}  "
              f"forked={int(forked_c.sum())}  no_bracket_floater={int(floater_C.sum())}")

        # Build initial main bracket: prefer inner half if it has a sign change,
        # else use outer.  Carry per-bracket endpoint E values.
        nan = float("nan")
        bs_l_c = torch.where(sc_inner.unsqueeze(-1),  cl_lo,    centers)
        bs_r_c = torch.where(sc_inner.unsqueeze(-1),  centers,  cl_hi)
        E_bl   = torch.where(sc_inner, E_lo,  E_mid)
        E_br   = torch.where(sc_inner, E_mid, E_hi)
        # Where neither half is valid (floater), bracket is unused; values
        # don't matter but keep numerically benign.

        # Second bracket = outer half, populated only on fork.
        sec_l_c   = torch.full_like(bs_l_c, nan)
        sec_r_c   = torch.full_like(bs_r_c, nan)
        sec_E_l   = torch.full((centers.shape[0],), nan, device=bs_l_c.device)
        sec_E_r   = torch.full((centers.shape[0],), nan, device=bs_l_c.device)
        if forked_c.any():
            sec_l_c[forked_c] = centers[forked_c]
            sec_r_c[forked_c] = cl_hi[forked_c]
            sec_E_l[forked_c] = E_mid[forked_c]
            sec_E_r[forked_c] = E_hi[forked_c]

        def _step_mode_c(pL: torch.Tensor, pR: torch.Tensor,
                          eL: torch.Tensor, eR: torch.Tensor,
                          row_mask: torch.Tensor,
                          eps_n_step: torch.Tensor):
            """Two-interval binary step on a single bracket restricted to
            row_mask.  E_mid evaluated only on row_mask rows."""
            if not row_mask.any():
                return
            pM = (pL[row_mask] + pR[row_mask]) / 2.0
            E_pM = _lap_esdf(pM, eps_n_step[row_mask])
            # E_pM > 0 (concave) → inflection on the side with E < 0 endpoint
            #   - if eL_sub < 0 (inner inflection) → inflection in [pL, pM] → set pR=pM, eR=E_pM
            #   - if eR_sub < 0 (outer inflection) → inflection in [pM, pR] → set pL=pM, eL=E_pM
            # E_pM < 0 (convex) → inflection on the side with E > 0 endpoint
            #   - if eL_sub > 0 → inflection in [pL, pM] → set pR=pM, eR=E_pM
            #   - if eR_sub > 0 → inflection in [pM, pR] → set pL=pM, eL=E_pM
            eL_sub = eL[row_mask]
            eR_sub = eR[row_mask]
            # Determine which side keeps the sign change:
            # sign change still in [pL, pM] iff eL_sub * E_pM < 0
            keep_left  = (eL_sub * E_pM) < 0
            # Else sign change in [pM, pR]
            new_pL = torch.where(keep_left.unsqueeze(-1), pL[row_mask], pM)
            new_pR = torch.where(keep_left.unsqueeze(-1), pM, pR[row_mask])
            new_eL = torch.where(keep_left, eL_sub, E_pM)
            new_eR = torch.where(keep_left, E_pM,  eR_sub)
            pL[row_mask] = new_pL; pR[row_mask] = new_pR
            eL[row_mask] = new_eL; eR[row_mask] = new_eR

        for step in range(n_binary_steps):
            # Adaptive Laplacian stencil: halve epsilon each refinement step.
            eps_n_step = eps_n / (2.0 ** step)
            _step_mode_c(bs_l_c, bs_r_c, E_bl, E_br, valid_lap, eps_n_step)
            if forked_c.any():
                _step_mode_c(sec_l_c, sec_r_c, sec_E_l, sec_E_r, forked_c, eps_n_step)

        mid_main_c = (bs_l_c  + bs_r_c ) / 2.0
        mid_alt_c  = (sec_l_c + sec_r_c) / 2.0   # NaN where not forked

        # max_grad heuristic for Mode C: use a wider epsilon (= eps_lap) so the
        # finite difference resolves the slope at the inflection (where dα/dt
        # is at its extremum).
        forked_idx_c = forked_c.nonzero(as_tuple=True)[0]
        def _grad_mag_c(pts: torch.Tensor) -> torch.Tensor:
            eps_n_g = eps_n[forked_idx_c]
            d = eff_sdf_at(pts + eps_n_g) - eff_sdf_at(pts - eps_n_g)
            return d.abs()

        chosen_c, used_alt_c = _select_by_heuristic(
            mid_main_c, mid_alt_c, forked_c, centers, normals,
            heuristic=fork_heuristic, grad_eval=_grad_mag_c,
        )
        print(f"  [Mode C] Fork ({fork_heuristic}): "
              f"forked={int(forked_c.sum())}  alt_chosen={int(used_alt_c.sum())}")
        surface_pt = torch.where(valid_lap.unsqueeze(-1), chosen_c, surface_pt)



    # ---- Aggregate floater mask ---------------------------------------------
    if resolved_mode == 'derivative':
        floater_pre = floater_B
        print(f"  Floater summary (Mode B): "
              f"no_bracket={int(floater_B.sum())}  "
              f"total={int(floater_pre.sum())}/{centers.shape[0]}")
    elif resolved_mode == 'laplacian':
        floater_pre = floater_C
        print(f"  Floater summary (Mode C): "
              f"no_lap_bracket={int(floater_C.sum())}  "
              f"total={int(floater_pre.sum())}/{centers.shape[0]}")
    else:
        floater_pre = floater_A
        print(f"  Floater summary (Mode A): total={int(floater_pre.sum())}/{centers.shape[0]}")

    t             = ((surface_pt - centers) * normals).sum(dim=1)   # signed projection
    sdf_magnitude = t.abs()

    outlier_mask = (~floater_pre) & (sdf_magnitude > radius)
    if int(outlier_mask.sum()) > 0:
        print(f"  Outliers (|distance| > radius): {int(outlier_mask.sum())}")
    floater_mask = floater_pre | outlier_mask

    # =========================================================================
    # STEP 3: Sign from t-projection along the outward normal.
    #
    # t = (surface_pt − center) · n:
    #   t > 0 → surface is in the +n direction → center is BELOW surface → sdf < 0
    #   t < 0 → surface is in the −n direction → center is ABOVE surface → sdf > 0
    #
    # No extra renders needed — surface_pt already encodes the surface location.
    # =========================================================================
    # Orientation consistency check (Mode A, free — reuses already-computed tensors).
    # Checks if t-sign (which determines SDF sign) agrees with alpha at the center.
    # Mismatches indicate the orientation probe produced an incorrect flip.
    if resolved_mode == 'alpha':
        nf_mask_check = ~floater_mask
        if nf_mask_check.any():
            inside_from_t    = t[nf_mask_check] > 0   # surface in +n dir → center inside
            inside_from_alpha = center_inside[nf_mask_check]  # alpha-at-center says inside
            n_agree = int((inside_from_t == inside_from_alpha).sum())
            n_nf_check = int(nf_mask_check.sum())
            pct = 100.0 * n_agree / n_nf_check if n_nf_check > 0 else 0.0
            print(f"  [Mode A] Orientation consistency (t-sign vs alpha-at-center): "
                  f"{n_agree}/{n_nf_check} agree ({pct:.1f}%)  "
                  f"(low % → orientation flip error; high % → good)")

    sign_pred = torch.where(t > 0,
                            torch.tensor(-1.0, device=centers.device),
                            torch.tensor( 1.0, device=centers.device))
    nf_mask = ~floater_mask
    print(f"  Sign (t-proj): outside(+)={int((sign_pred[nf_mask] > 0).sum() if nf_mask.any() else 0)}  "
          f"inside(-)={int((sign_pred[nf_mask] < 0).sum() if nf_mask.any() else 0)}  "
          f"(t>0={int((t > 0).sum())}  t<0={int((t < 0).sum())}  t=0={int((t == 0).sum())})")

    # =========================================================================
    # STEP 4: Combine sign and magnitude
    # =========================================================================
    sdf = sign_pred * sdf_magnitude
    sdf[floater_mask] = float("inf")

    n_finite = int((~floater_mask).sum())
    print(f"  Floaters: {int(floater_mask.sum())}/{centers.shape[0]}  finite: {n_finite}")
    if n_finite > 0:
        finite_sdf = sdf[~floater_mask]
        print(
            f"  SDF (non-floater): min={finite_sdf.min():.4f}  "
            f"max={finite_sdf.max():.4f}  mean={finite_sdf.mean():.4f}"
        )

    return sdf.cpu()
