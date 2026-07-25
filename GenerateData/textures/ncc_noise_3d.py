"""3D fBm vertex coloring for NCC-friendly synthetic textures.

The 2D ``ncc_noise.png`` texture is sampled per-vertex via a planar
``(x,y)`` UV projection. That projection has two failure modes that crush
NCC matching on TOSCA shapes such as gorilla8:

  * Vertices stacked along z (legs, torso) collapse to identical UVs and
    end up with **identical colours**, producing horizontal "rainbow
    bands" on every vertical limb (visible in render view_400).
  * Triangle colour is Gouraud-interpolated between its three vertex
    colours, so even with a high-frequency texture the on-screen detail
    is limited to one band per face. After √3 / butterfly subdivision a
    typical triangle still spans 5-15 image pixels yet only 2-3 distinct
    colours, which is far below what an NCC patch (size 6) needs.

This module bypasses the 2D texture entirely and assigns each vertex an
RGB colour drawn from a **3D fractional-Brownian-motion** field
evaluated at the vertex's full ``(x, y, z)`` position. Because every
vertex has its own world-space coordinate the resulting colours are:

  * **Aperiodic and decorrelated** between the three RGB channels (each
    channel uses its own random lattice).
  * **High-frequency at the surface scale** — the smallest octave has a
    wavelength of roughly ``1/64`` of the mesh bounding-box diagonal, so
    after subdivision every NCC patch sees several colour transitions.
  * **View-independent** — colour depends only on world position, which
    is exactly the invariant NCC relies on.

The implementation uses a single ``LATTICE_SIZE``-resolution random
lattice per channel and trilinear smoothstep interpolation. Multiple
octaves are produced by sampling the same lattice at different scales,
with a per-octave random offset and a per-channel random offset to break
periodicity. Memory: ``3 * LATTICE_SIZE^3 * 4`` bytes (≈48 MiB at the
default ``LATTICE_SIZE=160``).
"""

from __future__ import annotations

import numpy as np


LATTICE_SIZE = 200  # cells per axis; ~50 MiB total at float32
DEFAULT_OCTAVES = 6
# Tripled from 6 → 18 (2026-04-30) to add three octaves of high-frequency
# detail at the surface scale. The outlier analysis on cat2/centaur1/centaur5
# showed σ_max ≈ 4-11 (5-20× median) blob gaussians forming on flat-shaded
# regions where the previous coarsest octave (~1/6 bbox) provided no
# locking signal across an NCC patch. See
# /memories/repo/ncc3d-outlier-analysis-cat2-centaur1-centaur5.md.
DEFAULT_BASE_FREQ = 6  # cells per bbox at the coarsest octave
DEFAULT_PERSISTENCE = 0.55
DEFAULT_SEED = 1337


def _make_lattices(seed: int = DEFAULT_SEED) -> np.ndarray:
    """Return ``(3, LATTICE_SIZE, LATTICE_SIZE, LATTICE_SIZE)`` random
    lattice in ``[0, 1)`` (one independent volume per RGB channel)."""
    rng = np.random.default_rng(seed)
    return rng.random((3, LATTICE_SIZE, LATTICE_SIZE, LATTICE_SIZE),
                      dtype=np.float32)


def _value_noise_3d_channel(coords: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """Trilinear value-noise sample at ``coords`` (in lattice units).

    ``coords`` is ``(N, 3)`` float; ``lattice`` is ``(L, L, L)`` float in
    ``[0, 1)``. Indices wrap around (modulo ``L``) so the call is safe
    for any input range.
    """
    L = lattice.shape[0]
    p = coords.astype(np.float64)
    i0 = np.floor(p).astype(np.int64)
    f = p - i0
    # Smoothstep
    s = f * f * (3.0 - 2.0 * f)
    sx, sy, sz = s[:, 0], s[:, 1], s[:, 2]
    # Wrap corner indices
    i0m = np.mod(i0, L)
    i1m = np.mod(i0 + 1, L)
    ix0, iy0, iz0 = i0m[:, 0], i0m[:, 1], i0m[:, 2]
    ix1, iy1, iz1 = i1m[:, 0], i1m[:, 1], i1m[:, 2]

    c000 = lattice[ix0, iy0, iz0]
    c100 = lattice[ix1, iy0, iz0]
    c010 = lattice[ix0, iy1, iz0]
    c110 = lattice[ix1, iy1, iz0]
    c001 = lattice[ix0, iy0, iz1]
    c101 = lattice[ix1, iy0, iz1]
    c011 = lattice[ix0, iy1, iz1]
    c111 = lattice[ix1, iy1, iz1]

    c00 = c000 + (c100 - c000) * sx
    c10 = c010 + (c110 - c010) * sx
    c01 = c001 + (c101 - c001) * sx
    c11 = c011 + (c111 - c011) * sx
    c0 = c00 + (c10 - c00) * sy
    c1 = c01 + (c11 - c01) * sy
    return c0 + (c1 - c0) * sz


def vertex_colors_3d_fbm(
    vertices: np.ndarray,
    octaves: int = DEFAULT_OCTAVES,
    base_freq: int = DEFAULT_BASE_FREQ,
    persistence: float = DEFAULT_PERSISTENCE,
    seed: int = DEFAULT_SEED,
    saturation: float = 1.7,
) -> np.ndarray:
    """Assign each vertex an RGB colour from a 3D fBm field.

    Args:
        vertices: ``(N, 3)`` array of vertex positions in arbitrary
            world units.
        octaves: number of fBm octaves (each doubles the frequency).
        base_freq: number of cells across the mesh bounding box at the
            coarsest octave.
        persistence: amplitude multiplier per octave (``< 1`` →
            high-frequency dominates).
        seed: RNG seed for the lattices and per-octave shifts.
        saturation: linear RGB saturation gain applied at the end (push
            colours away from grey for stronger NCC discrimination).

    Returns:
        ``(N, 3)`` float64 array in ``[0, 1]``.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    bb_min = vertices.min(axis=0)
    bb_max = vertices.max(axis=0)
    extent = np.maximum(bb_max - bb_min, 1e-9)
    # Map to [0, base_freq] in each axis at the coarsest octave.
    norm = (vertices - bb_min) / extent  # (N, 3) in [0, 1]

    lattices = _make_lattices(seed)
    rng = np.random.default_rng(seed + 1)
    # Per-(channel, octave) world-space shift (in lattice cells) to break
    # axis-aligned periodicity / inter-channel correlation.
    shifts = rng.uniform(0.0, LATTICE_SIZE, size=(3, octaves, 3))

    colors = np.zeros((vertices.shape[0], 3), dtype=np.float64)
    for ch in range(3):
        out = np.zeros(vertices.shape[0], dtype=np.float64)
        amp = 1.0
        freq = float(base_freq)
        norm_amp = 0.0
        for o in range(octaves):
            coords = norm * freq + shifts[ch, o]
            out += amp * _value_noise_3d_channel(coords, lattices[ch])
            norm_amp += amp
            amp *= persistence
            freq *= 2.0
        out /= norm_amp
        # Per-channel histogram stretch.
        lo, hi = np.percentile(out, [1.0, 99.0])
        out = np.clip((out - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
        colors[:, ch] = out

    # Push saturation a bit (linear RGB).
    mean = colors.mean(axis=1, keepdims=True)
    colors = mean + (colors - mean) * saturation
    return np.clip(colors, 0.0, 1.0)


__all__ = ["vertex_colors_3d_fbm"]
