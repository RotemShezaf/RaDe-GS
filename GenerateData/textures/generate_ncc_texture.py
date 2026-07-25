"""Generate an NCC-friendly aperiodic high-frequency texture.

Photogrammetry / NCC patch matching needs:
  * Dense local gradients (every 8x8 patch should have measurable variance)
  * Aperiodicity (no false matches from repeated patterns)
  * Smooth low-frequency variation (so downsampling at coarse scales still
    gives unique fingerprints to large image regions)

This script produces a 1024x1024 RGB texture by summing octaves of value
noise at random offsets per channel. Result is colourful, aperiodic, and
texture-rich at every scale.
"""

import numpy as np
from PIL import Image
from pathlib import Path


def value_noise_2d(size: int, freq: int, rng: np.random.Generator) -> np.ndarray:
    """Bilinearly-interpolated value noise on a freq x freq lattice."""
    lattice = rng.random((freq + 1, freq + 1), dtype=np.float64)
    xs = np.linspace(0, freq, size, endpoint=False)
    ys = np.linspace(0, freq, size, endpoint=False)
    xi = np.floor(xs).astype(np.int64)
    yi = np.floor(ys).astype(np.int64)
    xf = xs - xi
    yf = ys - yi
    # Smoothstep
    sx = xf * xf * (3 - 2 * xf)
    sy = yf * yf * (3 - 2 * yf)
    a = lattice[np.ix_(yi, xi)]
    b = lattice[np.ix_(yi, xi + 1)]
    c = lattice[np.ix_(yi + 1, xi)]
    d = lattice[np.ix_(yi + 1, xi + 1)]
    top = a + (b - a) * sx[None, :]
    bot = c + (d - c) * sx[None, :]
    return top + (bot - top) * sy[:, None]


def fbm(size: int, octaves: int, base_freq: int, persistence: float, rng) -> np.ndarray:
    out = np.zeros((size, size), dtype=np.float64)
    amp = 1.0
    freq = base_freq
    norm = 0.0
    for _ in range(octaves):
        out += amp * value_noise_2d(size, freq, rng)
        norm += amp
        amp *= persistence
        freq *= 2
    out /= norm
    out = (out - out.min()) / (out.max() - out.min() + 1e-9)
    return out


def main():
    out_dir = Path(__file__).resolve().parent
    size = 1024
    rng = np.random.default_rng(42)
    # Independent fbm per channel + per-channel base frequency offset for
    # de-correlated colour. Octaves chosen to give energy across 1-128 px.
    r = fbm(size, octaves=7, base_freq=4, persistence=0.55, rng=rng)
    g = fbm(size, octaves=7, base_freq=5, persistence=0.55, rng=rng)
    b = fbm(size, octaves=7, base_freq=6, persistence=0.55, rng=rng)
    img = np.stack([r, g, b], axis=-1)
    # Push saturation a bit so adjacent pixels have visible chromatic
    # difference (helps NCC discriminate between similar-luminance patches).
    mean = img.mean(axis=-1, keepdims=True)
    img = mean + (img - mean) * 1.6
    img = np.clip(img, 0.0, 1.0)
    arr = (img * 255).astype(np.uint8)
    out_path = out_dir / "ncc_noise.png"
    Image.fromarray(arr).save(out_path)
    print(f"Wrote {out_path} ({arr.shape}, dtype={arr.dtype})")


if __name__ == "__main__":
    main()
