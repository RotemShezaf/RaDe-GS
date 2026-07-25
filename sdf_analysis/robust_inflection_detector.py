#!/usr/bin/env python
"""
Robust inflection point detector for alpha profiles along normals.

Replaces naive sign-change counting with:
- Savitzky-Golay smoothing to remove numerical noise
- Magnitude thresholding to ignore tiny wiggles
- Minimum spacing enforcement to merge clustered crossings
- Peak selection to identify true inflection points
- Semantic pairing (inward/outward) for physical interpretation
"""

import numpy as np
from scipy import signal
from typing import List, Tuple, Dict, Optional, Union


class RobustInflectionDetector:
    """Detects inflection points (d²α/dt²=0) robustly from noisy alpha profiles."""
    
    def __init__(
        self,
        smoothing_window: int = 11,
        smoothing_poly_order: int = 3,
        magnitude_threshold_frac: float = 0.01,
        min_spacing_frac: float = 0.05,
        min_derivative_magnitude: float = 1e-6,
        verbose: bool = False,
    ):
        """
        Initialize detector.
        
        Args:
            smoothing_window: Savitzky-Golay window size (must be odd).
            smoothing_poly_order: Polynomial order for SG filter.
            magnitude_threshold_frac: Threshold as fraction of max |Laplacian|.
            min_spacing_frac: Min spacing between crossings as fraction of profile range.
            min_derivative_magnitude: Ignore crossings where |dα/dt| < this threshold.
            verbose: Print debug info.
        """
        self.smoothing_window = smoothing_window
        self.smoothing_poly_order = smoothing_poly_order
        self.magnitude_threshold_frac = magnitude_threshold_frac
        self.min_spacing_frac = min_spacing_frac
        self.min_derivative_magnitude = min_derivative_magnitude
        self.verbose = verbose
    
    def detect(
        self,
        alpha: np.ndarray,
        t: Optional[np.ndarray] = None,
        return_metadata: bool = False,
    ) -> Union[List[float], Tuple[List[float], Dict]]:
        """
        Detect robust inflection points.
        
        Args:
            alpha: 1D array of alpha values along normal.
            t: Optional 1D array of parameter values (default: uniform [0, len(alpha)-1]).
            return_metadata: If True, return (inflections, metadata) tuple.
        
        Returns:
            inflections: List of t-values where inflections occur.
            metadata (optional): Dict with detection details (if return_metadata=True).
        """
        if len(alpha) < 5:
            if return_metadata:
                return [], {"error": "Profile too short (< 5 points)"}
            return []
        
        if t is None:
            t = np.arange(len(alpha), dtype=np.float32)
        
        # Ensure arrays are float
        alpha = np.asarray(alpha, dtype=np.float64)
        t = np.asarray(t, dtype=np.float64)
        
        metadata = {}
        
        # --- Step 1: Smooth alpha profile ---
        try:
            alpha_smooth = signal.savgol_filter(
                alpha,
                window_length=self.smoothing_window,
                polyorder=self.smoothing_poly_order,
            )
        except Exception as e:
            if self.verbose:
                print(f"Smoothing failed: {e}, using raw alpha")
            alpha_smooth = alpha
        
        metadata["alpha_smooth_applied"] = not np.array_equal(alpha, alpha_smooth)
        
        # --- Step 2: Compute first and second derivatives ---
        # First derivative (dα/dt) using central differences
        dt = t[1:] - t[:-1]
        dt_mean = np.mean(dt) if len(dt) > 0 else 1.0
        
        dadt = np.zeros_like(alpha)
        dadt[1:-1] = (alpha_smooth[2:] - alpha_smooth[:-2]) / (
            t[2:] - t[:-2] + 1e-10
        )
        dadt[0] = (alpha_smooth[1] - alpha_smooth[0]) / (t[1] - t[0] + 1e-10)
        dadt[-1] = (alpha_smooth[-1] - alpha_smooth[-2]) / (t[-1] - t[-2] + 1e-10)
        
        # Second derivative (d²α/dt²) using central differences
        d2adt2 = np.zeros_like(alpha)
        d2adt2[1:-1] = (dadt[2:] - dadt[:-2]) / (t[2:] - t[:-2] + 1e-10)
        d2adt2[0] = (dadt[1] - dadt[0]) / (t[1] - t[0] + 1e-10)
        d2adt2[-1] = (dadt[-1] - dadt[-2]) / (t[-1] - t[-2] + 1e-10)
        
        metadata["d2adt2_min"] = float(np.min(d2adt2))
        metadata["d2adt2_max"] = float(np.max(d2adt2))
        metadata["d2adt2_rms"] = float(np.sqrt(np.mean(d2adt2**2)))
        
        # --- Step 3: Find sign-change crossings ---
        sign_changes = np.where(np.diff(np.sign(d2adt2)) != 0)[0]
        
        if len(sign_changes) == 0:
            if return_metadata:
                metadata["n_sign_changes"] = 0
                metadata["n_candidates"] = 0
                metadata["n_filtered"] = 0
                metadata["n_merged"] = 0
                return [], metadata
            return []
        
        metadata["n_sign_changes"] = len(sign_changes)
        
        # --- Step 4: Refine crossing positions to sub-index accuracy ---
        # (optional: linear interpolation to find zero-crossing more precisely)
        crossings_t = []
        crossings_d2adt2 = []
        crossings_dadt = []
        
        for idx in sign_changes:
            # Linear interpolation to find zero-crossing
            t0, t1 = t[idx], t[idx + 1]
            y0, y1 = d2adt2[idx], d2adt2[idx + 1]
            
            if abs(y1 - y0) > 1e-12:
                # Position of zero crossing
                t_cross = t0 - y0 * (t1 - t0) / (y1 - y0)
                # Interpolate d2adt2 at crossing (should be ~0)
                d2adt2_cross = y0 + (t_cross - t0) * (y1 - y0) / (t1 - t0)
                # Interpolate dadt at crossing
                dy0, dy1 = dadt[idx], dadt[idx + 1]
                dadt_cross = dy0 + (t_cross - t0) * (dy1 - dy0) / (t1 - t0)
            else:
                t_cross = (t0 + t1) / 2
                d2adt2_cross = d2adt2[idx]
                dadt_cross = dadt[idx]
            
            crossings_t.append(t_cross)
            crossings_d2adt2.append(d2adt2_cross)
            crossings_dadt.append(dadt_cross)
        
        crossings_t = np.array(crossings_t)
        crossings_d2adt2 = np.array(crossings_d2adt2)
        crossings_dadt = np.array(crossings_dadt)
        
        # --- Step 5: Magnitude thresholding ---
        d2adt2_max = np.max(np.abs(d2adt2))
        threshold = self.magnitude_threshold_frac * max(d2adt2_max, 1e-10)
        
        # Keep crossings where |d²α/dt²| is below threshold (i.e., near zero)
        # OR filter by derivative magnitude
        valid_mag = np.abs(crossings_d2adt2) <= threshold * 10  # Be permissive on Laplacian
        valid_deriv = np.abs(crossings_dadt) >= self.min_derivative_magnitude
        valid_mask = valid_mag & valid_deriv
        
        crossings_t = crossings_t[valid_mask]
        crossings_dadt = crossings_dadt[valid_mask]
        crossings_d2adt2 = crossings_d2adt2[valid_mask]
        
        metadata["n_candidates"] = len(crossings_t)
        
        if len(crossings_t) == 0:
            if return_metadata:
                metadata["n_filtered"] = 0
                metadata["n_merged"] = 0
                return [], metadata
            return []
        
        # --- Step 6: Minimum spacing enforcement (merge nearby crossings) ---
        t_range = t[-1] - t[0]
        min_spacing = self.min_spacing_frac * max(t_range, 1e-10)
        
        merged_t = []
        merged_dadt = []
        
        i = 0
        while i < len(crossings_t):
            # Collect all crossings within min_spacing
            cluster_indices = [i]
            j = i + 1
            while j < len(crossings_t) and (crossings_t[j] - crossings_t[i]) < min_spacing:
                cluster_indices.append(j)
                j += 1
            
            # Keep crossing with largest |dα/dt| in cluster
            cluster_indices_arr = np.array(cluster_indices)
            best_idx = cluster_indices_arr[
                np.argmax(np.abs(crossings_dadt[cluster_indices_arr]))
            ]
            merged_t.append(crossings_t[best_idx])
            merged_dadt.append(crossings_dadt[best_idx])
            
            i = j
        
        merged_t = np.array(merged_t)
        merged_dadt = np.array(merged_dadt)
        
        metadata["n_filtered"] = len(crossings_t) - len(merged_t)
        metadata["n_merged"] = len(merged_t)
        
        # --- Step 7: Classify inflections (rising vs falling) ---
        inflections = {
            "all": merged_t.tolist(),
            "rising": merged_t[merged_dadt > 0].tolist(),  # dα/dt > 0
            "falling": merged_t[merged_dadt < 0].tolist(),  # dα/dt < 0
            "dadt_values": merged_dadt.tolist(),
        }
        
        if self.verbose:
            print(f"  Raw sign-changes: {metadata['n_sign_changes']}")
            print(f"  After magnitude filter: {metadata['n_candidates']}")
            print(f"  After spacing merge: {metadata['n_merged']}")
            print(f"  Rising inflections: {len(inflections['rising'])}")
            print(f"  Falling inflections: {len(inflections['falling'])}")
        
        if return_metadata:
            metadata["inflections"] = inflections
            return merged_t.tolist(), metadata
        return merged_t.tolist()
    
    def detect_paired_inflections(
        self,
        alpha: np.ndarray,
        t: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[Tuple[float, float]], Dict]:
        """
        Detect paired inflections (one rising, one falling) representing a single bell shape.
        
        Assumes alpha has a single peak (parabolic or bell-like shape).
        Returns the two most prominent inflections on each side of the peak.
        
        Returns:
            (t_inward, t_outward) or None: Positions of inward and outward inflections.
            metadata: Detection details.
        """
        inflections, metadata = self.detect(alpha, t, return_metadata=True)
        
        if len(inflections) == 0:
            return None, metadata
        
        # Find peak of alpha
        t_array = t if t is not None else np.arange(len(alpha))
        peak_idx = np.argmax(alpha)
        t_peak = t_array[peak_idx]
        
        # Separate inflections: left (before peak) and right (after peak)
        left_inflections = [inf for inf in inflections if inf < t_peak]
        right_inflections = [inf for inf in inflections if inf > t_peak]
        
        metadata["t_peak"] = float(t_peak)
        metadata["left_inflections"] = left_inflections
        metadata["right_inflections"] = right_inflections
        
        # Pick closest to peak on each side
        t_inward = None
        t_outward = None
        
        if left_inflections:
            t_inward = left_inflections[-1]  # Rightmost on left side
        
        if right_inflections:
            t_outward = right_inflections[0]  # Leftmost on right side
        
        if t_inward is not None and t_outward is not None:
            return (t_inward, t_outward), metadata
        
        return None, metadata


# Convenience functions for single-profile analysis
def find_inflections(
    alpha: np.ndarray,
    t: Optional[np.ndarray] = None,
    **detector_kwargs,
) -> List[float]:
    """
    Find robust inflection points in a profile.
    
    Args:
        alpha: 1D array of alpha values.
        t: Optional 1D array of parameter values.
        **detector_kwargs: Passed to RobustInflectionDetector.
    
    Returns:
        List of t-values where inflections occur.
    """
    detector = RobustInflectionDetector(**detector_kwargs)
    return detector.detect(alpha, t, return_metadata=False)


def find_inflections_with_metadata(
    alpha: np.ndarray,
    t: Optional[np.ndarray] = None,
    **detector_kwargs,
) -> Tuple[List[float], Dict]:
    """
    Find robust inflection points with detection metadata.
    
    Returns:
        (inflections, metadata)
    """
    detector = RobustInflectionDetector(**detector_kwargs)
    return detector.detect(alpha, t, return_metadata=True)


def find_paired_inflections(
    alpha: np.ndarray,
    t: Optional[np.ndarray] = None,
    **detector_kwargs,
) -> Tuple[Optional[Tuple[float, float]], Dict]:
    """
    Find paired inflections (inward and outward).
    
    Returns:
        ((t_inward, t_outward), metadata) or (None, metadata)
    """
    detector = RobustInflectionDetector(**detector_kwargs)
    return detector.detect_paired_inflections(alpha, t)


if __name__ == "__main__":
    # Simple test
    import matplotlib.pyplot as plt
    
    # Create synthetic alpha profile: smooth bell curve with noise
    t_test = np.linspace(0, 4, 200)
    alpha_clean = np.exp(-t_test**2 / 0.5)  # Gaussian
    alpha_noisy = alpha_clean + 0.02 * np.sin(5 * t_test) * np.random.randn(len(t_test))
    
    # Detect inflections
    detector = RobustInflectionDetector(verbose=True)
    inflections, metadata = detector.detect(alpha_noisy, t_test, return_metadata=True)
    
    print(f"\nDetected {len(inflections)} inflections:")
    print(f"  Positions: {[f'{inf:.3f}' for inf in inflections]}")
    print(f"  Metadata: {metadata}")
    
    # Plot
    fig, axes = plt.subplots(3, 1, figsize=(10, 8))
    
    # Alpha profile
    axes[0].plot(t_test, alpha_clean, 'g-', label='Clean', linewidth=2)
    axes[0].plot(t_test, alpha_noisy, 'b.', label='Noisy', markersize=3)
    axes[0].scatter(inflections, np.interp(inflections, t_test, alpha_noisy), color='red', s=100, marker='x', label='Inflections', zorder=5)
    axes[0].set_ylabel('α')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Derivatives
    dadt = np.gradient(alpha_noisy, t_test)
    axes[1].plot(t_test, dadt, 'b-', label='dα/dt')
    axes[1].scatter(inflections, np.interp(inflections, t_test, dadt), color='red', s=100, marker='x', zorder=5)
    axes[1].set_ylabel('dα/dt')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Second derivative
    d2adt2 = np.gradient(dadt, t_test)
    axes[2].plot(t_test, d2adt2, 'b-', label='d²α/dt²')
    axes[2].axhline(0, color='k', linestyle='--', alpha=0.3)
    axes[2].scatter(inflections, np.interp(inflections, t_test, d2adt2), color='red', s=100, marker='x', zorder=5)
    axes[2].set_ylabel('d²α/dt²')
    axes[2].set_xlabel('t')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("robust_inflection_test.png", dpi=100)
    print(f"\nPlot saved to robust_inflection_test.png")
