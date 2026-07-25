"""
Lighting configurations for Open3D rendering.

This module defines lighting presets for different rendering modes:
- Standard/default lighting (balanced setup)
- Fixed light ID presets (5 variations: 0-4)
- Decoupled appearance groups (10 variations for appearance diversity)
"""

from typing import List, Tuple

# Type alias for light configuration: (name_suffix, color, direction, intensity)
LightConfig = Tuple[str, List[float], List[float], float]


def get_lighting_config(group_id: int, use_decoupled_appearance: bool = False) -> Tuple[List[LightConfig], float]:
    """Get lighting configuration for a specific group.
    
    Args:
        group_id: Lighting group ID
                 -1 = default/standard lighting
                 0-5 = fixed light ID presets (5 = natural sunlight)
                 0-9 = decoupled appearance groups (when use_decoupled_appearance=True)
        use_decoupled_appearance: If True, uses appearance variation mode
    
    Returns:
        Tuple of (light_configs, indirect_intensity)
        where light_configs is a list of (name_suffix, color, direction, intensity)
    """
    if group_id == -1:
        # DEFAULT/STANDARD MODE: Balanced lighting for clear shading
        return STANDARD_LIGHTING
    
    elif group_id in LIGHT_ID_PRESETS and not use_decoupled_appearance:
        # FIXED LIGHT ID MODE: preset configurations (0-5)
        return LIGHT_ID_PRESETS[group_id]
    
    elif use_decoupled_appearance:
        # APPEARANCE VARIATION MODE: Different lighting per group
        group_id = min(group_id, 9)  # Clamp to valid range
        return APPEARANCE_GROUPS[group_id]
    
    else:
        # Fallback to standard
        return STANDARD_LIGHTING


# =============================================================================
# STANDARD LIGHTING (Default/Baseline)
# Natural, balanced lighting with gentle shading from multiple angles
# for good detail capture when rendering from different viewpoints.
# =============================================================================
STANDARD_LIGHTING = (
    [
        # Key light - warm directional from front-top-right (mimics sun at ~45°)
        ("key_light", [1.0, 0.98, 0.95], [-0.3, -0.7, -0.8], 55000),
        
        # Fill lights - softer, from opposite sides to reduce harsh shadows
        ("front_right", [0.98, 0.98, 1.0], [0.7, -0.4, -0.7], 18000),
        ("front_left", [1.0, 0.98, 0.98], [-0.7, -0.4, -0.7], 18000),
        ("top", [1.0, 1.0, 0.98], [0.0, -0.9, -0.3], 14000),
        # Back/rim lights for edge definition from rear viewpoints
        ("back_center", [0.96, 0.98, 1.0], [0.0, -0.3, 0.9], 20000),
        ("back_right", [0.98, 0.98, 1.0], [0.6, -0.3, 0.6], 16000),
        ("back_left", [1.0, 0.98, 0.98], [-0.6, -0.3, 0.6], 16000),
    ],
    30000  # Indirect intensity - moderate ambient for shadow fill
)


# =============================================================================
# FIXED LIGHT ID PRESETS (0-5)
# Each preset provides natural lighting from different primary angles to ensure
# good detail and shading regardless of the rendering viewpoint.
# =============================================================================
LIGHT_ID_PRESETS = {
    0: (  # Natural dome lighting — covers the object equally from all angles
          # with a gentle top bias for daylight-like shading. Designed for
          # Gaussian-splatting training: view-consistent surface appearance
          # everywhere, but still enough directional variation that surface
          # normals cast soft shading cues for good geometry recovery.
        [
            # Soft top key — slight warmth, mild dominance for daylight feel
            ("top_key",     [1.00, 0.99, 0.96], [ 0.0, -1.0,  0.0], 32000),
            # Six axis-aligned fills give equal coverage from every direction
            # so no surface normal is ever in shadow regardless of view.
            ("fill_+x",     [0.99, 0.99, 1.00], [-1.0,  0.0,  0.0], 20000),
            ("fill_-x",     [1.00, 0.99, 0.99], [ 1.0,  0.0,  0.0], 20000),
            ("fill_+z",     [0.98, 0.99, 1.00], [ 0.0,  0.0, -1.0], 20000),
            ("fill_-z",     [0.99, 0.99, 1.00], [ 0.0,  0.0,  1.0], 20000),
            # Subtle warm bounce from below (ground reflection) — much weaker
            # than the top key so concave under-surfaces still show shading.
            ("ground_bounce", [1.00, 0.97, 0.92], [ 0.0,  1.0,  0.0], 9000),
            # Slight off-axis key for soft directional cues that break the
            # perfect symmetry and reveal curvature.
            ("soft_key",    [1.00, 0.99, 0.97], [-0.4, -0.7, -0.6], 14000),
        ],
        24000  # Moderate ambient – enough fill to keep shadows readable
    ),

    1: (  # Front-left key with warm fill (morning light)
        [
            ("key_light", [1.0, 0.97, 0.92], [-0.5, -0.6, -0.7], 58000),
            ("fill_right", [0.96, 0.98, 1.0], [0.6, -0.4, -0.6], 16000),
            ("fill_left", [1.0, 0.97, 0.94], [-0.6, -0.5, -0.6], 14000),
            ("top", [1.0, 0.99, 0.96], [0.0, -0.85, -0.3], 13000),
            ("back_center", [0.95, 0.97, 1.0], [0.0, -0.35, 0.85], 19000),
            ("back_right", [0.97, 0.98, 1.0], [0.5, -0.35, 0.7], 15000),
            ("back_left", [1.0, 0.97, 0.95], [-0.5, -0.35, 0.7], 15000),
        ],
        28000
    ),

    2: (  # Top-down emphasis with cool tones (overcast daylight)
        [
            ("key_light", [0.96, 0.98, 1.0], [-0.2, -0.8, -0.5], 52000),
            ("fill_right", [0.97, 0.98, 1.0], [0.65, -0.4, -0.55], 18000),
            ("fill_left", [0.98, 1.0, 1.0], [-0.65, -0.4, -0.55], 17000),
            ("top", [0.97, 0.99, 1.0], [0.0, -0.9, -0.2], 16000),
            ("back_center", [0.95, 0.97, 1.0], [0.0, -0.3, 0.88], 20000),
            ("back_right", [0.96, 0.98, 1.0], [0.55, -0.3, 0.65], 16000),
            ("back_left", [0.98, 0.98, 1.0], [-0.55, -0.3, 0.65], 16000),
        ],
        32000
    ),

    3: (  # Side key from right with softer fill (afternoon light)
        [
            ("key_light", [1.0, 0.98, 0.94], [0.6, -0.65, -0.5], 54000),
            ("fill_left", [0.96, 0.98, 1.0], [-0.6, -0.45, -0.6], 17000),
            ("fill_front", [0.98, 0.98, 1.0], [0.0, -0.5, -0.8], 15000),
            ("top", [0.99, 1.0, 0.98], [0.0, -0.88, -0.25], 14000),
            ("back_center", [0.96, 0.97, 1.0], [0.0, -0.3, 0.88], 19000),
            ("back_right", [0.97, 0.98, 1.0], [0.55, -0.3, 0.65], 16000),
            ("back_left", [1.0, 0.98, 0.96], [-0.55, -0.35, 0.65], 16000),
        ],
        29000
    ),

    4: (  # Geometry-extraction: stronger key, lower ambient for shadow detail
        [
            ("key_light", [1.0, 0.99, 0.97], [-0.5, -0.65, -0.6], 65000),
            ("fill_right", [0.96, 0.97, 1.0], [0.6, -0.35, -0.5], 12000),
            ("top", [1.0, 1.0, 0.98], [0.0, -0.92, -0.1], 12000),
            ("rim_back_right", [0.96, 0.97, 1.0], [0.6, -0.2, 0.7], 14000),
            ("rim_back_left", [1.0, 0.97, 0.96], [-0.6, -0.2, 0.7], 14000),
            ("bottom_bounce", [0.97, 0.98, 1.0], [0.0, 0.7, -0.3], 6000),
        ],
        8000  # Low indirect to preserve shadow detail for geometry
    ),

    5: (  # Natural sunlight: warm direct sun with sky-blue ambient fill
        [
            # Direct sun – warm white from upper-right at ~55° elevation
            ("sun", [1.0, 0.96, 0.90], [0.4, -0.82, -0.4], 62000),
            # Sky fill – cool blue diffuse from above (simulates sky dome)
            ("sky_fill", [0.85, 0.92, 1.0], [0.0, -0.95, 0.0], 18000),
            # Bounce fill – warm ground-reflected light from below
            ("ground_bounce", [1.0, 0.95, 0.85], [0.0, 0.6, -0.3], 8000),
            # Secondary fill – softer blue from opposite side for shadow detail
            ("sky_fill_left", [0.88, 0.93, 1.0], [-0.6, -0.5, -0.5], 12000),
            # Back rim – slight warm highlight from behind for edge separation
            ("back_rim", [1.0, 0.96, 0.88], [0.0, -0.25, 0.9], 14000),
            # Side kick – gentle fill from right for 3/4 views
            ("side_kick_right", [0.95, 0.97, 1.0], [0.7, -0.35, -0.5], 10000),
        ],
        22000  # Moderate ambient for natural outdoor feel
    ),
}


# =============================================================================
# APPEARANCE VARIATION GROUPS (0-9)
#
# REWRITTEN 2026-04-30 to inherit the dome-coverage pattern of
# LIGHT_ID_PRESETS[0] (top key + 6 axis-aligned fills + ground bounce +
# soft directional key). The previous 4-light per-group setups left whole
# hemispheres dark on grazing-angle limbs (gorilla8 cavities, centaur
# tail), encouraging giant fully-opaque "blob" gaussians to grow on
# shadowed surfaces -- a failure mode confirmed by the cat2/centaur
# outlier study (σ_max 4-11, opacity=1.0 in shadowed concavities).
#
# Each group still expresses appearance VARIATION via:
#   - dominant key tint/direction (warm/cool/sunset/etc.)
#   - relative key strength vs. fills (drama level)
#   - global ambient intensity (bright/dim)
#   - small fill-tint offsets
# but never lets any axis go below ~6k intensity, so every surface
# normal receives some light and NCC matching has shading cues for
# geometry recovery in every appearance group.
# =============================================================================


def _dome_group(key_color, key_dir, key_intensity,
                fill_color=(0.99, 0.99, 1.00), fill_intensity=14000,
                ground_color=(1.00, 0.97, 0.92), ground_intensity=8000,
                soft_key_color=(1.00, 0.99, 0.97),
                soft_key_dir=(-0.4, -0.7, -0.6), soft_key_intensity=12000,
                top_intensity=20000, top_color=(1.00, 0.99, 0.96),
                ambient=24000):
    """Build a 9-light dome configuration with a directional key.

    Inherits the LIGHT_ID_PRESETS[0] pattern: a top key + six axis-aligned
    fills + a ground bounce + a soft off-axis key, plus a strong main key
    in the chosen direction. Guarantees coverage from every direction.
    """
    return (
        [
            # Strong directional KEY -- defines the appearance group character
            ("key_light",     list(key_color),  list(key_dir),       key_intensity),
            # Top key -- gentle daylight bias
            ("top_key",       list(top_color),  [ 0.0, -1.0,  0.0],  top_intensity),
            # Six axis-aligned fills (ensures no normal is ever in shadow)
            ("fill_+x",       list(fill_color), [-1.0,  0.0,  0.0],  fill_intensity),
            ("fill_-x",       list(fill_color), [ 1.0,  0.0,  0.0],  fill_intensity),
            ("fill_+z",       list(fill_color), [ 0.0,  0.0, -1.0],  fill_intensity),
            ("fill_-z",       list(fill_color), [ 0.0,  0.0,  1.0],  fill_intensity),
            # Ground bounce -- warm reflection from below for under-surfaces
            ("ground_bounce", list(ground_color), [0.0,  1.0,  0.0], ground_intensity),
            # Soft off-axis key -- breaks symmetry, reveals curvature
            ("soft_key",      list(soft_key_color), list(soft_key_dir), soft_key_intensity),
        ],
        ambient,
    )


APPEARANCE_GROUPS = {
    # 0: Bright front lighting (midday sun) -- warm key from front-top
    0: _dome_group(
        key_color=(1.00, 0.98, 0.95), key_dir=(-0.2, -0.8, -0.6),
        key_intensity=58000, ambient=28000,
    ),

    # 1: Warm side lighting (morning) -- amber key from right
    1: _dome_group(
        key_color=(1.00, 0.93, 0.82), key_dir=(0.7, -0.6, -0.5),
        key_intensity=55000,
        fill_color=(0.96, 0.97, 1.00), fill_intensity=12000,
        ground_color=(1.00, 0.95, 0.85), ground_intensity=8000,
        top_color=(1.00, 0.97, 0.92), top_intensity=18000,
        ambient=22000,
    ),

    # 2: Cool diffuse (overcast) -- weaker key, stronger fills + ambient
    2: _dome_group(
        key_color=(0.95, 0.98, 1.00), key_dir=(-0.4, -0.7, -0.7),
        key_intensity=42000,
        fill_color=(0.97, 0.99, 1.00), fill_intensity=18000,
        ground_color=(0.95, 0.97, 1.00), ground_intensity=10000,
        top_color=(0.97, 0.99, 1.00), top_intensity=22000,
        soft_key_color=(0.97, 0.99, 1.00), soft_key_intensity=14000,
        ambient=34000,
    ),

    # 3: Golden hour -- strong warm-orange key from low-side, dramatic
    3: _dome_group(
        key_color=(1.00, 0.88, 0.72), key_dir=(0.8, -0.5,  0.3),
        key_intensity=62000,
        fill_color=(0.88, 0.92, 1.00), fill_intensity=10000,
        ground_color=(1.00, 0.92, 0.80), ground_intensity=7000,
        top_color=(1.00, 0.95, 0.85), top_intensity=14000,
        soft_key_color=(0.95, 0.97, 1.00), soft_key_intensity=10000,
        ambient=20000,
    ),

    # 4: Studio neutral -- balanced white, even
    4: _dome_group(
        key_color=(1.00, 1.00, 1.00), key_dir=(-0.3, -0.7, -0.8),
        key_intensity=52000,
        fill_color=(0.99, 0.99, 1.00), fill_intensity=15000,
        top_color=(1.00, 1.00, 1.00), top_intensity=20000,
        soft_key_color=(1.00, 1.00, 1.00), soft_key_intensity=12000,
        ambient=26000,
    ),

    # 5: Overhead sun -- strong top + sky fill
    5: _dome_group(
        key_color=(1.00, 0.98, 0.96), key_dir=(0.0, -0.9, -0.4),
        key_intensity=55000,
        fill_color=(0.97, 0.98, 1.00), fill_intensity=14000,
        top_color=(1.00, 0.99, 0.96), top_intensity=26000,
        ambient=24000,
    ),

    # 6: Cloudy bright -- low-contrast soft fills
    6: _dome_group(
        key_color=(0.96, 0.98, 1.00), key_dir=(-0.2, -0.6, -0.8),
        key_intensity=44000,
        fill_color=(0.98, 1.00, 1.00), fill_intensity=20000,
        ground_color=(0.97, 0.99, 1.00), ground_intensity=10000,
        top_color=(0.97, 0.99, 1.00), top_intensity=22000,
        soft_key_color=(0.99, 1.00, 1.00), soft_key_intensity=14000,
        ambient=32000,
    ),

    # 7: Sunset rim -- warm orange key from behind-side
    7: _dome_group(
        key_color=(1.00, 0.85, 0.65), key_dir=(0.6, -0.4,  0.6),
        key_intensity=58000,
        fill_color=(0.92, 0.96, 1.00), fill_intensity=11000,
        ground_color=(1.00, 0.92, 0.80), ground_intensity=7000,
        top_color=(1.00, 0.94, 0.84), top_intensity=14000,
        soft_key_color=(0.95, 0.97, 1.00), soft_key_intensity=10000,
        ambient=22000,
    ),

    # 8: Twilight -- cool blue key from side
    8: _dome_group(
        key_color=(0.82, 0.90, 1.00), key_dir=(0.7, -0.6, -0.4),
        key_intensity=50000,
        fill_color=(0.94, 0.97, 1.00), fill_intensity=14000,
        ground_color=(0.92, 0.95, 1.00), ground_intensity=8000,
        top_color=(0.92, 0.96, 1.00), top_intensity=18000,
        soft_key_color=(0.94, 0.97, 1.00), soft_key_intensity=12000,
        ambient=28000,
    ),

    # 9: Low-key drama -- strong warm key + dim fills (still keeps fills
    # high enough to avoid pure shadow on the dark side -- this was the
    # cause of blob-gaussian formation in the previous group 9).
    9: _dome_group(
        key_color=(1.00, 0.92, 0.85), key_dir=(0.8, -0.6, -0.2),
        key_intensity=68000,
        fill_color=(0.85, 0.90, 1.00), fill_intensity=8000,
        ground_color=(1.00, 0.92, 0.80), ground_intensity=6000,
        top_color=(0.95, 0.95, 1.00), top_intensity=12000,
        soft_key_color=(0.92, 0.94, 1.00), soft_key_intensity=8000,
        ambient=18000,
    ),
}
