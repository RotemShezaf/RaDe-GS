#!/usr/bin/env python3
"""Build the presentation deck as a PPTX (python-pptx, no external deps).

~28 slides organised in modules so a 20-min dynamic talk can skip
through the deck. Embeds the curated heatmaps, MAE tables, and the
pipeline diagram extracted from the fourth-version DOCX.
"""
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

BASE = Path('/home/rotem.shezaf/RaDe-GS/report_presentation/notebooklm_2026-05-28')
FIG = BASE / 'figures'
OUT = BASE / 'presentation.pptx'

# 16:9 deck
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

BLANK = prs.slide_layouts[6]

# Colors
NAVY = RGBColor(0x0B, 0x2E, 0x5C)
ACCENT = RGBColor(0xC6, 0x3B, 0x2D)
GREY = RGBColor(0x6F, 0x6F, 0x6F)
BG = RGBColor(0xF8, 0xF8, 0xF8)


def add_slide():
    s = prs.slides.add_slide(BLANK)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = BG
    bg.line.fill.background()
    bg.shadow.inherit = False
    # send to back
    spTree = bg._element.getparent()
    spTree.remove(bg._element)
    spTree.insert(2, bg._element)
    return s


def add_title(s, text, subtitle=None):
    tb = s.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run(); r.text = text
    r.font.size = Pt(30); r.font.bold = True; r.font.color.rgb = NAVY; r.font.name = 'Calibri'
    if subtitle:
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.LEFT
        r2 = p2.add_run(); r2.text = subtitle
        r2.font.size = Pt(16); r2.font.color.rgb = GREY; r2.font.name = 'Calibri'
    # rule
    line = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.5), Inches(1.25), Inches(12.3), Inches(0.04))
    line.fill.solid(); line.fill.fore_color.rgb = NAVY
    line.line.fill.background()


def add_footer(s, num, total):
    tb = s.shapes.add_textbox(Inches(0.5), Inches(7.05), Inches(12.3), Inches(0.35))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run(); r.text = 'Rotem Shezaf — RaDe-GS Geodesic — May 2026'
    r.font.size = Pt(9); r.font.color.rgb = GREY; r.font.name = 'Calibri'
    tb2 = s.shapes.add_textbox(Inches(0.5), Inches(7.05), Inches(12.3), Inches(0.35))
    tf2 = tb2.text_frame
    p2 = tf2.paragraphs[0]
    p2.alignment = PP_ALIGN.RIGHT
    r2 = p2.add_run(); r2.text = f'{num} / {total}'
    r2.font.size = Pt(9); r2.font.color.rgb = GREY; r2.font.name = 'Calibri'


def add_bullets(s, items, left=Inches(0.5), top=Inches(1.5), width=Inches(12.3), height=Inches(5.2),
                 size=Pt(18)):
    tb = s.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if isinstance(item, tuple):
            text, indent = item
        else:
            text, indent = item, 0
        p.level = indent
        p.alignment = PP_ALIGN.LEFT
        # Use a single run per line; bold text wrapped in ** is detected
        if '**' in text:
            parts = text.split('**')
            for j, part in enumerate(parts):
                r = p.add_run(); r.text = part
                r.font.size = size; r.font.name = 'Calibri'
                if j % 2 == 1:
                    r.font.bold = True; r.font.color.rgb = ACCENT
        else:
            r = p.add_run(); r.text = '• ' + text if indent == 0 else '– ' + text
            r.font.size = size; r.font.name = 'Calibri'


def add_image(s, path, left, top, width=None, height=None):
    if not Path(path).exists():
        # placeholder rectangle
        rect = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width or Inches(4), height or Inches(2.5))
        rect.fill.solid(); rect.fill.fore_color.rgb = RGBColor(0xEE, 0xEE, 0xEE)
        rect.line.color.rgb = GREY
        tf = rect.text_frame
        tf.text = f'[missing: {Path(path).name}]'
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER
        return rect
    return s.shapes.add_picture(str(path), left, top, width=width, height=height)


def add_text(s, text, left, top, width, height, size=Pt(14), bold=False, color=None, align=PP_ALIGN.LEFT):
    tb = s.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(text.split('\n')):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run(); r.text = line
        r.font.size = size; r.font.name = 'Calibri'
        if bold:
            r.font.bold = True
        if color:
            r.font.color.rgb = color


def add_table(s, data, left, top, width, height, header=True, font_size=Pt(11), col_widths=None):
    rows = len(data)
    cols = len(data[0])
    t = s.shapes.add_table(rows, cols, left, top, width, height).table
    if col_widths:
        for c, w in enumerate(col_widths):
            t.columns[c].width = w
    for r_idx, row in enumerate(data):
        for c_idx, txt in enumerate(row):
            cell = t.cell(r_idx, c_idx)
            cell.text = ''
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            run = p.add_run(); run.text = str(txt)
            run.font.size = font_size; run.font.name = 'Calibri'
            if header and r_idx == 0:
                run.font.bold = True
                cell.fill.solid()
                cell.fill.fore_color.rgb = NAVY
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = BG if r_idx % 2 == 0 else RGBColor(0xEC, 0xEC, 0xEC)
    return t


# ======================================================================
# Build slides
# ======================================================================

slides_data = []  # we'll know total later for footer

def append(builder):
    slides_data.append(builder)


# --- 1. Title --------------------------------------------------------
def s1():
    s = add_slide()
    # Big title block
    tb = s.shapes.add_textbox(Inches(0.5), Inches(2.0), Inches(12.3), Inches(1.4))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = 'Geodesic Distance Prediction on Gaussian Splats'
    r.font.size = Pt(40); r.font.bold = True; r.font.color.rgb = NAVY; r.font.name = 'Calibri'

    tb2 = s.shapes.add_textbox(Inches(0.5), Inches(3.5), Inches(12.3), Inches(1.0))
    tf2 = tb2.text_frame
    p2 = tf2.paragraphs[0]; p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run(); r2.text = 'Project Status — Fifth Version (May 2026)'
    r2.font.size = Pt(22); r2.font.color.rgb = ACCENT; r2.font.name = 'Calibri'

    tb3 = s.shapes.add_textbox(Inches(0.5), Inches(5.5), Inches(12.3), Inches(1.2))
    tf3 = tb3.text_frame
    p3 = tf3.paragraphs[0]; p3.alignment = PP_ALIGN.CENTER
    r3 = p3.add_run(); r3.text = 'Rotem Shezaf'
    r3.font.size = Pt(18); r3.font.color.rgb = GREY; r3.font.name = 'Calibri'
    p4 = tf3.add_paragraph(); p4.alignment = PP_ALIGN.CENTER
    r4 = p4.add_run(); r4.text = 'Presentation to the report instructor & committee'
    r4.font.size = Pt(14); r4.font.color.rgb = GREY; r4.font.name = 'Calibri'
    p5 = tf3.add_paragraph(); p5.alignment = PP_ALIGN.CENTER
    r5 = p5.add_run(); r5.text = '2026-05-28'
    r5.font.size = Pt(14); r5.font.color.rgb = GREY; r5.font.name = 'Calibri'
    return s
append(s1)

# --- 2. Outline -----------------------------------------------------------
def s2():
    s = add_slide()
    add_title(s, 'Outline (pick what to follow — ~20 min)')
    add_bullets(s, [
        '1.  Motivation',
        '2.  Pipeline overview',
        '3.  Data: polynomial + TOSCA (new since v4: butterfly-3 + NCC + SDF)',
        '4.  Ground-truth geodesic (new since v4: subdivide + sliver + MMP per source + FMM repair)',
        '5.  Patch extraction & two-stage normalization',
        '6.  Gaussian Patch Transformer',
        '7.  Fast Marching propagation',
        '8.  Results: raw model 1.22e-5  vs  propagation 4.25e-2',
        '**9.  Bias — root cause, GT-oracle proof, mitigations    ← the main story**',
        '10. Next steps (TOSCA NCC SDF + FPS sources)',
    ], size=Pt(18))
    return s
append(s2)

# --- 3. Motivation ---------------------------------------------------------
def s3():
    s = add_slide()
    add_title(s, '1. Motivation — Why geodesics on Gaussian Splats?')
    add_bullets(s, [
        '3D Gaussian Splatting is the leading **photo-realistic** scene representation, but its surface is **implicit**',
        'Conventional geodesic algorithms (MMP, Heat Method, FMM) need an **explicit mesh** — fragile to extract from splats',
        'Huberman, Bracha & Kimmel (SSVM 2023 / arXiv 2602.22275 — 2026) built a **neural local solver + FMM** for meshes',
        'Inspired also by ShapeSplat (Ma et al. 2024) — first model trained directly on Gaussian parameters',
        '**This work: transfer the neural-local-solver + FMM paradigm from meshes to 3D Gaussian Splats**',
        ('Key complication: Gaussian centers may drift off-surface — the open problem of this report.', 1),
    ])
    return s
append(s3)

# --- 4. Pipeline diagram ---------------------------------------------------
def s4():
    s = add_slide()
    add_title(s, '2. End-to-End Pipeline')
    add_image(s, FIG / 'v4_image1.png', Inches(0.5), Inches(1.5), width=Inches(8.5))
    # right-side caption
    add_text(s, 'Six stages:\n1. Render COLMAP\n2. Train Gaussian splats (RaDe-GS)\n2b. Per-Gaussian SDF\n3. GT geodesic on embedded mesh (MMP/VTP)\n4. Extract patches (3-ring KNN)\n5. Train Gaussian Patch Transformer\n6. Fast Marching with model as local solver\n\nTwo data tracks: polynomial + TOSCA',
             Inches(9.2), Inches(1.6), Inches(3.6), Inches(5.5), size=Pt(13))
    return s
append(s4)

# --- 5. Polynomial data ----------------------------------------------------
def s5():
    s = add_slide()
    add_title(s, '3a. Polynomial Track', 'Synthetic, fully controllable geometry')
    add_bullets(s, [
        'Three analytical surfaces: **Paraboloid · Saddle · Hyperbolic Paraboloid**',
        '`level_02 / level_03 / level_04` — progressively denser Gaussian counts (level_02 is densest)',
        'Five lights per (surface, level) — `light_0 … light_4`',
        'Curvature-adaptive mesh + projection + Delaunay insertion → MMP/VTP ground-truth',
        '**Fixed since v4:** vertical projection → true closest-point orthogonal projection',
        '**Active configs:** `new_dataset_1_source` (this report) and `new_data_4_sources_uniform`',
    ])
    return s
append(s5)

# --- 6. TOSCA data ---------------------------------------------------------
def s6():
    s = add_slide()
    add_title(s, '3b. TOSCA Track — New Pipeline (since v4)', 'Real animal meshes with irregular topology')
    add_bullets(s, [
        'TOSCA meshes have only **~25 K vertices** → poor splat geometry',
        '**Butterfly-3 subdivision** → 1M–3M vertex meshes (`high_res_subdivide_butterfly_3`)',
        'New **NCC 3D texture** (`ncc_3d_texture`) — better photometric gradient than `blue_texture`',
        'Best hyperparameters per shape via benchmark sweep → `sweep_uXX` index',
        'Plus: depth-distortion loss, PGSR multi-view regularization, large-Gaussian pruning',
        '**Per-Gaussian SDF** computed after training → used as model input in TOSCA-SDF configs',
    ])
    return s
append(s6)

# --- 7. GT geodesic for TOSCA ----------------------------------------------
def s7():
    s = add_slide()
    add_title(s, '4. TOSCA Ground-Truth Geodesic — Repair Pipeline')
    add_bullets(s, [
        'Gaussians **projected via CGAL** onto subdivided mesh → embedded mesh',
        '**Sliver collapse** before MMP — otherwise MMP hangs on degenerate thin triangles',
        '**Protected isotropic remesh** (CGAL) — smooth mesh while preserving Gaussian-anchor vertices',
        '**MMP per source** — 32 SLURM jobs (24 h each, `--cpus-per-task=1`); high-vertex shapes need high-RAM node',
        'Merge batches → `gt_geodesic.npz`',
        '**FMM repair** for orphan Gaussians (`geodesic_remesh_orphan_fix.py`)',
        '**Validation** by `step7b_validate_2026-05-22.py` — 0 sentinel rows, symmetric',
    ])
    return s
append(s7)

# --- 8. Patch extraction & normalization -----------------------------------
def s8():
    s = add_slide()
    add_title(s, '5. Patch Extraction & Two-Stage Normalization')
    add_bullets(s, [
        '**Ring-1 = KNN-32** of target P → **Ring-2 = KNN of Ring-1** → **Ring-3 = KNN of Ring-2**; dedupe → max 128 neighbors',
        '**KNN is asymmetric**: B in Ring1(A) ⇎ A in Ring1(B) → propagator keeps a reverse-neighbor map',
        '**Stage 1** (patch-gen time): geodesic shift by `min_input`, xyz scaled by per-point NN mean',
        '**Stage 2** (loader): min-max on geo, xyz centering, xyz / max_dist; `mask_constant = -20.0`',
        'Audited 2026-05-26 — Stages identical between training & inference',
        '**Bug fixed 2026-05-24:** `get_item_from_raw` was not forwarding `normalize_all_neighbors` to `GaussianPatchCanonicalRotate`',
    ])
    return s
append(s8)

# --- 9. Transformer architecture -------------------------------------------
def s9():
    s = add_slide()
    add_title(s, '6. Gaussian Patch Transformer')
    add_table(s, [
        ['Component', 'Choice', 'Note'],
        ['Positional encoding', 'Sorted-neighbor sinusoidal index', 'Beat 3D spatial — rank is the inductive bias'],
        ['Token embedding', 'MLP (linear)', 'Beat Conv1d & residual MLP'],
        ['Attention mask', 'geo > target → masked', 'Enforces FM upwind condition'],
        ['Pooling', 'Masked max + mean (concat)', ''],
        ['Loss', 'MSE + log-MSE', 'Clamp guards near-zero gradients'],
        ['Variants', 'geodesic, enc-dec, split, GDS-weighted', '`geodesic` in production'],
        ['Features used', 'xyz + geo + visited_mask (+ SDF in TOSCA)', 'Gaussian attributes did not help'],
    ], Inches(0.5), Inches(1.5), Inches(12.3), Inches(4.8), font_size=Pt(13),
        col_widths=[Inches(2.8), Inches(4.7), Inches(4.8)])
    add_text(s, '**SparseContextDropout with use_r1_min** — drops only neighbors with geo ≥ r1_min — preserves closest-ring context, matches FM scenario.',
             Inches(0.5), Inches(6.4), Inches(12.3), Inches(0.6), size=Pt(13), bold=False, color=ACCENT)
    return s
append(s9)

# --- 10. FM propagation ----------------------------------------------------
def s10():
    s = add_slide()
    add_title(s, '7. Fast Marching with Transformer as Local Solver')
    add_bullets(s, [
        '**Priority-queue FM** with **batched** model call per wavefront step',
        '**Ring-1 source-neighbor seeding by Euclidean distance** — model is unreliable with only 1 visited neighbor; near-source Euclidean ≈ geodesic (0–3 % error)',
        '**`p_u_threshold` audited:** inference `max(visited)+1` matches training `gt[P]` (valid/beyond split identical at the wavefront)',
        '**Reverse neighbor map** keeps asymmetric KNN consistent',
        'Dead code removed 2026-05-26 (4 pieces); NPZ outputs bit-identical before/after',
    ])
    return s
append(s10)

# --- 11. Raw-model MAE table -----------------------------------------------
def s11():
    s = add_slide()
    add_title(s, '8a. Result — Raw Model vs GT (1-source polynomial)', 'MAE ≈ 1.22 × 10⁻⁵ across all 9 (shape × level) cells')
    add_image(s, FIG / 'mae_table_raw_model.png', Inches(0.8), Inches(1.6), width=Inches(7.5))
    add_table(s, [
        ['Shape', 'Grand Mean'],
        ['HypParab', '9.3e-06'],
        ['Paraboloid', '1.9e-05'],
        ['Saddle', '8.2e-06'],
        ['ALL', '1.22e-05'],
    ], Inches(9.0), Inches(2.4), Inches(3.8), Inches(3.5), font_size=Pt(14),
        col_widths=[Inches(1.8), Inches(2.0)])
    add_text(s, '→ The transformer is essentially at float32 noise on the patch task.',
             Inches(0.5), Inches(6.4), Inches(12.3), Inches(0.6), size=Pt(15), bold=True, color=ACCENT)
    return s
append(s11)

# --- 12. Propagation MAE table ---------------------------------------------
def s12():
    s = add_slide()
    add_title(s, '8b. Result — Full FM Propagation', 'MAE ≈ 4.25 × 10⁻² grand mean (Saddle level_03 / level_04 not completed)')
    add_image(s, FIG / 'mae_table_propagation.png', Inches(0.8), Inches(1.6), width=Inches(7.5))
    add_table(s, [
        ['Shape', 'Grand Mean'],
        ['HypParab', '4.7e-02'],
        ['Paraboloid', '3.6e-02'],
        ['Saddle', '4.8e-02*'],
        ['ALL', '4.25e-02'],
    ], Inches(9.0), Inches(2.4), Inches(3.8), Inches(3.5), font_size=Pt(14),
        col_widths=[Inches(1.8), Inches(2.0)])
    add_text(s, '* Saddle level_03 / level_04 propagation runs did not complete',
             Inches(0.5), Inches(6.0), Inches(12.3), Inches(0.5), size=Pt(11), color=GREY)
    add_text(s, '→ ~3 500× worse than the raw model. The gap is NOT the model — see next slides.',
             Inches(0.5), Inches(6.4), Inches(12.3), Inches(0.6), size=Pt(15), bold=True, color=ACCENT)
    return s
append(s12)

# --- 13. Heatmap comparison ------------------------------------------------
def s13():
    s = add_slide()
    add_title(s, '8c. Heatmap — Hyperbolic Paraboloid level_02 light_0')
    add_text(s, 'Raw model (GT vs Pred)', Inches(0.5), Inches(1.4), Inches(6.0), Inches(0.4), size=Pt(14), bold=True)
    add_image(s, FIG / 'raw_level_02_light_0_HyperbolicParaboloid.png', Inches(0.5), Inches(1.8), width=Inches(6.0))
    add_text(s, 'Full FM propagation (GT vs Pred)', Inches(7.0), Inches(1.4), Inches(6.0), Inches(0.4), size=Pt(14), bold=True)
    add_image(s, FIG / 'propagation_level_02_light_0_HyperbolicParaboloid.png', Inches(7.0), Inches(1.8), width=Inches(6.0))
    return s
append(s13)

# --- 14. Density catastrophe -----------------------------------------------
def s14():
    s = add_slide()
    add_title(s, '8d. Density catastrophe', 'Doubling the Gaussian count ≈ 5× the propagation MAE')
    add_table(s, [
        ['Resolution', '# Gaussians', 'MAE', 'bias'],
        ['level_04', '38 392', '0.022', '−0.021'],
        ['level_03', '45 390', '0.029  (+33 %)', '−0.027'],
        ['level_02', '84 357', '0.101  (≈ 5×)', '−0.099'],
    ], Inches(2.0), Inches(2.0), Inches(9.3), Inches(2.4), font_size=Pt(15),
        col_widths=[Inches(2.0), Inches(2.5), Inches(2.4), Inches(2.4)])
    add_text(s, 'HyperbolicParaboloid, 1-source, light_0.\nSuper-linear scaling ⇒ cascading bias compounds quadratically (or worse) with propagation depth.',
             Inches(0.5), Inches(5.0), Inches(12.3), Inches(1.5), size=Pt(15), align=PP_ALIGN.CENTER)
    return s
append(s14)

# --- 15. THE BIAS — physical mechanism -------------------------------------
def s15():
    s = add_slide()
    add_title(s, '9. The Bias — Physical Mechanism', 'Gaussian centers drift below the reconstructed surface')
    add_table(s, [
        ['CC size group', 'N', 'MAE', 'bias', '% |SDF| > 0.005'],
        ['1 (singleton)', '221', '0.006', '−0.005', '0 %'],
        ['2–50', '9 346', '0.013', '−0.013', '0.11 %'],
        ['51–500', '2 235', '0.015', '−0.015', '0 %'],
        ['501–5 000', '3 946', '0.001', '+0.0003', '1.24 %'],
        ['5 001 +', '22 644', '0.030', '−0.028', '13.63 %'],
    ], Inches(0.7), Inches(1.5), Inches(12.0), Inches(3.5), font_size=Pt(13))
    add_text(s, 'Large connected components — where ~all propagation happens — have **3–5× more off-surface drift** than small ones.\n'
                'Chords between sub-surface Gaussians under-estimate the geodesic arc by ε ≈ 2–3 % per step.',
             Inches(0.5), Inches(5.3), Inches(12.3), Inches(1.5), size=Pt(14), align=PP_ALIGN.CENTER)
    return s
append(s15)

# --- 16. Bias math ---------------------------------------------------------
def s16():
    s = add_slide()
    add_title(s, '9b. Bias math — multiplicative cascade')
    add_text(s, 'Assume all neighbour geodesics in the patch are biased by factor (1 − ε):',
             Inches(0.5), Inches(1.5), Inches(12.3), Inches(0.5), size=Pt(16), bold=True)
    add_text(s, '• Stage 1 normalization (geo shift + xyz scale) → scales by (1 − ε)\n'
                '• Stage 2 max_dist is **xyz-based** (unbiased) → relative geodesic scale preserved\n'
                '• Model output (≈ linear in input geo scale) → pred_norm ≈ target_gt_norm · (1 − ε)\n'
                '• Denormalize Stage 2 then Stage 1 → **pred ≈ target_gt · (1 − ε)**',
             Inches(0.8), Inches(2.1), Inches(12.0), Inches(2.4), size=Pt(15))
    add_text(s, '⇒  bias  ≈  −ε · target_gt    (linear in distance)',
             Inches(0.5), Inches(4.5), Inches(12.3), Inches(0.7), size=Pt(20), bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
    add_table(s, [
        ['GT bin', 'empirical ε', 'bias'],
        ['0.6–0.8', '0.6 %', '−0.0045'],
        ['0.8–1.0', '2.6 %', '−0.023'],
        ['1.6–1.8', '2.8 %', '−0.048'],
    ], Inches(3.5), Inches(5.4), Inches(6.5), Inches(1.7), font_size=Pt(13))
    return s
append(s16)

# --- 17. GT-oracle ablation ------------------------------------------------
def s17():
    s = add_slide()
    add_title(s, '9c. GT-oracle ablation — the model is not the problem')
    add_text(s, 'Same model. Same scene. Feed GT neighbour distances instead of FM-cascaded distances.',
             Inches(0.5), Inches(1.5), Inches(12.3), Inches(0.5), size=Pt(15), bold=True)
    add_table(s, [
        ['metric', 'Full FM', 'Oracle GT context', 'factor'],
        ['MAE', '0.0244', '0.000012', '≈ 2 000 ×'],
        ['Mean bias', '−0.0239', '+0.000001', '≈ 24 000 ×'],
        ['RMSE', '0.0381', '0.000031', '≈ 1 200 ×'],
        ['Max abs error', '0.1249', '0.0029', '≈ 43 ×'],
        ['R²', '0.9938', '1.000000', '—'],
    ], Inches(2.0), Inches(2.1), Inches(9.3), Inches(3.2), font_size=Pt(14))
    add_text(s, '→ The bias is **entirely** a propagation artifact. The model itself is bias-free.',
             Inches(0.5), Inches(5.7), Inches(12.3), Inches(0.7), size=Pt(18), bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
    return s
append(s17)

# --- 18. Bias by GT distance graph ----------------------------------------
def s18():
    s = add_slide()
    add_title(s, '9d. Error vs distance — propagation')
    add_image(s, FIG / 'error_graph_propagation.png', Inches(1.0), Inches(1.5), width=Inches(11.0))
    add_text(s, 'Far frontier (GT > 0.8): bias jumps from −0.003 to −0.048 — full Ring-k context but compounded ε ≈ 2.8 %.',
             Inches(0.5), Inches(6.6), Inches(12.3), Inches(0.6), size=Pt(13), align=PP_ALIGN.CENTER)
    return s
append(s18)

# --- 19. Ruled out ---------------------------------------------------------
def s19():
    s = add_slide()
    add_title(s, '9e. What we ruled out')
    add_table(s, [
        ['Hypothesis', 'Verdict'],
        ['Outlier filter mis-tuning', 'Thresholds 2000× too loose to fire; tightening worsens deep bins'],
        ['p_u_threshold bug', 'max(visited)+1 audited correct at the wavefront'],
        ['Sparse frontier context', 'Bias large even when avg_visited_nbrs ≈ 115'],
        ['Refinement passes', 'No-op at float32 — output NPZs bit-identical'],
        ['Near-source / Euclidean seeding bias', 'Bias ≈ 0 in the first ~100 FM steps'],
        ['Order corruption at Ring-1', '100 % match between FM visited order and GT order'],
        ['Local-Dijkstra floor', 'Catastrophic over-correction (MAE 0.038)'],
        ['Geo-min preservation in downsample', 'Downsample never fires under current p_u'],
    ], Inches(0.7), Inches(1.5), Inches(12.0), Inches(5.5), font_size=Pt(13),
       col_widths=[Inches(4.0), Inches(8.0)])
    return s
append(s19)

# --- 20. Mitigations -------------------------------------------------------
def s20():
    s = add_slide()
    add_title(s, '9f. Mitigations — in order of expected lift')
    add_table(s, [
        ['Mitigation', 'Status', 'Notes'],
        ['FPS sources on projected positions', 'Running now', "User's hypothesis: cures source-side bias"],
        ['SDF as model input feature', 'Active in TOSCA SDF-variant', 'Signals off-surface drift'],
        ['FM + Dijkstra weighted average', 'Validated on 1 scene', 'MAE 0.024 → 0.009 (2.6×); no retraining'],
        ['Multiplicative GeodesicScaleNoiseAug', 'Proposed; not implemented', 'Matches (1−ε) bias pattern exactly'],
    ], Inches(0.5), Inches(1.5), Inches(12.3), Inches(4.0), font_size=Pt(13),
       col_widths=[Inches(3.8), Inches(3.0), Inches(5.5)])
    add_text(s, 'Optimal blend in the test scene: w* ≈ 0.37 · FM + 0.63 · (model with Dijkstra context)',
             Inches(0.5), Inches(6.0), Inches(12.3), Inches(0.6), size=Pt(15), bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
    return s
append(s20)

# --- 21. TOSCA NCC SDF eval — TBD -----------------------------------------
def s21():
    s = add_slide()
    add_title(s, '10a. TOSCA NCC-3D SDF Evaluation', 'In progress — results to be added before submission')
    add_bullets(s, [
        '**Target config:** `combined_tosca_subdivide_sdf_ring3`',
        '**Shapes:** subset of `tosca_all_ncc_3d.txt` — number depends on time',
        'Stage 1: raw-model vs GT  (per-shape, fast)',
        'Stage 2: full FM propagation  (per-shape, slow)',
        'Stage 3: optional multi-shape sweep  (`run_all_evaluations_subdivide.sh`)',
        '**Open issue:** orphan-Gaussian rate after subdivide+remesh — already mitigated by FMM repair',
        '*Results table placeholder — to be filled in after the runs complete*',
    ])
    return s
append(s21)

# --- 22. FPS source experiment — TBD --------------------------------------
def s22():
    s = add_slide()
    add_title(s, '10b. FPS source experiment', 'Test the user hypothesis: better sources reduce bias')
    add_bullets(s, [
        '**Hypothesis:** sources placed by FPS on **projected** Gaussian positions reduce off-surface drift in source neighborhoods → smaller ε at the start of propagation',
        '**Scene:** HyperbolicParaboloid · level_02 · light_0 (worst observed)',
        'Re-select sources via FPS on projected positions → re-run patch gen → raw eval → full FM',
        'Compare bias-vs-FM-rank curve to the current run',
        '*Results placeholder — to be filled in after the run completes*',
    ])
    return s
append(s22)

# --- 23. Next steps --------------------------------------------------------
def s23():
    s = add_slide()
    add_title(s, '11. Next steps')
    add_bullets(s, [
        'Complete TOSCA NCC SDF eval (raw + full FM) on validated shapes',
        'Complete FPS-source experiment on the polynomial benchmark',
        'Rerun Saddle level_03 / level_04 propagation (did not complete in this snapshot)',
        'Quantitative comparison with mesh-based methods (Huberman et al.)',
        'If FPS + SDF do not close the gap: implement **multiplicative** `GeodesicScaleNoiseAug` and retrain',
        'Long-term: scale to large scenes (multi-source averaging; explicit scale token in the model)',
    ])
    return s
append(s23)

# --- 24. Q&A title ---------------------------------------------------------
def s24():
    s = add_slide()
    tb = s.shapes.add_textbox(Inches(0.5), Inches(2.5), Inches(12.3), Inches(2.5))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = 'Questions?'
    r.font.size = Pt(60); r.font.bold = True; r.font.color.rgb = NAVY; r.font.name = 'Calibri'
    p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run(); r2.text = 'rotem.shezaf@gmail.com'
    r2.font.size = Pt(22); r2.font.color.rgb = GREY; r2.font.name = 'Calibri'
    return s
append(s24)

# ---- BACKUP slides (deep dives, skip unless asked) ----------

# --- 25. BACKUP — bibliography --------------------------------------------
def s25():
    s = add_slide()
    add_title(s, 'Backup — Bibliography')
    add_bullets(s, [
        '**RaDe-GS** (Zhang et al. 2024) — arXiv:2406.01467',
        '**GOF** (Yu et al. 2024) — arXiv:2404.10772',
        '**MILo** (Guédon et al. 2025) — arXiv:2506.24096',
        '**PGSR** (Chen et al. 2024) — arXiv:2406.06521',
        '**Shape-Splats** (Liu et al. 2024) — arXiv:2401.05320',
        '**ShapeSplat / Gaussian-MAE** (Ma et al. 2024) — arXiv:2408.10380',
        '**Deep Accurate Solver for the Geodesic Problem** — Huberman, Bracha, Kimmel (SSVM 2023 / arXiv:2602.22275)',
        '**MMP** — Mitchell, Mount, Papadimitriou (1987)',
        '**FMM** — Sethian (PNAS 1996)',
    ], size=Pt(15))
    return s
append(s25)

# --- 26. BACKUP — code health / dead code removed --------------------------
def s26():
    s = add_slide()
    add_title(s, 'Backup — 2026-05-26 audit & dead-code removal')
    add_bullets(s, [
        'Floor check in main FM loop on `_source_ring_nbrs` — never executed; removed',
        'Skip-guard in `_update_wavefront_for_points` — never executed; removed',
        'Orphaned `_normalize_xyz_geodesic` body in `gaussian_dataset.py` — sat after `return`; removed',
        'Unused `_get_current_normalization` in `input_builder.py` — defined never called; removed',
        '`--max_visited` default in `run_eval_propagation.py` was 2000 — silently capped full runs; fixed to None',
        '`PatchConfig` was not propagating `outlier_max_removal_fraction` from YAML; fixed',
        '`get_item_from_raw` was not forwarding `normalize_all_neighbors` to canonical-rotate; fixed 2026-05-24',
        '**NPZ outputs bit-identical pre/post all removals — zero behaviour change.**',
    ], size=Pt(14))
    return s
append(s26)

# --- 27. BACKUP — Architecture variants --------------------------
def s27():
    s = add_slide()
    add_title(s, 'Backup — Transformer architecture variants')
    add_table(s, [
        ['Variant', 'Description'],
        ['geodesic (production)', 'Standard self-attention + monotonicity mask (geo > target)'],
        ['geodesic_enc_dec', 'Encoder on xyz no mask; decoder applies geodesic mask'],
        ['split', 'Two tokens per neighbour: attribute + geodesic'],
        ['split_enc_dec', 'Split tokens + enc-dec stack'],
        ['GDS-weighted', 'Replaces softmax attention with Graph-Geodesic-Distance Score'],
    ], Inches(0.5), Inches(1.5), Inches(12.3), Inches(4.5), font_size=Pt(14),
       col_widths=[Inches(3.5), Inches(8.8)])
    add_text(s, 'Production model: `models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml`',
             Inches(0.5), Inches(6.3), Inches(12.3), Inches(0.5), size=Pt(13), color=GREY)
    return s
append(s27)

# --- 28. BACKUP — Active code map ----------------------------
def s28():
    s = add_slide()
    add_title(s, 'Backup — Active vs deprecated code (as of 2026-05-28)')
    add_table(s, [
        ['Item', 'Status'],
        ['models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml', 'Active (this report)'],
        ['models/configs/new_data_4_sources_uniform/combined_polynomial_ring3.yaml', 'Active'],
        ['models/configs/tosca/combined_tosca_subdivide_sdf_ring3.yaml', 'Active (TOSCA)'],
        ['models/configs/new_dataset/* (old) ', 'Deprecated — past attempts'],
        ['Gaussian_MAE/  (ShapeSplat reference)', 'Reference only, not integrated'],
        ['Old TOSCA pipeline without _subdivide_butterfly_3', 'Deprecated — subdivision required'],
        ['notebooklm_context_2026-05-24_TOSCA_*.txt', 'Stale (pre-1src, pre-bias)'],
    ], Inches(0.5), Inches(1.5), Inches(12.3), Inches(5.0), font_size=Pt(12),
       col_widths=[Inches(8.0), Inches(4.3)])
    return s
append(s28)


# ===== build all =====
total = len(slides_data)
for i, build in enumerate(slides_data, start=1):
    s = build()
    if i != 1 and i != 24:  # don't add footer on title / Q&A
        add_footer(s, i, total)

prs.save(OUT)
print(f'wrote {OUT.stat().st_size / 1024:.0f} KB to {OUT}')
print(f'slides: {total}')
