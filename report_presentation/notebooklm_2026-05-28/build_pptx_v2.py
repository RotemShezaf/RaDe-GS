#!/usr/bin/env python3
"""RaDe-GS geodesic presentation v2 — clean theme, rebuilt per user's slide spec.

Structure (~22 slides):
  1 Title
  5 Background  (classic geodesic / deep accurate solver / Gaussian Splatting /
                 RaDe-GS+GOF+mesh-extraction / ShapeSplat)
  1 Motivation  (why geodesics on splats is geometrically challenging)
  6 Methodology (pipeline image / patch creation / GT geodesic / architecture+challenges / propagator)
  6 Results     (polynomial table+log-arrays / polynomial heatmaps / bias problem /
                 polynomial SDF stats / TOSCA table* / TOSCA heatmaps*)   (* = placeholder)
  3 Conclusions
  1 Q&A
"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

BASE = Path('/home/rotem.shezaf/RaDe-GS/report_presentation/notebooklm_2026-05-28')
FIG  = BASE / 'figures'
ARCH = Path('/home/rotem.shezaf/RaDe-GS/models/GaussianPatchTransformer_architecture.png')
OUT  = BASE / 'presentation.pptx'

prs = Presentation()
prs.slide_width  = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]

# ---- clean theme ----
INK   = RGBColor(0x1F, 0x2A, 0x37)   # near-black slate
ACCENT= RGBColor(0x25, 0x63, 0xEB)   # one accent blue
MUTE  = RGBColor(0x6B, 0x72, 0x80)   # grey
RULE  = RGBColor(0xE5, 0xE7, 0xEB)   # light rule
GREEN = RGBColor(0x05, 0x96, 0x69)
RED   = RGBColor(0xC0, 0x39, 0x2B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT  = 'Calibri'

slides = []
def newslide():
    s = prs.slides.add_slide(BLANK)
    slides.append(s)
    return s

def title(s, text, sub=None):
    tb = s.shapes.add_textbox(Inches(0.6), Inches(0.42), Inches(12.1), Inches(1.0))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = text
    r.font.size = Pt(28); r.font.bold = True; r.font.color.rgb = INK; r.font.name = FONT
    if sub:
        p2 = tf.add_paragraph(); r2 = p2.add_run(); r2.text = sub
        r2.font.size = Pt(14); r2.font.color.rgb = ACCENT; r2.font.name = FONT
    ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.42), Inches(12.1), Pt(2.2))
    ln.fill.solid(); ln.fill.fore_color.rgb = ACCENT; ln.line.fill.background(); ln.shadow.inherit = False

def bullets(s, items, top=1.7, left=0.7, width=12.0, height=5.0, size=18, gap=True):
    tb = s.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame; tf.word_wrap = True
    first = True
    for it in items:
        lvl = 0; txt = it
        if isinstance(it, tuple): txt, lvl = it
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = lvl
        if gap: p.space_after = Pt(8)
        marker = '•  ' if lvl == 0 else '–  '
        # bold spans wrapped in **...**
        segs = txt.split('**')
        r0 = p.add_run(); r0.text = (marker if not txt.startswith('§') else '')
        r0.font.size = Pt(size-lvl*2); r0.font.color.rgb = INK; r0.font.name = FONT
        if txt.startswith('§'):  # section header line
            segs = [txt[1:]]
        for i, seg in enumerate(segs):
            if seg == '': continue
            r = p.add_run(); r.text = seg
            r.font.size = Pt(size-lvl*2); r.font.name = FONT
            r.font.color.rgb = ACCENT if (i % 2 == 1) else (MUTE if lvl > 0 else INK)
            if i % 2 == 1: r.font.bold = True
    return tb

def textbox(s, text, left, top, width, height, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT, italic=False):
    tb = s.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame; tf.word_wrap = True
    for i, line in enumerate(text.split('\n')):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run(); r.text = line
        r.font.size = Pt(size); r.font.color.rgb = color; r.font.bold = bold
        r.font.italic = italic; r.font.name = FONT
    return tb

def footnote(s, text):
    textbox(s, text, 0.6, 7.0, 12.1, 0.4, size=9, color=MUTE, italic=True)

def pagenum(s, n=None):
    # auto: a slide's number is its position in the deck (set when newslide() appended it)
    textbox(s, str(len(slides)), 12.7, 7.0, 0.5, 0.35, size=9, color=MUTE, align=PP_ALIGN.RIGHT)

def img(s, path, left, top, width=None, height=None, caption=None):
    path = str(path)
    if Path(path).exists():
        pic = s.shapes.add_picture(path, Inches(left), Inches(top),
                                   width=Inches(width) if width else None,
                                   height=Inches(height) if height else None)
        if caption:
            textbox(s, caption, left, top + (height or 3) + 0.05, width or 5, 0.4, size=10,
                    color=MUTE, align=PP_ALIGN.CENTER)
        return pic
    # placeholder box
    w = width or 5; h = height or 3
    box = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(w), Inches(h))
    box.fill.solid(); box.fill.fore_color.rgb = RGBColor(0xF3,0xF4,0xF6)
    box.line.color.rgb = RULE; box.shadow.inherit = False
    tf = box.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = caption or f'[image: {Path(path).name}]'
    r.font.size = Pt(12); r.font.color.rgb = MUTE; r.font.name = FONT
    return box

def table(s, data, left, top, width, height, font_size=12, header=True, col_widths=None,
          highlight_col=None):
    rows, cols = len(data), len(data[0])
    gt = s.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width), Inches(height)).table
    if col_widths:
        for c, w in enumerate(col_widths): gt.columns[c].width = Inches(w)
    for ri, row in enumerate(data):
        for ci, val in enumerate(row):
            cell = gt.cell(ri, ci); cell.text = ''
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            # support two-line "raw / prop" cell with a slash; keep simple
            r = p.add_run(); r.text = str(val); r.font.name = FONT; r.font.size = Pt(font_size)
            if header and ri == 0:
                r.font.bold = True; r.font.color.rgb = WHITE
                cell.fill.solid(); cell.fill.fore_color.rgb = ACCENT
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE if ri % 2 else RGBColor(0xF7,0xF9,0xFC)
                r.font.color.rgb = INK
    return gt

# =====================================================================
# 1. TITLE
# =====================================================================
s = newslide()
textbox(s, 'Geodesic Distance Prediction on Gaussian Splats', 0.8, 2.5, 11.7, 1.5,
        size=40, color=INK, bold=True, align=PP_ALIGN.CENTER)
ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(4.5), Inches(4.0), Inches(4.3), Pt(2.5))
ln.fill.solid(); ln.fill.fore_color.rgb = ACCENT; ln.line.fill.background(); ln.shadow.inherit=False
textbox(s, 'A learned local solver for fast, accurate geodesics on 3D Gaussian Splats',
        0.8, 4.2, 11.7, 0.6, size=16, color=ACCENT, align=PP_ALIGN.CENTER)
textbox(s, 'Rotem Shezaf', 0.8, 5.4, 11.7, 0.5, size=18, color=INK, align=PP_ALIGN.CENTER, bold=True)
textbox(s, 'Project status presentation  ·  2026-05-28', 0.8, 5.9, 11.7, 0.4, size=13,
        color=MUTE, align=PP_ALIGN.CENTER)

BG = FIG / 'bg'

# =====================================================================
# BACKGROUND 1 — classic geodesics (MMP + Fast Marching)
# =====================================================================
s = newslide()
title(s, 'Background — Geodesic distance on surfaces', 'Classical methods: exact vs. fast')
bullets(s, [
    'A **geodesic** is the shortest path between two points along a surface — the curved-space analogue of Euclidean distance',
    '**MMP / VTP (exact):** the distance wavefront is propagated **face-by-face across the mesh** — each edge carries "windows" (intervals of exact distance) that are pushed into neighbouring triangles',
    ('Exact on the polyhedron, but **O(n² log n)** worst case — heavy on large meshes', 1),
    '**Fast Marching (FMM):** solves the Eikonal equation |∇u| = 1 with an upwind, monotone front — **O(n log n)** but only **first-order** accurate',
    'Both are **mesh-only**: they need an explicit, clean triangle mesh to march over',
], size=17, top=1.65, height=3.0)
img(s, BG / 'geodesic_wavefronts.png', 2.1, 4.65, width=9.1,
    caption='Geodesic distance level-sets (wavefronts) on surfaces')
footnote(s, 'Mitchell, Mount & Papadimitriou (1987), MMP exact geodesics  ·  Sethian (1996), Fast Marching Method')
pagenum(s)

# =====================================================================
# BACKGROUND 2 — Deep Accurate Solver (Huberman-Bracha-Kimmel)
# =====================================================================
s = newslide()
title(s, 'Background — A deep, accurate geodesic solver', 'A learned local solver replaces the polyhedral update')
bullets(s, [
    'Huberman, Bracha & Kimmel: a **neural network is the local solver inside Fast Marching** — it **replaces the classical triangle (polyhedral) distance update** with a learned, higher-order one',
    '**Coarse-to-fine bootstrapping:** ground-truth distances are produced on a **finely-sampled mesh** with an accurate scheme, then used to train the network to a **third-order** local update',
    '§My contribution — two innovations:',
    ('**(1)** the local solver is a **Transformer**', 1),
    ('**(2)** transfer it from **meshes → 3D Gaussian Splats** (no explicit mesh at inference)', 1),
], size=16, top=1.6, height=2.5)
img(s, BG / 'bootstrapping.png', 2.4, 4.35, width=8.5,
    caption='Bootstrapping: smooth surface → fine sampling → 2nd-order MMP mesh → learned (NN) update on geodesic level-sets')
footnote(s, 'Huberman, Bracha & Kimmel — "Deep Accurate Solver for the Geodesic Problem" (SSVM 2023; arXiv:2602.22275, 2026)')
pagenum(s)

# =====================================================================
# BACKGROUND 3 — Gaussian Splatting (general)
# =====================================================================
s = newslide()
title(s, 'Background — 3D Gaussian Splatting', 'A photo-realistic, mesh-free scene representation')
bullets(s, [
    'A scene is a cloud of **anisotropic 3D Gaussians** — each with position, covariance (scale + rotation), opacity and colour',
    '**Volume rendering:** every pixel is a **front-to-back α-composite** of the Gaussians hit along the ray, C = Σᵢ cᵢ αᵢ ∏ⱼ<ᵢ(1−αⱼ)',
    'Fully **differentiable rasterization** → fast training, real-time rendering, optimised against multi-view photometric loss',
    'Crucially for us: the surface is **implicit** — there is **no triangle mesh** to run a classical geodesic solver on',
], size=16, top=1.65, left=0.7, width=6.0, height=4.8)
img(s, BG / 'volume_rendering.png', 7.3, 2.2, width=5.6)
footnote(s, 'Kerbl, Kopanas, Leimkühler & Drettakis (2023) — 3D Gaussian Splatting for Real-Time Radiance Field Rendering')
pagenum(s)

# =====================================================================
# BACKGROUND 4 — GS geometry (1/2): RaDe-GS depth & normal
# =====================================================================
s = newslide()
title(s, 'Background — Gaussian Splats & geometry (1/2): RaDe-GS', 'Getting clean geometry out of splats')
bullets(s, [
    'Vanilla 3DGS optimises **appearance, not geometry** — centers drift off the surface ("floaters", fuzzy depth)',
    '**RaDe-GS** (our base): **rasterization-aware depth** plus **depth-consistency and normal-consistency losses**',
    ('→ much flatter, cleaner surfaces, without losing 3DGS speed', 1),
    'Regularization lineage from **PGSR** (multi-view + planar priors)',
], size=16, top=1.65, left=0.7, width=6.0, height=4.8)
img(s, BG / 'depth_normal.png', 7.3, 2.2, width=5.6)
footnote(s, 'Zhang et al. (2024) RaDe-GS  ·  depth/normal regularization follows PGSR (Chen et al. 2024)')
pagenum(s)

# =====================================================================
# BACKGROUND 5 — GS geometry (2/2): marching tetrahedra + opacity field
# =====================================================================
s = newslide()
title(s, 'Background — Gaussian Splats & geometry (2/2): surface extraction', 'Marching tetrahedra on an opacity field')
bullets(s, [
    '**GOF (Gaussian Opacity Fields):** define an **opacity field** over space; the surface is its **level-set** (α = τ)',
    '**Marching Tetrahedra:** tessellate space into tetrahedra and extract the opacity level-set as a triangle mesh (RaDe-GS uses this for mesh extraction)',
    'Yields an explicit mesh **and a per-Gaussian signed distance (SDF)** to the surface',
    ('but extraction still adds holes / sliver triangles — the splat surface is only approximate', 1),
], size=16, top=1.65, left=0.7, width=6.0, height=4.8)
img(s, BG / 'marching_tet_opacity.png', 7.3, 2.2, width=5.6)
footnote(s, 'Yu, Sattler & Geiger (2024) — Gaussian Opacity Fields  ·  Marching Tetrahedra mesh extraction')
pagenum(s)

# =====================================================================
# BACKGROUND 6 — ShapeSplat
# =====================================================================
s = newslide()
title(s, 'Background — Learning directly from Gaussian parameters (ShapeSplat)',
      'The precedent for a network that reads splat parameters')
bullets(s, [
    '**ShapeSplat:** trains a model **directly on Gaussian-splat parameters** (a Gaussian-MAE pretext task) for shape understanding',
    'Shows splat parameters are a viable **learnable representation** — not just a rendering trick',
    'Inspiration for our design: feed a network the **local neighbourhood of Gaussians** and have it reason about geometry',
    '§Our thesis (one line):',
    ('Take the **learned local geodesic solver** (Huberman et al.) and realise it as a **Transformer over local Gaussian patches** — geodesics on splats, no mesh at inference', 1),
], size=18)
footnote(s, 'Ma et al. (2024) — ShapeSplat: a large-scale dataset of Gaussian Splats & Gaussian-MAE')
pagenum(s)

# =====================================================================
# MOTIVATION — why challenging on GS
# =====================================================================
s = newslide()
title(s, 'Why is this geometrically challenging on Gaussian Splats?')
bullets(s, [
    '**No mesh:** classical MMP/FMM have nothing to march over — we must define the local solver on the raw point cloud',
    '**Gaussians sit off the true surface:** the α-rendered surface is systematically **below** the real surface in most regions',
    ('A straight chord between two below-surface centers **under-estimates** the true surface arc', 1),
    '**Uneven sampling:** Gaussian density varies wildly across the surface — neighbourhoods are not uniform',
    '**No ground-truth scale cue:** from positions alone the model cannot tell how far off-surface it is (unless we give it an SDF)',
    '§These two — **below-surface bias** and **uneven spacing** — are the core challenges this project confronts',
], size=18)
pagenum(s, 7)

# =====================================================================
# METHOD 1 — pipeline overview (image)
# =====================================================================
s = newslide()
title(s, 'Method — End-to-end pipeline')
img(s, FIG / 'v4_image1.png', 1.7, 1.7, width=9.9)
textbox(s, 'Render COLMAP dataset  →  train RaDe-GS splats (+per-Gaussian SDF)  →  GT geodesic on the refined mesh  →  '
           'extract 3-ring patches  →  train Gaussian Patch Transformer  →  Fast-Marching propagation with the transformer as local solver',
        0.7, 6.35, 12.0, 0.7, size=12, color=MUTE, align=PP_ALIGN.CENTER)
pagenum(s, 8)

# =====================================================================
# METHOD 2 — patch creation
# =====================================================================
s = newslide()
title(s, 'Method — Patch creation', 'What the Transformer sees for each target Gaussian')
bullets(s, [
    '**3-ring KNN neighbourhood:** Ring-1 = K nearest centers (K=32) → Ring-2 = KNN of Ring-1 → Ring-3 = KNN of Ring-2',
    'Deduplicated and capped at **≤ 128 neighbours**; per-neighbour features: **xyz, geodesic, visited-mask** (+ optional **SDF**)',
    '**Transforms:** canonical rotation of the patch; we also **drop part of the neighbours** during training (context dropout) for robustness',
    '**Normalization (the key one):** each patch is divided by its **max distance** → scale-normalised so the model is local-scale invariant',
    ('(a geodesic shift + per-patch spatial scaling are also applied — identical at train & inference)', 1),
], size=18)
footnote(s, 'Neighbour graph is built from Gaussian centers only; the same normalization is applied at training and at inference.')
pagenum(s, 9)

# =====================================================================
# METHOD 3 — GT geodesic + SDF
# =====================================================================
s = newslide()
title(s, 'Method — Ground-truth geodesics & per-Gaussian SDF')
bullets(s, [
    '**GT geodesics are computed with MMP** on a clean, fine mesh — the "grained-through" mesh, not on the raw splats',
    '**Polynomial track:** mesh built from the analytic surface; **mesh refinement** densifies around Gaussian vertices (details in the report)',
    '**TOSCA track:** reconstructed mesh from the splats, then **isotropic remeshing** + refinement to make it MMP-ready',
    '**Per-Gaussian SDF:** signed distance of each center to the surface, in the spirit of **GOF\'s opacity/level-set geometry**',
    ('Feeds the model an explicit **off-surface cue** — available for TOSCA; the polynomial models have **no SDF**', 1),
], size=18)
footnote(s, 'GT geodesic: MMP/VTP on the refined mesh.  SDF connects to GOF (Yu et al. 2024) opacity-field geometry.')
pagenum(s, 10)

# =====================================================================
# METHOD 4 — architecture + challenges
# =====================================================================
s = newslide()
title(s, 'Method — Gaussian Patch Transformer: architecture & challenges')
img(s, ARCH, 0.5, 1.7, height=5.0)
bullets(s, [
    '§Architecture',
    'Transformer over patch tokens',
    'Monotonicity **attention mask** (geo > target masked)',
    'Masked **max+mean** pooling',
    'Loss: **MSE + Huber**',
    '§Two core challenges',
    '**Bias:** Gaussians lie **below** the surface',
    '**Uneven spacing** of Gaussians',
    '**GT-oracle check:** with clean (GT) context the model is near-perfect (**~2000× lower MAE**) → architecture is sound; the bias is a *data/propagation* problem',
], top=1.7, left=6.7, width=6.2, size=15)
footnote(s, 'Current production model uses MSE + Huber loss. GT-oracle: feeding GT neighbour distances drops MAE ~2000×.')
pagenum(s, 11)

# =====================================================================
# METHOD 5 — propagator
# =====================================================================
s = newslide()
title(s, 'Method — Fast-Marching propagation (the propagator)')
bullets(s, [
    'Global distances are produced by **Fast Marching**, but the per-step local solver is the **Transformer** (not the classical Eikonal update)',
    'A monotone wavefront expands outward from the source; each popped point is solved from its **already-visited** neighbours',
    '**KNN is asymmetric** (B∈KNN(A) ⇏ A∈KNN(B)) → the propagator keeps a reverse-neighbour map so updates push correctly',
    'Batched updates over the wavefront for GPU efficiency',
    '§The catch:',
    'Because the **α-rendered Gaussian surface is genuinely below** the true surface, neighbour chords under-estimate arcs — and Fast Marching **accumulates** that error step after step',
], size=18)
footnote(s, 'Implementation detail (priority queue, batching) is not essential — the key idea is "Transformer as the FM local solver".')
pagenum(s, 12)

# =====================================================================
# RESULT 1 — polynomial: log-error arrays + merged table
# =====================================================================
s = newslide()
title(s, 'Results — Polynomial: raw model vs. full propagation', 'Patch-level accuracy is near-perfect; propagation accumulates bias')
img(s, FIG / 'error_graph_raw_model.png', 0.5, 1.65, width=4.5, caption='Raw model — log error')
img(s, FIG / 'error_graph_propagation.png', 5.15, 1.65, width=4.5, caption='Full propagation — log error')
# merged table raw / prop by level
tbl = [
    ['Shape', 'level_02', 'level_03', 'level_04'],
    ['HypParab', '7.6e-6 / 6.9e-2', '9.7e-6 / 3.2e-2', '1.1e-5 / 4.1e-2'],
    ['Paraboloid', '1.7e-5 / 4.7e-2', '1.9e-5 / 2.5e-2', '2.1e-5 / 3.7e-2'],
    ['Saddle', '6.9e-6 / 4.8e-2', '8.6e-6 / —', '9.3e-6 / —'],
    ['Mean', '1.1e-5 / 5.4e-2', '1.2e-5 / 2.8e-2', '1.4e-5 / 3.9e-2'],
]
table(s, tbl, 10.0, 1.75, 3.05, 2.6, font_size=9.5,
      col_widths=[0.95, 0.70, 0.70, 0.70])
textbox(s, 'cells = raw / propagated MAE', 10.0, 4.4, 3.05, 0.3, size=8.5, color=MUTE)
textbox(s, 'Headline: propagation is ≈ 3500× worse than the patch-level model.\n'
           'Cause: the reconstructed Gaussian surface is generally below the real one → most of the error is BIAS, '
           'which Fast Marching accumulates with distance.',
        0.6, 5.55, 12.5, 1.1, size=13, color=INK, bold=True)
textbox(s, '[ Placeholder: FPS-source experiment result — to be added ]', 0.6, 6.7, 12.5, 0.3,
        size=11, color=RED, italic=True)
pagenum(s, 13)

# =====================================================================
# RESULT 2 — polynomial heatmaps side by side
# =====================================================================
s = newslide()
title(s, 'Results — Polynomial heatmaps (HyperbolicParaboloid, level_02)')
textbox(s, 'Raw model — GT vs Pred', 0.6, 1.55, 6.0, 0.35, size=14, bold=True, color=INK)
img(s, FIG / 'raw_level_02_light_0_HyperbolicParaboloid.png', 0.5, 1.95, width=6.1)
textbox(s, 'Full propagation — GT vs Pred', 6.9, 1.55, 6.0, 0.35, size=14, bold=True, color=INK)
img(s, FIG / 'propagation_level_02_light_0_HyperbolicParaboloid.png', 6.85, 1.95, width=6.1)
textbox(s, 'Patch-level prediction is visually identical to GT; under full propagation the far field drifts low — the accumulated below-surface bias.',
        0.6, 6.5, 12.5, 0.6, size=12, color=MUTE, align=PP_ALIGN.CENTER)
pagenum(s, 14)

# =====================================================================
# RESULT 3 — the bias problem
# =====================================================================
s = newslide()
title(s, 'The bias problem', 'Why propagation error is dominated by accumulated bias')
bullets(s, [
    'The α-rendered Gaussian surface sits **below** the true surface in most regions',
    'A chord between two below-surface centers is **shorter than the true surface arc** → each local estimate is biased **low** (ε ≈ 2–3%)',
    'Fast Marching reuses biased neighbour distances → the bias **compounds with propagation depth**: pred ≈ GT × (1 − ε)',
    'Empirically the **error is almost entirely bias** (mean under-prediction), not variance',
    '§Proof the model is not at fault:',
    '**GT-oracle test:** feed the same model GT neighbour distances → MAE collapses by **~2000×** (to ~1e-5). The Transformer is accurate; the *input geometry* is biased',
], size=18)
footnote(s, 'Bias is multiplicative & depth-correlated. The fix must address the off-surface geometry, not the network.')
pagenum(s, 15)

# =====================================================================
# RESULT 4 — polynomial SDF statistics (real data)
# =====================================================================
s = newslide()
title(s, 'SDF evidence — Gaussians are off-surface (polynomial, computed)',
      'Signed distance of every Gaussian center to the true analytic surface')
img(s, FIG / 'polynomial_sdf_bias_hist.png', 0.6, 1.65, width=8.4)
sdf_tbl = [
    ['Surface (lvl_02)', 'mean SDF', '% below'],
    ['HypParab', '-0.0035', '74%'],
    ['Saddle', '-0.0044', '81%'],
    ['Paraboloid', '+0.0170', '6%'],
]
table(s, sdf_tbl, 9.3, 2.0, 3.6, 2.0, font_size=12, col_widths=[1.7, 1.0, 0.9])
textbox(s, 'HyperbolicParaboloid & Saddle: ~75–80% of Gaussians lie BELOW the surface → negative chord bias. '
           '(Paraboloid is the exception — mostly above.)\n'
           'Polynomial models have NO SDF input, so they cannot correct this — explaining the propagation bias above. '
           'TOSCA models DO get the SDF feature.',
        0.6, 5.6, 12.5, 1.2, size=12.5, color=INK)
footnote(s, 'Computed from gt_sdf.ply in each polynomial point-cloud folder (iteration_30000), light_0.')
pagenum(s, 16)

# =====================================================================
# RESULT 5 — TOSCA table (real raw-model MAE)
# =====================================================================
s = newslide()
title(s, 'Results — TOSCA (reconstructed meshes, SDF model)', 'Raw-model vs GT — per-shape MAE across 11 shapes')
# two side-by-side blocks to fit 11 shapes + mean
tA = [
    ['Shape', 'MAE (raw)'],
    ['wolf0', '1.67e-02'],
    ['cat0', '1.73e-02'],
    ['dog0', '2.18e-02'],
    ['david0', '2.25e-02'],
    ['michael2', '2.41e-02'],
    ['victoria0', '2.41e-02'],
]
tB = [
    ['Shape', 'MAE (raw)'],
    ['cat2', '2.68e-02'],
    ['centaur0', '2.90e-02'],
    ['centaur5', '3.42e-02'],
    ['horse0', '3.53e-02'],
    ['horse10', '3.69e-02'],
    ['GRAND MEAN', '2.60e-02'],
]
table(s, tA, 0.8, 1.75, 3.7, 3.1, font_size=13, col_widths=[2.0, 1.7])
table(s, tB, 4.8, 1.75, 3.7, 3.1, font_size=13, col_widths=[2.2, 1.7])
textbox(s, 'Headline: raw-model MAE ≈ **2.6 × 10⁻²** (mean) on real organic shapes — same order as the '
           'polynomial propagation error, and the SDF feature keeps it stable across shapes.\n'
           'Best: wolf0 / cat0 (~1.7e-2).  Worst: horse10 / horse0 (~3.6e-2).',
        8.6, 1.9, 4.3, 2.6, size=12.5, color=INK)
textbox(s, 'Config: combined_tosca_subdivide_sdf_ring3 (SDF-aware) on butterfly-3 subdivided, NCC-textured meshes, best sweep per shape.  '
           'Full FM propagation on TOSCA: still to run.',
        0.8, 5.2, 12.2, 0.8, size=11.5, color=MUTE)
pagenum(s)

# =====================================================================
# RESULT 6 — TOSCA heatmaps (real: 4 shapes, Pred | GT, shared colorbar)
# =====================================================================
s = newslide()
title(s, 'Results — TOSCA heatmaps', 'Predicted (left) vs Ground Truth (right) — shared colour scale')
img(s, FIG / 'bg' / 'tosca_heatmaps_4shapes.png', 4.15, 1.6, height=5.3)
textbox(s, 'GS-rendered geodesic distance from one source. Prediction is visually indistinguishable from GT — '
           'the raw model is accurate on real shapes; the SDF input absorbs the off-surface bias.',
        0.7, 6.95, 12.0, 0.5, size=11.5, color=MUTE, align=PP_ALIGN.CENTER)
pagenum(s)

# =====================================================================
# CONCLUSION 1 — what works
# =====================================================================
s = newslide()
title(s, 'Conclusions (1/3) — What works')
bullets(s, [
    'A **Transformer local solver** predicts patch geodesics with **near-perfect accuracy** (polynomial MAE ≈ 1.2e-5)',
    'Successfully **transfers the learned-solver paradigm from meshes to Gaussian Splats** — no mesh needed at inference',
    'A full **GT pipeline** for splats: refined/remeshed surfaces, MMP ground truth, per-Gaussian SDF',
    'Works across **synthetic polynomial** surfaces and **real TOSCA** organic shapes',
], size=19)
pagenum(s, 19)

# =====================================================================
# CONCLUSION 2 — open problem
# =====================================================================
s = newslide()
title(s, 'Conclusions (2/3) — The open problem')
bullets(s, [
    'The Transformer is accurate — **but only when the input geometry is faithful**',
    'When the **reconstructed Gaussian surface is biased** against the GT surface (centers below the true surface), patch chords are biased low',
    'Inside Fast Marching this bias **accumulates**, so full propagation is far worse than the patch model (≈ 3500× on polynomials)',
    'Confirmed by the **GT-oracle** result: clean context → ~2000× lower error. The bottleneck is the **off-surface geometry**, not the network',
], size=19)
pagenum(s, 20)

# =====================================================================
# CONCLUSION 3 — next steps
# =====================================================================
s = newslide()
title(s, 'Conclusions (3/3) — Next steps')
bullets(s, [
    'Give the model the **SDF feature** so it can sense and correct off-surface drift — already in the TOSCA SDF model; bring it to the polynomial models',
    'Complete the **TOSCA evaluation** (raw + propagation) across all shapes',
    'Run the **FPS-source experiment** to test whether better source placement reduces accumulated bias',
    '§One-line takeaway:',
    'The Transformer solves local geodesics accurately; closing the gap is about **feeding it faithful surface geometry (SDF)**, not changing the network',
], size=19)
pagenum(s, 21)

# =====================================================================
# Q&A
# =====================================================================
s = newslide()
textbox(s, 'Thank you — Questions?', 0.8, 3.0, 11.7, 1.2, size=44, color=INK, bold=True, align=PP_ALIGN.CENTER)
ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(5.2), Inches(4.3), Inches(2.9), Pt(2.5))
ln.fill.solid(); ln.fill.fore_color.rgb = ACCENT; ln.line.fill.background(); ln.shadow.inherit=False
textbox(s, 'Rotem Shezaf  ·  Geodesic Distance Prediction on Gaussian Splats',
        0.8, 4.6, 11.7, 0.5, size=14, color=MUTE, align=PP_ALIGN.CENTER)

prs.save(OUT)
print(f'wrote {OUT}  ({OUT.stat().st_size/1024:.0f} KB, {len(slides)} slides)')
