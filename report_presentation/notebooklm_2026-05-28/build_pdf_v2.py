#!/usr/bin/env python3
"""Render the same 22-slide deck to a real PDF using matplotlib (no LibreOffice).

This mirrors build_pptx_v2.py content. Layout is matplotlib-native (not a
pixel copy of the PPTX) but carries identical text, tables and embedded images.
"""
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg

BASE = Path('/home/rotem.shezaf/RaDe-GS/report_presentation/notebooklm_2026-05-28')
FIG  = BASE / 'figures'
ARCH = Path('/home/rotem.shezaf/RaDe-GS/models/GaussianPatchTransformer_architecture.png')
OUT  = BASE / 'presentation.pdf'

INK = '#1F2A37'; ACCENT = '#2563EB'; MUTE = '#6B7280'; RED = '#C0392B'
W, H = 13.333, 7.5

def strip_md(t):
    return t.replace('**', '').lstrip('§')

_pageno = [1]  # title is slide 1 (unnumbered); content slides auto-increment

def new_page(pdf, title=None, sub=None, page=None):
    fig = plt.figure(figsize=(W, H), dpi=120)
    fig.patch.set_facecolor('white')
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    if title:
        ax.text(0.6, H-0.62, title, fontsize=21, fontweight='bold', color=INK, va='top')
        if sub:
            ax.text(0.6, H-1.02, sub, fontsize=12, color=ACCENT, va='top')
        ax.plot([0.6, W-0.6], [H-1.18, H-1.18], color=ACCENT, lw=2.2)
    if page is not None:  # auto page number (the passed value is ignored)
        _pageno[0] += 1
        ax.text(W-0.5, 0.28, str(_pageno[0]), fontsize=8, color=MUTE, ha='right')
    return fig, ax

def add_bullets(ax, items, top=H-1.6, left=0.8, size=13, line=0.46):
    y = top
    for it in items:
        lvl = 0; txt = it
        if isinstance(it, tuple): txt, lvl = it
        is_hdr = txt.startswith('§')
        txt = strip_md(txt)
        x = left + lvl*0.5
        if is_hdr:
            ax.text(x, y, txt, fontsize=size, fontweight='bold', color=ACCENT, va='top')
        else:
            marker = '•' if lvl == 0 else '–'
            col = INK if lvl == 0 else MUTE
            ax.text(x, y, f'{marker}  {txt}', fontsize=size-lvl, color=col, va='top', wrap=True)
        # crude wrap accounting: long lines take ~2 rows
        rows = 1 + int(len(txt) / 95)
        y -= line * rows
    return y

def add_image(ax, fig, path, left, bottom, width, height, caption=None, placeholder=None):
    path = str(path)
    if os.path.exists(path):
        im = mpimg.imread(path)
        iax = fig.add_axes([left/W, bottom/H, width/W, height/H]); iax.axis('off')
        iax.imshow(im)
    else:
        ax.add_patch(plt.Rectangle((left, bottom), width, height, fill=True,
                                   facecolor='#F3F4F6', edgecolor='#E5E7EB'))
        ax.text(left+width/2, bottom+height/2, placeholder or f'[{Path(path).name}]',
                fontsize=10, color=MUTE, ha='center', va='center')
    if caption:
        ax.text(left+width/2, bottom-0.18, caption, fontsize=9, color=MUTE, ha='center', va='top')

def add_table(ax, data, left, top, colw, rowh=0.42, fs=10):
    y = top
    for ri, row in enumerate(data):
        x = left
        for ci, val in enumerate(row):
            if ri == 0:
                ax.add_patch(plt.Rectangle((x, y-rowh), colw[ci], rowh, facecolor=ACCENT, edgecolor='white'))
                ax.text(x+colw[ci]/2, y-rowh/2, str(val), fontsize=fs, color='white',
                        ha='center', va='center', fontweight='bold')
            else:
                bg = '#F7F9FC' if ri % 2 == 0 else 'white'
                ax.add_patch(plt.Rectangle((x, y-rowh), colw[ci], rowh, facecolor=bg, edgecolor='#E5E7EB'))
                ax.text(x+colw[ci]/2, y-rowh/2, str(val), fontsize=fs, color=INK,
                        ha='center' if ci else 'left', va='center')
            x += colw[ci]
        y -= rowh
    return y

def footnote(ax, text):
    ax.text(0.6, 0.32, text, fontsize=8, color=MUTE, style='italic', va='bottom')


with PdfPages(OUT) as pdf:
    # 1 TITLE
    fig, ax = new_page(pdf)
    ax.text(W/2, 4.9, 'Geodesic Distance Prediction on Gaussian Splats',
            fontsize=30, fontweight='bold', color=INK, ha='center')
    ax.plot([W/2-2.1, W/2+2.1], [4.35, 4.35], color=ACCENT, lw=2.5)
    ax.text(W/2, 3.95, 'A learned local solver for fast, accurate geodesics on 3D Gaussian Splats',
            fontsize=14, color=ACCENT, ha='center')
    ax.text(W/2, 2.7, 'Rotem Shezaf', fontsize=16, fontweight='bold', color=INK, ha='center')
    ax.text(W/2, 2.2, 'Project status presentation  ·  2026-05-28', fontsize=12, color=MUTE, ha='center')
    pdf.savefig(fig); plt.close(fig)

    BG = FIG / 'bg'

    # 2 BG classic geodesics
    fig, ax = new_page(pdf, 'Background — Geodesic distance on surfaces', 'Classical methods: exact vs. fast', 2)
    add_bullets(ax, [
        'A geodesic is the shortest path between two points along a surface',
        'MMP / VTP (exact): the distance wavefront is propagated face-by-face across the mesh —',
        ('each edge carries "windows" (intervals of exact distance) pushed into neighbouring triangles', 1),
        ('exact on the polyhedron, but O(n² log n) worst case', 1),
        'Fast Marching (FMM): Eikonal |∇u|=1, upwind monotone front — O(n log n), only first-order',
        'Both are mesh-only: they need an explicit, clean triangle mesh',
    ], top=H-1.55, size=12.5, line=0.42)
    add_image(ax, fig, BG / 'geodesic_wavefronts.png', 2.5, 1.15, 8.3, 1.27,
              caption='Geodesic distance level-sets (wavefronts) on surfaces')
    footnote(ax, 'Mitchell, Mount & Papadimitriou (1987) MMP  ·  Sethian (1996) Fast Marching Method')
    pdf.savefig(fig); plt.close(fig)

    # 3 BG deep solver
    fig, ax = new_page(pdf, 'Background — A deep, accurate geodesic solver', 'A learned local solver replaces the polyhedral update', 3)
    add_bullets(ax, [
        'Huberman, Bracha & Kimmel: a neural network is the local solver inside Fast Marching —',
        ('it replaces the classical triangle (polyhedral) distance update with a learned, higher-order one', 1),
        'Coarse-to-fine bootstrapping: GT distances on a finely-sampled mesh train the network to a third-order update',
        '§My contribution — two innovations:',
        ('(1) the local solver is a Transformer', 1),
        ('(2) transfer it from meshes → 3D Gaussian Splats (no mesh at inference)', 1),
    ], top=H-1.55, size=12.5, line=0.42)
    add_image(ax, fig, BG / 'bootstrapping.png', 2.4, 0.75, 8.5, 2.38,
              caption='Bootstrapping: smooth surface → fine sampling → 2nd-order MMP mesh → learned NN update on geodesic level-sets')
    footnote(ax, 'Huberman, Bracha & Kimmel — Deep Accurate Solver for the Geodesic Problem (SSVM 2023; arXiv:2602.22275)')
    pdf.savefig(fig); plt.close(fig)

    # 4 BG gaussian splatting
    fig, ax = new_page(pdf, 'Background — 3D Gaussian Splatting', 'A photo-realistic, mesh-free scene representation', 4)
    add_bullets(ax, [
        'A scene is a cloud of anisotropic 3D Gaussians (position, covariance, opacity, colour)',
        'Volume rendering: each pixel is a front-to-back α-composite of the Gaussians along the ray',
        ('C = Σᵢ cᵢ αᵢ ∏ⱼ<ᵢ (1−αⱼ)', 1),
        'Differentiable rasterization → fast training, real-time rendering',
        'The surface is implicit — no triangle mesh to run a classical geodesic solver on',
    ], top=H-1.55, left=0.7, size=12.5, line=0.46)
    add_image(ax, fig, BG / 'volume_rendering.png', 7.7, 1.7, 5.2, 2.9)
    footnote(ax, 'Kerbl, Kopanas, Leimkühler & Drettakis (2023) — 3D Gaussian Splatting')
    pdf.savefig(fig); plt.close(fig)

    # 5 BG GS geometry 1/2 — RaDe-GS
    fig, ax = new_page(pdf, 'Background — Gaussian Splats & geometry (1/2): RaDe-GS', 'Getting clean geometry out of splats', 5)
    add_bullets(ax, [
        'Vanilla 3DGS optimises appearance, not geometry — centers drift off-surface (floaters, fuzzy depth)',
        'RaDe-GS (our base): rasterization-aware depth + depth-consistency & normal-consistency losses',
        ('→ much flatter, cleaner surfaces, without losing 3DGS speed', 1),
        'Regularization lineage from PGSR (multi-view + planar priors)',
    ], top=H-1.55, left=0.7, size=12.5, line=0.5)
    add_image(ax, fig, BG / 'depth_normal.png', 7.7, 1.8, 5.2, 2.8)
    footnote(ax, 'Zhang et al. (2024) RaDe-GS  ·  depth/normal regularization per PGSR (Chen et al. 2024)')
    pdf.savefig(fig); plt.close(fig)

    # 6 BG GS geometry 2/2 — marching tetrahedra + opacity field
    fig, ax = new_page(pdf, 'Background — Gaussian Splats & geometry (2/2): surface extraction', 'Marching tetrahedra on an opacity field', 6)
    add_bullets(ax, [
        'GOF (Gaussian Opacity Fields): define an opacity field over space; the surface is its level-set (α = τ)',
        'Marching Tetrahedra: tessellate space into tetrahedra, extract the opacity level-set as a triangle mesh',
        ('RaDe-GS uses this for mesh extraction', 1),
        'Yields an explicit mesh and a per-Gaussian signed distance (SDF) to the surface',
        ('but extraction still adds holes / slivers — the splat surface is only approximate', 1),
    ], top=H-1.55, left=0.7, size=12.5, line=0.46)
    add_image(ax, fig, BG / 'marching_tet_opacity.png', 7.7, 1.7, 5.2, 2.9)
    footnote(ax, 'Yu, Sattler & Geiger (2024) — Gaussian Opacity Fields  ·  Marching Tetrahedra mesh extraction')
    pdf.savefig(fig); plt.close(fig)

    # 7 BG shapesplat
    fig, ax = new_page(pdf, 'Background — Learning directly from Gaussian parameters (ShapeSplat)',
                       'The precedent for a network that reads splat parameters', 7)
    add_bullets(ax, [
        'ShapeSplat: trains a model directly on Gaussian-splat parameters (Gaussian-MAE pretext task)',
        'Shows splat parameters are a learnable representation — not just a rendering trick',
        'Inspiration: feed a network the local neighbourhood of Gaussians to reason about geometry',
        '§Our thesis:',
        ('Realise the learned local geodesic solver as a Transformer over local Gaussian patches — geodesics on splats, no mesh', 1),
    ])
    footnote(ax, 'Ma et al. (2024) — ShapeSplat & Gaussian-MAE')
    pdf.savefig(fig); plt.close(fig)

    # 7 motivation
    fig, ax = new_page(pdf, 'Why is this geometrically challenging on Gaussian Splats?', None, 7)
    add_bullets(ax, [
        'No mesh: classical MMP/FMM have nothing to march over',
        'Gaussians sit off the true surface: the α-rendered surface is systematically below the real one',
        ('A chord between two below-surface centers under-estimates the true surface arc', 1),
        'Uneven sampling: Gaussian density varies wildly — neighbourhoods are not uniform',
        'No scale cue: from positions alone the model cannot tell how far off-surface it is (without an SDF)',
        '§The two core challenges: below-surface bias and uneven spacing',
    ])
    pdf.savefig(fig); plt.close(fig)

    # 8 pipeline image
    fig, ax = new_page(pdf, 'Method — End-to-end pipeline', None, 8)
    add_image(ax, fig, FIG / 'v4_image1.png', 2.0, 1.6, 9.3, 4.4)
    ax.text(W/2, 1.2, 'Render → train RaDe-GS (+SDF) → GT geodesic on refined mesh → 3-ring patches → '
            'Transformer → Fast-Marching with the Transformer as local solver',
            fontsize=10.5, color=MUTE, ha='center', va='top', wrap=True)
    pdf.savefig(fig); plt.close(fig)

    # 9 patch creation
    fig, ax = new_page(pdf, 'Method — Patch creation', 'What the Transformer sees for each target Gaussian', 9)
    add_bullets(ax, [
        '3-ring KNN: Ring-1 = K nearest (K=32) → Ring-2 = KNN of Ring-1 → Ring-3 = KNN of Ring-2',
        'Deduplicated, capped at ≤128 neighbours; features: xyz, geodesic, visited-mask (+ optional SDF)',
        'Transforms: canonical rotation; we also drop part of the neighbours during training (context dropout)',
        'Normalization (key): each patch divided by its max distance → local-scale invariant',
        ('(a geodesic shift + per-patch spatial scaling are also applied — identical train & inference)', 1),
    ])
    footnote(ax, 'Same normalization applied at training and inference.')
    pdf.savefig(fig); plt.close(fig)

    # 10 GT geodesic + SDF
    fig, ax = new_page(pdf, 'Method — Ground-truth geodesics & per-Gaussian SDF', None, 10)
    add_bullets(ax, [
        'GT geodesics computed with MMP on a clean, fine mesh — the grained-through mesh, not raw splats',
        'Polynomial track: mesh from the analytic surface; mesh refinement densifies around Gaussians (see report)',
        'TOSCA track: reconstructed mesh from splats, then isotropic remeshing + refinement for MMP',
        'Per-Gaussian SDF: signed distance of each center to the surface — in the spirit of GOF geometry',
        ('Explicit off-surface cue — available for TOSCA; polynomial models have no SDF', 1),
    ])
    footnote(ax, 'GT geodesic: MMP/VTP on the refined mesh. SDF connects to GOF (Yu et al. 2024).')
    pdf.savefig(fig); plt.close(fig)

    # 11 architecture + challenges
    fig, ax = new_page(pdf, 'Method — Gaussian Patch Transformer: architecture & challenges', None, 11)
    add_image(ax, fig, ARCH, 0.5, 1.2, 5.6, 5.2)
    add_bullets(ax, [
        '§Architecture',
        'Transformer over patch tokens',
        'Monotonicity attention mask (geo>target masked)',
        'Masked max+mean pooling',
        'Loss: MSE + Huber',
        '§Two core challenges',
        'Bias: Gaussians lie below the surface',
        'Uneven spacing of Gaussians',
        'GT-oracle: clean context → ~2000× lower MAE → architecture sound; bias is a data problem',
    ], top=H-1.6, left=6.5, size=12, line=0.44)
    footnote(ax, 'Production model: MSE + Huber. GT-oracle: GT neighbour distances drop MAE ~2000×.')
    pdf.savefig(fig); plt.close(fig)

    # 12 propagator
    fig, ax = new_page(pdf, 'Method — Fast-Marching propagation (the propagator)', None, 12)
    add_bullets(ax, [
        'Global distances via Fast Marching, but the per-step local solver is the Transformer',
        'A monotone wavefront expands from the source; each popped point solved from visited neighbours',
        'KNN is asymmetric (B∈KNN(A) ⇏ A∈KNN(B)) → propagator keeps a reverse-neighbour map',
        'Batched wavefront updates for GPU efficiency',
        '§The catch:',
        'The α-rendered surface is genuinely below the true one → neighbour chords under-estimate arcs, '
        'and Fast Marching accumulates that error step after step',
    ])
    footnote(ax, 'Key idea: Transformer as the FM local solver (queue/batching are implementation detail).')
    pdf.savefig(fig); plt.close(fig)

    # 13 poly results
    fig, ax = new_page(pdf, 'Results — Polynomial: raw model vs. full propagation',
                       'Patch-level accuracy near-perfect; propagation accumulates bias', 13)
    add_image(ax, fig, FIG / 'error_graph_raw_model.png', 0.6, 3.5, 4.3, 2.7, caption='Raw model — log error')
    add_image(ax, fig, FIG / 'error_graph_propagation.png', 5.1, 3.5, 4.3, 2.7, caption='Propagation — log error')
    add_table(ax, [
        ['Shape', 'lvl02', 'lvl03', 'lvl04'],
        ['HypParab', '7.6e-6/6.9e-2', '9.7e-6/3.2e-2', '1.1e-5/4.1e-2'],
        ['Parab', '1.7e-5/4.7e-2', '1.9e-5/2.5e-2', '2.1e-5/3.7e-2'],
        ['Saddle', '6.9e-6/4.8e-2', '8.6e-6/—', '9.3e-6/—'],
        ['Mean', '1.1e-5/5.4e-2', '1.2e-5/2.8e-2', '1.4e-5/3.9e-2'],
    ], 9.45, H-1.7, [0.95, 0.93, 0.93, 0.93], rowh=0.4, fs=7)
    ax.text(9.45, H-3.85, 'cells = raw / propagated MAE', fontsize=7.5, color=MUTE)
    ax.text(0.6, 1.7, 'Headline: propagation ≈ 3500× worse than the patch model.', fontsize=12.5, fontweight='bold', color=INK)
    ax.text(0.6, 1.3, 'The reconstructed Gaussian surface is generally below the real one → most error is BIAS, '
            'accumulated by Fast Marching.', fontsize=11, color=INK, wrap=True)
    ax.text(0.6, 0.8, '[ Placeholder: FPS-source experiment result — to be added ]', fontsize=10, color=RED, style='italic')
    pdf.savefig(fig); plt.close(fig)

    # 14 poly heatmaps
    fig, ax = new_page(pdf, 'Results — Polynomial heatmaps (HyperbolicParaboloid, level_02)', None, 14)
    ax.text(0.6, H-1.5, 'Raw model — GT vs Pred', fontsize=13, fontweight='bold', color=INK, va='top')
    add_image(ax, fig, FIG / 'raw_level_02_light_0_HyperbolicParaboloid.png', 0.6, 1.5, 5.9, 4.0)
    ax.text(6.9, H-1.5, 'Full propagation — GT vs Pred', fontsize=13, fontweight='bold', color=INK, va='top')
    add_image(ax, fig, FIG / 'propagation_level_02_light_0_HyperbolicParaboloid.png', 6.9, 1.5, 5.9, 4.0)
    ax.text(W/2, 1.1, 'Patch prediction matches GT; under full propagation the far field drifts low — accumulated below-surface bias.',
            fontsize=10.5, color=MUTE, ha='center')
    pdf.savefig(fig); plt.close(fig)

    # 15 bias problem
    fig, ax = new_page(pdf, 'The bias problem', 'Why propagation error is dominated by accumulated bias', 15)
    add_bullets(ax, [
        'The α-rendered Gaussian surface sits below the true surface in most regions',
        'A chord between two below-surface centers is shorter than the true arc → each estimate biased low (ε≈2–3%)',
        'Fast Marching reuses biased neighbour distances → bias compounds with depth: pred ≈ GT × (1−ε)',
        'Empirically the error is almost entirely bias (mean under-prediction), not variance',
        '§Proof the model is not at fault:',
        'GT-oracle test: feed GT neighbour distances → MAE collapses ~2000× (to ~1e-5)',
    ])
    footnote(ax, 'Bias is multiplicative & depth-correlated. The fix targets the off-surface geometry, not the network.')
    pdf.savefig(fig); plt.close(fig)

    # 16 SDF evidence
    fig, ax = new_page(pdf, 'SDF evidence — Gaussians are off-surface (polynomial, computed)',
                       'Signed distance of every Gaussian center to the true analytic surface', 16)
    add_image(ax, fig, FIG / 'polynomial_sdf_bias_hist.png', 0.6, 2.7, 8.2, 3.4)
    add_table(ax, [
        ['Surface (lvl02)', 'mean SDF', '% below'],
        ['HypParab', '-0.0035', '74%'],
        ['Saddle', '-0.0044', '81%'],
        ['Paraboloid', '+0.0170', '6%'],
    ], 9.2, H-1.8, [1.7, 1.0, 0.9], rowh=0.45, fs=10)
    ax.text(0.6, 2.2, 'HypParab & Saddle: ~75–80% of Gaussians lie BELOW the surface → negative chord bias.',
            fontsize=11.5, color=INK)
    ax.text(0.6, 1.8, 'Polynomial models have NO SDF input, so they cannot correct it — explaining the bias.',
            fontsize=11.5, color=INK)
    ax.text(0.6, 1.4, 'TOSCA models DO receive the SDF feature.', fontsize=11.5, fontweight='bold', color=ACCENT)
    footnote(ax, 'Computed from gt_sdf.ply in each polynomial point-cloud folder (iteration_30000), light_0.')
    pdf.savefig(fig); plt.close(fig)

    # 17 TOSCA table (real raw-model MAE)
    fig, ax = new_page(pdf, 'Results — TOSCA (reconstructed meshes, SDF model)', 'Raw-model vs GT — per-shape MAE across 11 shapes', 17)
    add_table(ax, [
        ['Shape', 'MAE (raw)'],
        ['wolf0', '1.67e-02'], ['cat0', '1.73e-02'], ['dog0', '2.18e-02'],
        ['david0', '2.25e-02'], ['michael2', '2.41e-02'], ['victoria0', '2.41e-02'],
    ], 0.8, H-1.65, [2.0, 1.7], rowh=0.42, fs=11)
    add_table(ax, [
        ['Shape', 'MAE (raw)'],
        ['cat2', '2.68e-02'], ['centaur0', '2.90e-02'], ['centaur5', '3.42e-02'],
        ['horse0', '3.53e-02'], ['horse10', '3.69e-02'], ['GRAND MEAN', '2.60e-02'],
    ], 4.7, H-1.65, [2.2, 1.7], rowh=0.42, fs=11)
    ax.text(8.5, H-1.9, 'Headline: raw-model MAE ≈ 2.6e-02 (mean) on real\norganic shapes — same order as the polynomial\npropagation error; the SDF feature keeps it stable.\n\nBest: wolf0 / cat0 (~1.7e-2)\nWorst: horse10 / horse0 (~3.6e-2)',
            fontsize=11, color=INK, va='top')
    ax.text(0.8, 1.5, 'Config: combined_tosca_subdivide_sdf_ring3 (SDF-aware) on butterfly-3 subdivided, NCC-textured meshes.  Full FM propagation on TOSCA: still to run.',
            fontsize=10, color=MUTE)
    pdf.savefig(fig); plt.close(fig)

    # 18 TOSCA heatmaps (real composite: Pred | GT, shared colorbar)
    fig, ax = new_page(pdf, 'Results — TOSCA heatmaps', 'Predicted (left) vs Ground Truth (right) — shared colour scale', 18)
    add_image(ax, fig, FIG / 'bg' / 'tosca_heatmaps_4shapes.png', 4.3, 1.35, 4.73, 5.0)
    ax.text(W/2, 1.0, 'Prediction is visually indistinguishable from GT — the SDF input absorbs the off-surface bias.',
            fontsize=10.5, color=MUTE, ha='center')
    pdf.savefig(fig); plt.close(fig)

    # 19-21 conclusions
    fig, ax = new_page(pdf, 'Conclusions (1/3) — What works', None, 19)
    add_bullets(ax, [
        'A Transformer local solver predicts patch geodesics with near-perfect accuracy (polynomial MAE ≈ 1.2e-5)',
        'Transfers the learned-solver paradigm from meshes to Gaussian Splats — no mesh at inference',
        'A full GT pipeline for splats: refined/remeshed surfaces, MMP ground truth, per-Gaussian SDF',
        'Works across synthetic polynomial surfaces and real TOSCA organic shapes',
    ], size=14, line=0.55)
    pdf.savefig(fig); plt.close(fig)

    fig, ax = new_page(pdf, 'Conclusions (2/3) — The open problem', None, 20)
    add_bullets(ax, [
        'The Transformer is accurate — but only when the input geometry is faithful',
        'When the reconstructed Gaussian surface is biased vs GT (centers below surface), patch chords are biased low',
        'Inside Fast Marching this bias accumulates → propagation far worse than the patch model (≈3500× on polynomials)',
        'Confirmed by GT-oracle: clean context → ~2000× lower error. Bottleneck = off-surface geometry, not the network',
    ], size=14, line=0.55)
    pdf.savefig(fig); plt.close(fig)

    fig, ax = new_page(pdf, 'Conclusions (3/3) — Next steps', None, 21)
    add_bullets(ax, [
        'Give the model the SDF feature to sense & correct off-surface drift — in TOSCA already; bring to polynomial',
        'Complete the TOSCA evaluation (raw + propagation) across all shapes',
        'Run the FPS-source experiment to test whether better source placement reduces accumulated bias',
        '§One-line takeaway:',
        'The Transformer solves local geodesics accurately; closing the gap is about feeding it faithful surface geometry (SDF)',
    ], size=14, line=0.55)
    pdf.savefig(fig); plt.close(fig)

    # 22 Q&A
    fig, ax = new_page(pdf)
    ax.text(W/2, 4.3, 'Thank you — Questions?', fontsize=34, fontweight='bold', color=INK, ha='center')
    ax.plot([W/2-1.5, W/2+1.5], [3.7, 3.7], color=ACCENT, lw=2.5)
    ax.text(W/2, 3.3, 'Rotem Shezaf  ·  Geodesic Distance Prediction on Gaussian Splats',
            fontsize=13, color=MUTE, ha='center')
    pdf.savefig(fig); plt.close(fig)

print(f'wrote {OUT} ({OUT.stat().st_size/1024:.0f} KB)')
