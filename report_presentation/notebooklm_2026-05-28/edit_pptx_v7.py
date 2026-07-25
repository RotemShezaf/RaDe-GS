#!/usr/bin/env python3
"""Seventh-version presentation: copy presentation_updated.pptx -> presentation_v7.pptx.

Changes (per the 2026-07-13 question rounds):
  1. Title slide: two-track subtitle + 'Seventh version - 2026-07-13'.
  2. DELETE v6 slide 30 ('Next direction - the Transformer directly on meshes') -
     superseded by the executed mesh block.
  3. Insert 9 mesh-track slides after slide 29 ('Solving the jump problem').
  4. Refresh all three Conclusions slides (mesh headline, open problems, next steps).
  5. Renumber every numeric slide-number textbox sequentially.
Slide style is duplicated from the styled slide 28 template, as in edit_pptx_v6.py.
"""
import copy
import shutil
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.util import Pt, Inches
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE_TYPE

BASE = Path("/home/rotem.shezaf/RaDe-GS/report_presentation/notebooklm_2026-05-28")
SRC = BASE / "presentation_updated.pptx"
OUT = BASE / "presentation_v7.pptx"
FIG = BASE / "figures/seventh_version"

DARK = RGBColor(0x1F, 0x2A, 0x37)
BLUE = RGBColor(0x25, 0x63, 0xEB)
GRAY = RGBColor(0x6B, 0x72, 0x80)

TEMPLATE = 27  # 0-based index of the styled slide 28
DELETE_IDX = 29  # v6 'Next direction - Transformer on meshes'
R_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def style_run(r, size, color, bold=False):
    r.font.size = Pt(size); r.font.color.rgb = color; r.font.bold = bold; r.font.name = "Calibri"


def duplicate_slide(prs, idx):
    src = prs.slides[idx]
    new = prs.slides.add_slide(src.slide_layout)
    for shp in list(new.shapes):
        shp._element.getparent().remove(shp._element)
    for shp in src.shapes:
        new.shapes._spTree.append(copy.deepcopy(shp._element))
    # drop pictures inherited from the template slide (its figure is content, not chrome)
    for shp in list(new.shapes):
        if shp.shape_type == MSO_SHAPE_TYPE.PICTURE:
            shp._element.getparent().remove(shp._element)
    # blank the inherited footer text (TextBox 4) — add_footer() writes the new one
    tb4 = shape_by_name(new, "TextBox 4")
    if tb4 is not None and tb4.has_text_frame:
        for p in tb4.text_frame.paragraphs:
            for r in p.runs:
                r.text = ""
    return new


def shape_by_name(slide, name):
    for s in slide.shapes:
        if s.name == name:
            return s
    return None


def set_text(shape, text, size=None, color=None, bold=None):
    tf = shape.text_frame
    p0 = tf.paragraphs[0]
    if p0.runs:
        p0.runs[0].text = text
        for r in p0.runs[1:]:
            r.text = ""
        r0 = p0.runs[0]
    else:
        r0 = p0.add_run(); r0.text = text
    if size is not None:
        r0.font.size = Pt(size)
    if color is not None:
        r0.font.color.rgb = color
    if bold is not None:
        r0.font.bold = bold
    # wipe extra paragraphs
    for p in tf.paragraphs[1:]:
        for r in p.runs:
            r.text = ""


def set_title(slide, title, subtitle):
    tb = shape_by_name(slide, "TextBox 1")
    set_text(tb, title)
    sp = tb.text_frame.add_paragraph()
    r = sp.add_run(); r.text = subtitle; style_run(r, 14, BLUE)


def set_body(slide, bullets, size=18, width_in=12.0, left_in=None, top_in=None):
    tb = shape_by_name(slide, "TextBox 3")
    tb.width = Inches(width_in)
    if left_in is not None:
        tb.left = Inches(left_in)
    if top_in is not None:
        tb.top = Inches(top_in)
    tf = tb.text_frame
    tf.clear(); tf.word_wrap = True
    for i, b in enumerate(bullets):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run = para.add_run(); run.text = "•  " + b
        style_run(run, size, DARK)
        para.space_after = Pt(7)


def add_footer(slide, text):
    tb = slide.shapes.add_textbox(Inches(0.60), Inches(7.00), Inches(12.10), Inches(0.40))
    r = tb.text_frame.paragraphs[0].add_run(); r.text = text; style_run(r, 9, GRAY)


def add_pic(slide, path, left, top, width):
    w_px, h_px = Image.open(path).size
    slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(width))
    return width * h_px / w_px  # height in inches


def add_caption(slide, text, left, top, width):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(0.32))
    r = tb.text_frame.paragraphs[0].add_run(); r.text = text; style_run(r, 11, GRAY)


def main():
    shutil.copy2(SRC, OUT)
    prs = Presentation(OUT)
    n0 = len(prs.slides)
    assert n0 == 34, f"expected 34 slides, got {n0}"

    # ---- 1: title slide ----
    s1 = prs.slides[0]
    set_text(shape_by_name(s1, "TextBox 3"),
             "A learned local solver for fast, accurate geodesics — on 3D Gaussian Splats and directly on meshes")
    set_text(shape_by_name(s1, "TextBox 5"),
             "Project status presentation  ·  Seventh version  ·  2026-07-13")

    new_slides = []

    # ---- N1: mesh-track overview ----
    s = duplicate_slide(prs, TEMPLATE)
    set_title(s, "Mesh-vertex track — overview",
              "The Transformer local solver on mesh vertices: the splat failure modes vanish by construction")
    set_body(s, [
        "Same Transformer + Fast Marching, applied directly to MESH VERTICES with xyz-only features (no splats, no rendering)",
        "Vertices lie ON the surface → no off-surface chord bias",
        "Neighbourhoods from mesh topology (ring-k = k-hop BFS) → no Euclidean-KNN jumps",
        "Purpose-built benchmark: 82 TOSCA shapes × 7 nested resolution levels (217,600 → 3,400 vertices, exact ×2 steps)",
        "Head-to-head vs classical solvers on the SAME meshes and sources: exact VTP, FMM, Heat Method",
        "Drastic improvement came from the new GEODESIC positional encoding + geodesic neighbour ordering",
    ], size=17, width_in=12.0)
    add_footer(s, "The cleanest controlled test of the learned local solver itself.")
    new_slides.append(s)

    # ---- N2: dataset ----
    s = duplicate_slide(prs, TEMPLATE)
    set_title(s, "Mesh benchmark — smooth butterfly L0 + decimation ladder",
              "One smooth reference surface per shape; every level lives exactly on it")
    set_body(s, [
        "Level 0 = modified butterfly subdivision (tension ω=0.4, C²-smooth variant — Jeong, Yang & Yoon 2024) → ~1–3.5M-vertex reference surface",
        "Levels 1–7 by curvature-aware QEM decimation, CASCADED level-to-level (gentle ×2 steps) — vertices are exact L0 subsets, always on-surface",
        "Obtuse/degenerate triangles impair FMM-type schemes → cascade + cleanup keeps slivers ≤ 0.7% (mean 0.12%), 0 shortcut edges",
        "Ground truth: exact VTP on L0 (64 FPS sources, pinned at every level) + barycentric transfer to coarser levels",
        "82 shapes / 10 animal families; vertex counts 217,600 → 3,400 enable clean log-log convergence analysis",
    ], size=16, width_in=12.0)
    add_footer(s, "Clean meshes by construction: curvature-aware decimation + isotropic remeshing at the reference level.")
    new_slides.append(s)

    # ---- N3: method (geodesic PE) ----
    s = duplicate_slide(prs, TEMPLATE)
    set_title(s, "Method — ring-4 patches with geodesic ordering + geodesic PE",
              "Every quantity the solver consumes is geodesic, not Euclidean")
    set_body(s, [
        "Patch = topological ring-4 neighbourhood (4-hop BFS), capped at 80 neighbours; features are xyz only",
        "A localized C++ Fast-Marching solver computes each neighbour's GEODESIC-FROM-CENTER distance (early-terminates at ring-6; ~3.6 s for 217k vertices; matches full FMM exactly)",
        "Neighbours are SORTED by geodesic-from-center; over-cap neighbours are CULLED by it",
        "Positional encoding = function of the neighbour's on-surface distance (pos_encoding_type: geodesic_center) — replaces the Euclidean rank index",
        "PE/sort only — the geodesic-from-center value is ZEROED before the encoder, never a learned feature",
        "Three distances coexist: geodesic-from-source (the label), Euclidean-from-center (legacy sort), geodesic-from-center (new)",
        "Identical at training and FM inference; 4 FPS sources at inference",
    ], size=15, width_in=12.0)
    add_footer(s, "Architecture unchanged: 4-layer / 128-dim transformer, monotonicity mask, masked-max pooling.")
    new_slides.append(s)

    # ---- N4: convergence graph ----
    s = duplicate_slide(prs, TEMPLATE)
    set_title(s, "Results — convergence vs mesh resolution",
              "More accurate than FMM and Heat at every level; approaching exact VTP")
    set_body(s, [
        "Log-log MAE vs mean edge length h, all 82 shapes, full 4-source FM propagation",
        "Ours converges with slope ≈ 1.4 — about 2× FMM's measured slope (≈ 0.7), still BELOW the O(h³) target",
        "VTP (exact) slope ≈ 1.7; Heat barely converges (≈ 0.35)",
        "Ours is below FMM and Heat at every h; the gap to VTP narrows at coarse levels",
        "Next gate: the sphere benchmark (analytic GT) to measure the true convergence order without transfer/propagation confounders",
    ], size=15, width_in=5.9, left_in=0.60)
    h = add_pic(s, FIG / "item2_all_animals_with_baselines.png", 6.75, 1.85, 6.2)
    add_caption(s, "All animals, ours vs VTP / FMM / Heat (log-log).", 6.75, 1.85 + h + 0.05, 6.2)
    add_footer(s, "Cautious claim: approaching-cubic is the target; the measured graph is below h³.")
    new_slides.append(s)

    # ---- N5: table ----
    s = duplicate_slide(prs, TEMPLATE)
    set_title(s, "Results — per-level comparison (macro-mean MAE, 82 shapes)",
              "Ours beats FMM ×6.5 at the finest level and Heat everywhere; VTP (exact class) stays ahead")
    set_body(s, [
        "Overall macro-mean MAE (all shape × level):  VTP 0.137  <  OURS 0.232  <  FMM 0.564  <  Heat 0.844",
        "VTP is the exact solver (O(n² log n) class); ours leads the O(n log n) fast-solver class at every level",
        "Heat baseline is unstable on a minority of shapes/levels (Laplacian conditioning) — annotated, not filtered (details: report Appendix C)",
    ], size=14, width_in=12.1, top_in=5.55)
    rows = [
        ("Level (verts)", "h", "Ours", "VTP (exact)", "FMM", "Heat"),
        ("1  (217,600)", "0.37", "0.039", "0.013", "0.254", "0.808"),
        ("2  (108,800)", "0.52", "0.050", "0.023", "0.321", "0.561"),
        ("3  (54,400)", "0.74", "0.073", "0.041", "0.403", "0.558"),
        ("4  (27,200)", "1.05", "0.118", "0.077", "0.515", "0.660"),
        ("5  (13,600)", "1.49", "0.213", "0.138", "0.638", "0.822"),
        ("6  (6,800)", "2.11", "0.399", "0.245", "0.807", "1.083"),
        ("7  (3,400)", "2.99", "0.731", "0.422", "1.009", "1.416"),
    ]
    gt = s.shapes.add_table(len(rows), 6, Inches(1.6), Inches(1.75), Inches(10.1), Inches(3.6)).table
    for j, w in enumerate([2.6, 1.1, 1.6, 1.6, 1.6, 1.6]):
        gt.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        for j, txt in enumerate(row):
            cell = gt.cell(i, j)
            cell.text = txt
            r = cell.text_frame.paragraphs[0].runs[0]
            style_run(r, 13, DARK, bold=(i == 0 or j == 2))
            if i > 0 and j == 2:
                r.font.color.rgb = BLUE
    add_footer(s, "Full per-animal × per-level tables (mean ± std, all methods) are in the report, Appendix C.")
    new_slides.append(s)

    # ---- N6: value heatmaps ----
    s = duplicate_slide(prs, TEMPLATE)
    set_title(s, "Results — predicted distance fields (level 5, 13,600 vertices)",
              "Coherent wavefronts across junctions and articulated poses — no jump streaks")
    set_body(s, [], size=1, width_in=1.0)  # clear the template body
    y = 2.0
    for name, label, x, w in [
        ("centaur1_L5_value.png", "centaur1", 0.35, 4.25),
        ("david10_L5_value.png", "david10", 4.75, 4.25),
        ("wolf1_L5_value.png", "wolf1", 9.15, 4.0),
    ]:
        h = add_pic(s, FIG / "heatmaps" / name, x, y, w)
        add_caption(s, label, x, y + h + 0.05, w)
    add_footer(s, "Predicted geodesic field with isolines + zoom on the worst-error region (report Figures 12/14/16).")
    new_slides.append(s)

    # ---- N7: signed-error heatmaps ----
    s = duplicate_slide(prs, TEMPLATE)
    set_title(s, "Results — signed error (Pred − GT), level 5",
              "Residuals are small, smooth and depth-correlated — the failure signatures of the splat track are absent")
    set_body(s, [], size=1, width_in=1.0)
    y = 2.1
    for name, label, x, w in [
        ("centaur1_L5_signed.png", "centaur1 — errors locally structured at the junction, no jumps", 0.35, 4.25),
        ("david10_L5_signed.png", "david10 — residual at extremities (propagation depth)", 4.75, 4.25),
        ("wolf1_L5_signed.png", "wolf1 — near-uniform, mild far-field under-prediction", 9.15, 4.0),
    ]:
        h = add_pic(s, FIG / "heatmaps" / name, x, y, w)
        add_caption(s, label, x, y + h + 0.05, w)
    add_footer(s, "Compare with the Gaussian-track worst cases: bright jump streaks at contact regions.")
    new_slides.append(s)

    # ---- N8: discussion ----
    s = duplicate_slide(prs, TEMPLATE)
    set_title(s, "Discussion — why Euclidean PE fails, and why geodesic PE fixes it",
              "The Euclidean pathology lives inside the patch, not only in the graph")
    set_body(s, [
        "With Euclidean sorting/culling/PE, neighbours at similar Euclidean radius can be far apart ALONG THE SURFACE — near thin features the token order interleaves on-surface and across-space neighbours",
        "The model then sees an inconsistent, 'jumpy' picture of local geometry → errors concentrate exactly where Euclidean and geodesic orderings disagree",
        "Geodesic-from-center sorting + culling + PE makes the token sequence monotone in ON-SURFACE distance → attention learned on smooth regions transfers to thin features and near-contact regions",
        "This single change (no architecture change) produced the drastic mesh-track improvement",
        "Below-h³ suspects: propagation accumulation over hundreds of FM steps; the PE distances are themselves FIRST-ORDER FMM; small edge lengths not yet tested",
    ], size=15, width_in=12.0)
    add_footer(s, "Direct evidence for the splat roadmap: fix the geometry the solver consumes, not the network.")
    new_slides.append(s)

    # ---- N9: future work ----
    s = duplicate_slide(prs, TEMPLATE)
    set_title(s, "Future work — in priority order",
              "Sphere first: analytic ground truth is the gate for every further claim")
    set_body(s, [
        "1. SPHERE BENCHMARK (mandatory, NOT yet run) — analytic geodesics at every resolution; if the model fails on the sphere, recalculate the route; success gates TOSCA work",
        "2. Mesh hygiene (done in the new dataset) — obtuse triangles from edge collapse impair FMM-type schemes → curvature-aware decimation + isotropic remeshing",
        "3. Local MMP inside patches (mesh) — replace localized FMM for geodesic-from-center; exact within the patch, removes the first-order PE error, no asymptotic-complexity penalty",
        "4. Gaussians: Mahalanobis-based neighbour selection + recursive KNN (both implemented, opt-in) — re-measure the self-contact shapes",
        "5. Laplacian PE — first non-trivial Laplacian eigenvector as a per-patch positional encoding",
        "6. Literature: learned Laplacian eigenvectors without explicit eigendecomposition (CVPR 2026); functional-space shape comparison (Gil, Aflalo et al.)",
        "7. Future: learn the FMM error — predict the delta between true and FMM distance",
    ], size=14, width_in=12.1)
    add_footer(s, "Items 1–3 gate the mesh track; item 4 is the splat-track priority.")
    new_slides.append(s)

    # ---- refresh the three Conclusions slides (0-based 30, 31, 32) ----
    s31 = prs.slides[30]
    set_title(s31, "Conclusions (1/3) — What works",
              "The local solver is exact on splats — and now beats the classical fast solvers on meshes")
    set_body(s31, [
        "Transformer local solver predicts patch geodesics with near-perfect accuracy (polynomial MAE ≈ 1.2×10⁻⁵; GT-oracle ablation confirms the architecture)",
        "NEW — mesh-vertex track: full FM propagation beats FMM and Heat at ALL 7 resolution levels (macro-mean MAE 0.232 vs FMM 0.564, Heat 0.844; VTP 0.137)",
        "The decisive change: geodesic positional encoding + geodesic neighbour ordering (no architecture change)",
        "Multi-level mesh benchmark built and validated: 82 shapes × 7 levels on a smooth butterfly reference surface, exact-VTP ground truth",
        "Splat track: 4-source seeding cuts propagation error 3.5×; the opacity-field SDF feature stabilizes the TOSCA raw model (2.6×10⁻²)",
    ], size=15, width_in=12.0)

    s32 = prs.slides[31]
    set_title(s32, "Conclusions (2/3) — The open problems",
              "Splats: Euclidean geometry still gates propagation. Mesh: close the gap to O(h³)")
    set_body(s32, [
        "Splats — off-surface chord bias accumulates with propagation depth; Euclidean-KNN edges bridge self-contact regions and the wavefront jumps (michael2: 8.92 propagation MAE)",
        "Mesh — measured convergence slope ≈ 1.4: about 2× FMM (≈ 0.7) but below the O(h³) target",
        "Suspects for the gap: error accumulated over hundreds of FM steps; the PE distances are computed by FIRST-ORDER FMM; small edge lengths (finer meshes) not yet tested",
        "VTP remains more accurate — but it is the exact O(n² log n) solver; ours leads the O(n log n) fast-solver class",
    ], size=15, width_in=12.0)

    s33 = prs.slides[32]
    set_title(s33, "Conclusions (3/3) — Next steps",
              "Sphere benchmark first; then MMP-in-patches, Mahalanobis + recursive KNN, Laplacian PE")
    set_body(s33, [
        "Mesh track: validate convergence on the SPHERE (analytic GT) before any further model iteration",
        "Mesh track: localized MMP for geodesic-from-center — removes the first-order PE error; push toward O(h³)",
        "Splat track: switch neighbour selection to Mahalanobis + recursive KNN and re-measure the self-contact shapes",
        "Positional encoding: add the first Laplacian eigenvector per patch; integrate learned-eigenvector ideas (CVPR 2026)",
    ], size=17, width_in=12.0)

    # ---- reorder + delete: [0..28] + new(34..42) + [30..33]; slide 29 dropped ----
    lst = prs.slides._sldIdLst
    ids = list(lst)
    assert len(ids) == 34 + len(new_slides)
    order = list(range(0, 29)) + list(range(34, 34 + len(new_slides))) + list(range(30, 34))
    dropped = ids[DELETE_IDX]
    new_ids = [ids[k] for k in order]
    for e in ids:
        lst.remove(e)
    for e in new_ids:
        lst.append(e)
    prs.part.drop_rel(dropped.get(R_ID))

    # ---- renumber every pure-digit textbox sequentially ----
    for pos, slide in enumerate(prs.slides, 1):
        for shp in slide.shapes:
            if shp.has_text_frame and shp.text_frame.text.strip().isdigit():
                set_text(shp, str(pos))

    prs.save(OUT)
    print(f"saved {OUT}")
    prs2 = Presentation(OUT)
    print(f"total slides: {len(prs2.slides)}")
    for i, slide in enumerate(prs2.slides, 1):
        t = ""
        tb = shape_by_name(slide, "TextBox 1")
        if tb:
            t = tb.text_frame.text.split("\n")[0]
        print(f"  {i:2d}  {t[:70]}")


if __name__ == "__main__":
    main()
