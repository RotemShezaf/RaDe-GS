#!/usr/bin/env python3
"""Sixth-version edits to presentation_updated.pptx:
  1. Fix typos throughout existing slides.
  2. Remove the FPS-source placeholder text (slides 16, 23).
  3. Fix the jumping-slide (27) copy-pasted subtitle/footer/body.
  4. Add 3 new slides (4-source improvement; jump fix; transformer-on-mesh).
  5. Reorder into place.
Edits in place (a backup was made beforehand)."""
import copy
from pptx import Presentation
from pptx.util import Pt, Inches
from pptx.dml.color import RGBColor

PPTX = "/home/rotem.shezaf/RaDe-GS/report_presentation/notebooklm_2026-05-28/presentation_updated.pptx"
FIG = "/home/rotem.shezaf/RaDe-GS/report_presentation/notebooklm_2026-05-28/figures/sixth_version/foursrc_error_graph.png"

DARK = RGBColor(0x1F, 0x2A, 0x37)
BLUE = RGBColor(0x25, 0x63, 0xEB)
GRAY = RGBColor(0x6B, 0x72, 0x80)

# ---- global typo fixes (safe, unambiguous substrings) ----
TYPOS = [
    ("imrproved", "improved"),
    ("silvers", "slivers"),
    ("reconstr ucted", "reconstructed"),
    ("reconstr\nucted", "reconstructed"),
    ("propagetion", "propagation"),
    ("Therfure", "Therefore"),
    ("the les to the hand", "the leg to a hand"),
    ("Gaussian centers where projected", "Gaussian centers were projected"),
    ("opacity filed", "opacity field"),
    ("The article use point cloud", "The article uses a point-cloud"),
    ("because it use only photometric loss", "because it uses only a photometric loss"),
    ("Some of the method incorporate", "Some methods incorporate"),
    ("we imrproved", "we improved"),
    ("Ring-3 = KNN of Ring-→", "Ring-3 = KNN of Ring-2 →"),
    ("Ring-3 = KNN of Ring-\n", "Ring-3 = KNN of Ring-2\n"),
    ("adaptive knn used for creating", "adaptive KNN is used for construction"),
    ("the tetra point receives by the gaussian scale", "the tetra points are placed using the Gaussian scale"),
    ("The SDF function used for marching tetrahedra received by the opacity",
     "The SDF used for marching tetrahedra is derived from the opacity"),
    ("binary search used for refining the points", "binary search refines the crossing points"),
    ("multiple works modified the gaussian splats pipeline",
     "Multiple works modify the Gaussian-splat pipeline"),
    ("~75–80% of Gaussians lie BELOW", "74–81% of Gaussians lie BELOW"),
    ("[ Placeholder: FPS-source experiment result — to be added ]", ""),
    ("[Placeholder: FPS-source experiment result — to be added]", ""),
    ("defined the mesh by the vertexes that outside or inside",
     "define the mesh by which vertices are outside or inside"),
]

# slide-27-specific (scoped, because the subtitle string is shared with slide 21)
S27 = [
    ("Why propagation error is dominated by accumulated bias",
     "Euclidean KNN bridges geodesically-distant regions, so the wavefront jumps"),
    ("There was jump of the wavefront across disconnected areas, for example from the leg to a hand touching it",
     "The wavefront jumps across disconnected areas — e.g. from a leg to a hand touching it"),
    ("There was jump of the wavefront across disconnected areas, for example from the les to the hand touching it",
     "The wavefront jumps across disconnected areas — e.g. from a leg to a hand touching it"),
    ("Therfure, worst shapes gotten bad results",
     "Therefore the worst shapes (self-contact poses) get the worst results"),
    ("Therefore, worst shapes gotten bad results",
     "Therefore the worst shapes (self-contact poses) get the worst results"),
    ("Supported by large error with large number of visited neighbors",
     "Confirmed by large errors at abnormally high visited-neighbour counts"),
    ("Bias is multiplicative & depth-correlated. The fix must address the off-surface geometry, not the network.",
     "Euclidean KNN bridges geodesically-distant contact regions → wavefront jumps; abnormally high valid-neighbour counts are the signature."),
]


def fix_para(para, repls):
    for r in para.runs:
        for a, b in repls:
            if a in r.text:
                r.text = r.text.replace(a, b)
    full = "".join(r.text for r in para.runs)
    if any(a in full for a, _ in repls) and para.runs:
        new = full
        for a, b in repls:
            new = new.replace(a, b)
        if new != full:
            para.runs[0].text = new
            for r in para.runs[1:]:
                r.text = ""


def style_run(r, size, color, bold=False):
    r.font.size = Pt(size); r.font.color.rgb = color; r.font.bold = bold; r.font.name = "Calibri"


def duplicate_slide(prs, idx):
    src = prs.slides[idx]
    new = prs.slides.add_slide(src.slide_layout)
    for shp in list(new.shapes):
        shp._element.getparent().remove(shp._element)
    for shp in src.shapes:
        new.shapes._spTree.append(copy.deepcopy(shp._element))
    return new


def shape_by_name(slide, name):
    for s in slide.shapes:
        if s.name == name:
            return s
    return None


def set_title(slide, title, subtitle):
    tb = shape_by_name(slide, "TextBox 1")
    tf = tb.text_frame
    p0 = tf.paragraphs[0]
    if p0.runs:
        p0.runs[0].text = title
        for r in p0.runs[1:]:
            r.text = ""
    else:
        style_run(p0.add_run(), 28, DARK, bold=True)
        p0.runs[0].text = title
    sp = tf.add_paragraph()
    r = sp.add_run(); r.text = subtitle; style_run(r, 14, BLUE)


def set_body(slide, bullets, size=18, width_in=12.0):
    tb = shape_by_name(slide, "TextBox 3")
    tb.width = Inches(width_in)
    tf = tb.text_frame
    tf.clear(); tf.word_wrap = True
    for i, b in enumerate(bullets):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run = para.add_run(); run.text = "•  " + b
        style_run(run, size, DARK)
        para.space_after = Pt(7)


def set_number(slide, n):
    tb = shape_by_name(slide, "TextBox 4")
    if tb and tb.text_frame.paragraphs[0].runs:
        tb.text_frame.paragraphs[0].runs[0].text = str(n)


def add_footer(slide, text):
    tb = slide.shapes.add_textbox(Inches(0.60), Inches(7.00), Inches(12.10), Inches(0.40))
    r = tb.text_frame.paragraphs[0].add_run(); r.text = text; style_run(r, 9, GRAY)


def main():
    prs = Presentation(PPTX)

    # ---- 1-3: text fixes ----
    for i, slide in enumerate(prs.slides, 1):
        for shp in slide.shapes:
            if shp.has_text_frame:
                for para in shp.text_frame.paragraphs:
                    fix_para(para, TYPOS)
                    if i == 27:
                        fix_para(para, S27)

    # ---- 4: new slides (duplicate styled slide 28 = index 27) ----
    TEMPLATE = 27

    s_4src = duplicate_slide(prs, TEMPLATE)
    set_title(s_4src, "The 4-source improvement",
              "Spreading sources shortens propagation paths — 3.5× lower error")
    set_body(s_4src, [
        "Four sources are spread across the surface (FPS / uniform), so the wavefront never crosses from one corner to the opposite one",
        "Each front travels a shorter distance, passing through fewer off-surface Gaussians before it meets a neighbouring front",
        "→ reduces BOTH the accumulated below-surface bias AND the chance of wavefront jumps",
        "Polynomial full propagation:  4.25×10⁻² (1 source)  →  1.23×10⁻² (4 sources)",
        "Gap to the raw model:  ≈ 3500×  →  ≈ 1000×",
    ], size=17, width_in=6.2)
    add_footer(s_4src, "A propagation-geometry fix, not a model change.")
    set_number(s_4src, 21)
    s_4src.shapes.add_picture(FIG, Inches(6.95), Inches(2.35), width=Inches(5.9))

    s_jump = duplicate_slide(prs, TEMPLATE)
    set_title(s_jump, "Solving the jump problem",
              "Make the neighbour graph respect the surface, not Euclidean space")
    set_body(s_jump, [
        "Root cause: KNN is built in EUCLIDEAN space, so contact regions (a hand touching a leg) get spurious edges and the wavefront jumps across them",
        "Mahalanobis KNN — re-rank neighbours by a covariance-aware (Gaussian-shape) distance instead of isotropic Euclidean (8× Euclidean candidate pool → symmetric-Mahalanobis re-rank)",
        "Recursive on-manifold KNN (Huberman et al.) — build neighbourhoods by recursive ring-by-ring KNN-of-KNN expansion, gated so edges stay on the manifold",
        "Together: prevent the cross-contact edges from ever entering the graph → no jumps",
    ], size=18, width_in=12.0)
    add_footer(s_jump, "The fix is in the neighbour graph, not the network.")
    set_number(s_jump, 29)

    s_mesh = duplicate_slide(prs, TEMPLATE)
    set_title(s_mesh, "Next direction — the Transformer directly on meshes",
              "Eliminate off-surface bias and jumps by construction — and aim to surpass Huberman et al.")
    set_body(s_mesh, [
        "Apply the SAME Transformer local solver to MESH VERTICES instead of splat centers (infrastructure exists: input_type = mesh)",
        "Neighbourhoods come from mesh topology — ring-1 = the 1-ring, ring-k = k-hop BFS (no Euclidean KNN, no Mahalanobis)",
        "Vertices lie ON the surface → the off-surface bias disappears",
        "Topological 1-rings cannot bridge contact regions → the jumps disappear",
        "Same carrier as Huberman et al., but a more expressive (Transformer) local solver → could surpass their results",
        "Multi-level mesh dataset with exact-VTP ground truth is already prepared → a near-term experiment",
    ], size=16, width_in=12.0)
    add_footer(s_mesh, "On meshes the two splat-specific failure modes vanish by construction.")
    set_number(s_mesh, 30)

    # ---- 5: reorder ----
    # appended order: 4src=31, jump=32, mesh=33 (0-based)
    order = list(range(0, 20)) + [31] + list(range(20, 27)) + [32, 33] + list(range(27, 31))
    lst = prs.slides._sldIdLst
    ids = list(lst)
    assert len(ids) == 34, f"expected 34 slides, got {len(ids)}"
    new_ids = [ids[k] for k in order]
    for e in ids:
        lst.remove(e)
    for e in new_ids:
        lst.append(e)

    prs.save(PPTX)
    print(f"saved {PPTX}")
    prs2 = Presentation(PPTX)
    print(f"total slides: {len(prs2.slides)}")
    for i, slide in enumerate(prs2.slides, 1):
        t = ""
        tb = shape_by_name(slide, "TextBox 1")
        if tb and tb.text_frame.paragraphs[0].runs:
            t = tb.text_frame.paragraphs[0].runs[0].text
        elif tb:
            t = tb.text_frame.text.split("\n")[0]
        print(f"  {i:2d}  {t[:60]}")


if __name__ == "__main__":
    main()
