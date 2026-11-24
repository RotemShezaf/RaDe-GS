"""Generate professional architecture diagrams for GaussianPatchTransformer and
SplitEmbeddingEncoderDecoderTransformer as PNG files.

All arrows connect exactly to component edges.  No overlap / text occlusion.
Valid-mask flow is shown explicitly.
"""

import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.collections import PolyCollection
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
from matplotlib.tri import Triangulation

# ═══════════════════════════════════════════════════════════════════════
# Styling constants
# ═══════════════════════════════════════════════════════════════════════
COLORS = {
    "input":       "#E8F5E9",
    "encoder":     "#BBDEFB",
    "attention":   "#FFE0B2",
    "norm":        "#F3E5F5",
    "pool":        "#FFF9C4",
    "head":        "#FFCDD2",
    "output":      "#D7CCC8",
    "cls":         "#B2EBF2",
    "pos":         "#C8E6C9",
    "cross_attn":  "#FFCCBC",
    "geodesic_enc":"#DCEDC8",
    "mask":        "#F8BBD0",   # pink for mask flow
    "residual":    "#ECEFF1",
    "block_bg":    "#FAFAFA",
    "head_bg":     "#FFF3E0",
    "enc_bg":      "#E3F2FD",
    "dec_bg":      "#FFF3E0",
}
EDGE   = "#37474F"
FONT   = "DejaVu Sans"
MASK_C = "#AD1457"   # colour for mask arrows / labels


# ═══════════════════════════════════════════════════════════════════════
# Drawing helpers
# ═══════════════════════════════════════════════════════════════════════
class Box:
    """Stores geometry of a drawn box so arrows can snap to its edges."""
    __slots__ = ("cx", "cy", "w", "h")

    def __init__(self, cx, cy, w, h):
        self.cx, self.cy, self.w, self.h = cx, cy, w, h

    @property
    def top(self):    return self.cy + self.h / 2
    @property
    def bot(self):    return self.cy - self.h / 2
    @property
    def left(self):   return self.cx - self.w / 2
    @property
    def right(self):  return self.cx + self.w / 2

    def edge(self, side):
        """Return (x, y) of a named edge midpoint."""
        if side == "top":    return (self.cx, self.top)
        if side == "bot":    return (self.cx, self.bot)
        if side == "left":   return (self.left, self.cy)
        if side == "right":  return (self.right, self.cy)
        raise ValueError(side)

    def edge_at_x(self, side, x):
        """Return (x, y) where y is the top/bot edge at a given x offset."""
        if side == "top":    return (x, self.top)
        if side == "bot":    return (x, self.bot)
        raise ValueError(side)


def draw_box(ax, cx, cy, w, h, text, color,
             fontsize=9, bold=False, text_color="black", edge_color=EDGE,
             linewidth=1.2, linestyle="-", zorder=2):
    """Draw a rounded rectangle and return its Box geometry."""
    patch = FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.10",
        facecolor=color,
        edgecolor=edge_color,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    weight = "bold" if bold else "normal"
    ax.text(cx, cy, text, ha="center", va="center",
            fontsize=fontsize, fontfamily=FONT, fontweight=weight,
            color=text_color, zorder=zorder + 1)
    return Box(cx, cy, w, h)


def arrow(ax, x1, y1, x2, y2, color=EDGE, lw=1.3, style="-|>"):
    """Straight arrow between two exact points."""
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                                shrinkA=0, shrinkB=0),
                zorder=3)


def connect(ax, src_box, src_side, dst_box, dst_side,
            color=EDGE, lw=1.3, src_x=None, dst_x=None):
    """Connect exact edges of two Box objects."""
    if src_x is not None:
        x1, y1 = src_box.edge_at_x(src_side, src_x)
    else:
        x1, y1 = src_box.edge(src_side)
    if dst_x is not None:
        x2, y2 = dst_box.edge_at_x(dst_side, dst_x)
    else:
        x2, y2 = dst_box.edge(dst_side)
    arrow(ax, x1, y1, x2, y2, color=color, lw=lw)


def side_label(ax, text, x, y, fontsize=7.5, color=MASK_C, ha="left"):
    ax.text(x, y, text, fontsize=fontsize, fontfamily=FONT,
            color=color, ha=ha, va="center", style="italic", zorder=5)


# ═══════════════════════════════════════════════════════════════════════
# Diagram 1 — GaussianPatchTransformer (encoder-only)
# ═══════════════════════════════════════════════════════════════════════
def draw_gaussian_patch_transformer():
    fig, ax = plt.subplots(figsize=(10, 18))
    ax.set_xlim(-5.5, 5.5)
    ax.set_ylim(-0.5, 19.5)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # ── Title ─────────────────────────────────────────────────────────
    ax.text(0, 19.0, "GaussianPatchTransformer",
            ha="center", va="center", fontsize=17, fontfamily=FONT, fontweight="bold")
    ax.text(0, 18.55, "(Encoder-Only  ·  Linear Encoding  ·  Index Positional Encoding)",
            ha="center", va="center", fontsize=10, fontfamily=FONT, color="#616161")

    # ── Row 0: Inputs ─────────────────────────────────────────────────
    y = 17.7
    b_neigh = draw_box(ax, -2.5, y, 3.4, 0.60,
                        "Neighborhood\n(B, N, attr_dim + 1)", COLORS["input"], fontsize=8.5)
    b_point = draw_box(ax, 2.5, y, 3.0, 0.60,
                        "Point Features\n(B, point_dim)", COLORS["input"], fontsize=8.5)
    b_mask  = draw_box(ax, 0.0, y - 0.95, 2.0, 0.50,
                        "Valid Mask\n(B, N)", COLORS["mask"], fontsize=8.5)

    # ── Row 1: Sort ───────────────────────────────────────────────────
    y_sort = 15.9
    b_sort = draw_box(ax, 0, y_sort, 4.6, 0.50,
                       "Sort Neighbors by Euclidean Distance", COLORS["pos"], fontsize=9.5)
    connect(ax, b_neigh, "bot", b_sort, "top", src_x=-2.5, dst_x=-1.0)
    connect(ax, b_point, "bot", b_sort, "top", src_x=2.5,  dst_x=1.0)

    # ── Row 2: Encoders ───────────────────────────────────────────────
    y_enc = 14.7
    b_nenc = draw_box(ax, -2.2, y_enc, 3.5, 0.65,
                       "Linear Neighbor Encoder\nLinear → LN → GELU  ×3\n→ (B, N, embed_dim)",
                       COLORS["encoder"], fontsize=7.5)
    b_penc = draw_box(ax, 2.2, y_enc, 3.2, 0.65,
                       "Linear Point Encoder\nLinear → LN → GELU  ×3\n→ (B, embed_dim)",
                       COLORS["encoder"], fontsize=7.5)
    connect(ax, b_sort, "bot", b_nenc, "top", src_x=-1.0, dst_x=-2.2)
    connect(ax, b_sort, "bot", b_penc, "top", src_x=1.0,  dst_x=2.2)

    # ── Row 3: Build token sequence ───────────────────────────────────
    y_seq = 13.5
    b_seq = draw_box(ax, 0, y_seq, 5.0, 0.55,
                      "[CLS]  +  Point Token  +  Neighbor Tokens\n"
                      "(B, 1 + 1 + N, embed_dim)",
                      COLORS["cls"], fontsize=8.5)
    connect(ax, b_nenc, "bot", b_seq, "top", dst_x=-1.2)
    connect(ax, b_penc, "bot", b_seq, "top", dst_x=1.2)

    # ── Row 4: Positional encoding ────────────────────────────────────
    y_pe = 12.5
    b_pe = draw_box(ax, 0, y_pe, 4.4, 0.50,
                     "⊕  Index Positional Encoding (sinusoidal)",
                     COLORS["pos"], fontsize=9)
    connect(ax, b_seq, "bot", b_pe, "top")

    # ── Row 5: Build attention mask from valid mask ───────────────────
    y_am = 11.5
    b_am = draw_box(ax, 0, y_am, 5.0, 0.55,
                     "Build Attention Mask\n"
                     "[True(CLS), True(point), valid_mask₁ … valid_maskₙ]\n→ (B, 1, 1, S)",
                     COLORS["mask"], fontsize=7.5)
    # Mask arrow from input mask box: elbow via right gutter
    gutter_x = 4.7
    arrow(ax, b_mask.right, b_mask.cy,
          gutter_x, b_mask.cy, color=MASK_C, lw=1.1, style="-")
    arrow(ax, gutter_x, b_mask.cy,
          gutter_x, y_am + b_am.h / 2, color=MASK_C, lw=1.1, style="-")
    arrow(ax, gutter_x, y_am + b_am.h / 2,
          b_am.right, y_am + b_am.h / 2, color=MASK_C, lw=1.1, style="-|>")
    side_label(ax, "valid_mask", b_mask.right + 0.15, b_mask.cy + 0.15, fontsize=7)

    # ── Row 6: Transformer Encoder Block  ×L ──────────────────────────
    y_blk = 9.7
    blk_h = 2.4
    bw = 5.2
    outer = FancyBboxPatch(
        (-bw / 2, y_blk - blk_h / 2), bw, blk_h,
        boxstyle="round,pad=0.18",
        facecolor=COLORS["block_bg"], edgecolor=EDGE,
        linewidth=1.6, linestyle="--", zorder=1)
    ax.add_patch(outer)
    ax.text(bw / 2 - 0.2, y_blk + blk_h / 2 - 0.15, "×L",
            fontsize=11, fontfamily=FONT, fontweight="bold",
            ha="right", va="top", color="#D32F2F", zorder=4)

    b_sa = draw_box(ax, 0, y_blk + 0.65, 4.4, 0.45,
                     "LayerNorm → Multi-Head Self-Attention + DropPath",
                     COLORS["attention"], fontsize=7.5)
    b_res1 = draw_box(ax, 0, y_blk + 0.05, 1.8, 0.32,
                       "⊕ Residual", COLORS["residual"], fontsize=7.5)
    b_ff = draw_box(ax, 0, y_blk - 0.55, 3.6, 0.45,
                     "LayerNorm → FeedForward (MLP) + DropPath",
                     COLORS["attention"], fontsize=7.5)
    b_res2 = draw_box(ax, 0, y_blk - 1.05, 1.8, 0.32,
                       "⊕ Residual", COLORS["residual"], fontsize=7.5)

    connect(ax, b_pe, "bot", b_sa, "top")
    connect(ax, b_sa, "bot", b_res1, "top")
    connect(ax, b_res1, "bot", b_ff, "top")
    connect(ax, b_ff, "bot", b_res2, "top")

    # Mask feeds into self-attention (elbow from gutter down)
    arrow(ax, gutter_x, y_am + b_am.h / 2,
          gutter_x, b_sa.cy, color=MASK_C, lw=1.0, style="-")
    arrow(ax, gutter_x, b_sa.cy,
          b_sa.right, b_sa.cy, color=MASK_C, lw=1.0, style="-|>")
    side_label(ax, "attn mask", gutter_x + 0.1, b_sa.cy + 0.18, fontsize=7)

    # ── Row 7: Encoder LayerNorm ──────────────────────────────────────
    y_ln = 7.7
    b_ln = draw_box(ax, 0, y_ln, 2.4, 0.42, "LayerNorm", COLORS["norm"], fontsize=9.5)
    connect(ax, b_res2, "bot", b_ln, "top")

    # ── Row 8: Extract CLS + Masked Pool ──────────────────────────────
    y_ex = 6.8
    b_cls_out = draw_box(ax, -1.8, y_ex, 2.5, 0.50,
                          "CLS Output\n(B, embed_dim)", COLORS["cls"], fontsize=8)
    b_pool = draw_box(ax, 1.8, y_ex, 2.6, 0.50,
                       "Max Pool (masked)\n(B, embed_dim)", COLORS["pool"], fontsize=8)
    connect(ax, b_ln, "bot", b_cls_out, "top", dst_x=-1.8, src_x=-0.5)
    connect(ax, b_ln, "bot", b_pool,    "top", dst_x=1.8,  src_x=0.5)

    # valid mask feeds into masked pooling (continue gutter down)
    arrow(ax, gutter_x, b_sa.cy,
          gutter_x, y_ex, color=MASK_C, lw=0.9, style="-")
    arrow(ax, gutter_x, y_ex,
          b_pool.right, y_ex, color=MASK_C, lw=0.9, style="-|>")
    side_label(ax, "valid mask\nfor pooling", gutter_x + 0.1, y_ex + 0.2, fontsize=6.5)

    # ── Row 9: Concatenate ────────────────────────────────────────────
    y_cat = 5.9
    b_cat = draw_box(ax, 0, y_cat, 3.8, 0.40,
                      "Concatenate → (B, 2 × embed_dim)", COLORS["residual"], fontsize=8.5)
    connect(ax, b_cls_out, "bot", b_cat, "top", dst_x=-0.8)
    connect(ax, b_pool,    "bot", b_cat, "top", dst_x=0.8)

    # ── Row 10: Prediction Head ───────────────────────────────────────
    y_hd = 4.4
    hd_h = 2.0
    head_outer = FancyBboxPatch(
        (-2.3, y_hd - hd_h / 2), 4.6, hd_h,
        boxstyle="round,pad=0.12",
        facecolor=COLORS["head_bg"], edgecolor=EDGE,
        linewidth=1.2, zorder=1)
    ax.add_patch(head_outer)
    ax.text(0, y_hd + hd_h / 2 - 0.13, "Prediction Head",
            fontsize=9.5, fontfamily=FONT, fontweight="bold",
            ha="center", va="top", zorder=4)

    b_h1 = draw_box(ax, 0, y_hd + 0.40, 3.8, 0.35,
                     "Linear(2D→256) → LN → GELU → Dropout", COLORS["head"], fontsize=7.5)
    b_h2 = draw_box(ax, 0, y_hd - 0.10, 3.8, 0.35,
                     "Linear(256→128) → LN → GELU → Dropout", COLORS["head"], fontsize=7.5)
    b_h3 = draw_box(ax, 0, y_hd - 0.60, 2.8, 0.35,
                     "Linear(128→1) → Softplus", COLORS["head"], fontsize=8)

    connect(ax, b_cat, "bot", b_h1, "top")
    connect(ax, b_h1, "bot", b_h2, "top")
    connect(ax, b_h2, "bot", b_h3, "top")

    # ── Row 11: Output ────────────────────────────────────────────────
    y_out = 2.7
    b_out = draw_box(ax, 0, y_out, 3.4, 0.50,
                      "Geodesic Distance  (B, 1)\n≥ 0", COLORS["output"],
                      fontsize=9.5, bold=True)
    connect(ax, b_h3, "bot", b_out, "top")

    # ── Legend ─────────────────────────────────────────────────────────
    ax.text(-5.0, 1.6, "Legend:", fontsize=8.5, fontweight="bold", fontfamily=FONT, va="top")
    legend_items = [
        (COLORS["input"],   "Input"),
        (COLORS["encoder"], "Encoder"),
        (COLORS["cls"],     "CLS / Sequence"),
        (COLORS["pos"],     "Positional Encoding"),
        (COLORS["mask"],    "Valid Mask Flow"),
        (COLORS["attention"],"Attention / FFN"),
        (COLORS["pool"],    "Pooling"),
        (COLORS["head"],    "Prediction Head"),
        (COLORS["output"],  "Output"),
    ]
    for i, (c, label) in enumerate(legend_items):
        yy = 1.2 - i * 0.35
        ax.add_patch(FancyBboxPatch((-5.0, yy - 0.12), 0.4, 0.24,
                                    boxstyle="round,pad=0.04", facecolor=c,
                                    edgecolor=EDGE, linewidth=0.8))
        ax.text(-4.45, yy, label, fontsize=7.5, fontfamily=FONT, va="center")

    fig.savefig("/home/rotem.shezaf/RaDe-GS/models/GaussianPatchTransformer_architecture.png",
                dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved GaussianPatchTransformer_architecture.png")


# ═══════════════════════════════════════════════════════════════════════
# Diagram 2 — SplitEmbeddingEncoderDecoderTransformer
# ═══════════════════════════════════════════════════════════════════════
def draw_encoder_decoder_transformer():
    fig, ax = plt.subplots(figsize=(13, 22))
    ax.set_xlim(-7, 7)
    ax.set_ylim(-1, 22.5)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # lane centres
    LX = -3.2   # encoder
    RX =  3.2   # decoder
    CX =  0.0   # shared bottom

    # ── Title ─────────────────────────────────────────────────────────
    ax.text(0, 22.0, "GaussianPatch Encoder-Decoder Transformer",
            ha="center", va="center", fontsize=16, fontweight="bold", fontfamily=FONT)
    ax.text(0, 21.5, "(SplitEmbeddingEncoderDecoderTransformer  ·  Linear Encoding)",
            ha="center", va="center", fontsize=10, fontfamily=FONT, color="#616161")

    # ── Row 0: Inputs ─────────────────────────────────────────────────
    y_in = 20.7
    b_neigh = draw_box(ax, -1.8, y_in, 3.6, 0.60,
                        "Neighborhood\n(B, N, attr_dim + 1)", COLORS["input"], fontsize=8.5)
    b_point = draw_box(ax, 3.0, y_in, 2.8, 0.60,
                        "Point Features\n(B, point_dim)", COLORS["input"], fontsize=8.5)
    y_mk = y_in - 1.0
    b_mask = draw_box(ax, 0, y_mk, 2.2, 0.48,
                       "Valid Mask\n(B, N)", COLORS["mask"], fontsize=8.5)

    # ── Row 1: Sort ───────────────────────────────────────────────────
    y_sort = 18.8
    b_sort = draw_box(ax, 0, y_sort, 4.8, 0.50,
                       "Sort Neighbors by Euclidean Distance", COLORS["pos"], fontsize=9.5)
    connect(ax, b_neigh, "bot", b_sort, "top", dst_x=-1.0)
    connect(ax, b_point, "bot", b_sort, "top", dst_x=1.0)

    # ── Row 2: Split features ─────────────────────────────────────────
    y_sp = 17.8
    b_attr_feat = draw_box(ax, LX, y_sp, 3.5, 0.50,
                            "Attribute Features\n(B, N, attr_dim) — no geodesic",
                            COLORS["input"], fontsize=7.5)
    b_geo_feat  = draw_box(ax, RX, y_sp, 3.0, 0.50,
                            "Geodesic Distances\n(B, N, 1)",
                            COLORS["input"], fontsize=7.5)
    connect(ax, b_sort, "bot", b_attr_feat, "top", src_x=-1.2, dst_x=LX)
    connect(ax, b_sort, "bot", b_geo_feat,  "top", src_x=1.2,  dst_x=RX)

    # ── Row 3: Embedding layers ───────────────────────────────────────
    y_emb = 16.7
    b_attr_enc = draw_box(ax, LX, y_emb, 3.6, 0.65,
                           "Linear Attribute Encoder\nLinear → LN → GELU  ×3\n→ (B, N, embed_dim)",
                           COLORS["encoder"], fontsize=7.5)
    b_geo_enc  = draw_box(ax, RX, y_emb, 3.4, 0.65,
                           "Geodesic Embedding\nLinear(1→128) → GELU → Linear\n→ (B, N, embed_dim)",
                           COLORS["geodesic_enc"], fontsize=7.5)
    connect(ax, b_attr_feat, "bot", b_attr_enc, "top")
    connect(ax, b_geo_feat,  "bot", b_geo_enc,  "top")

    # ═══════════════════════════════════════════════════════════════════
    # ENCODER (left)
    # ═══════════════════════════════════════════════════════════════════
    y_eblk = 14.6
    eblk_h = 2.6
    ebw = 4.4
    enc_outer = FancyBboxPatch(
        (LX - ebw / 2, y_eblk - eblk_h / 2), ebw, eblk_h,
        boxstyle="round,pad=0.18", facecolor=COLORS["enc_bg"],
        edgecolor="#1565C0", linewidth=1.6, linestyle="--", zorder=1)
    ax.add_patch(enc_outer)
    ax.text(LX, y_eblk + eblk_h / 2 - 0.12, "Encoder  ×L_enc",
            fontsize=9.5, fontweight="bold", fontfamily=FONT,
            ha="center", va="top", color="#1565C0", zorder=4)

    b_esa = draw_box(ax, LX, y_eblk + 0.6, 3.8, 0.42,
                      "LayerNorm → Self-Attention (no mask)\n+ DropPath",
                      COLORS["attention"], fontsize=7)
    b_er1 = draw_box(ax, LX, y_eblk + 0.0, 1.6, 0.30,
                      "⊕ Residual", COLORS["residual"], fontsize=7)
    b_eff = draw_box(ax, LX, y_eblk - 0.55, 3.4, 0.42,
                      "LayerNorm → FeedForward + DropPath",
                      COLORS["attention"], fontsize=7)
    b_er2 = draw_box(ax, LX, y_eblk - 1.1, 1.6, 0.30,
                      "⊕ Residual", COLORS["residual"], fontsize=7)

    connect(ax, b_attr_enc, "bot", b_esa, "top")
    connect(ax, b_esa, "bot", b_er1, "top")
    connect(ax, b_er1, "bot", b_eff, "top")
    connect(ax, b_eff, "bot", b_er2, "top")

    y_eln = 12.5
    b_eln = draw_box(ax, LX, y_eln, 2.4, 0.42,
                      "Encoder LayerNorm", COLORS["norm"], fontsize=8.5)
    connect(ax, b_er2, "bot", b_eln, "top")

    # ═══════════════════════════════════════════════════════════════════
    # DECODER (right)
    # ═══════════════════════════════════════════════════════════════════
    # CLS prepend
    y_cls = 15.6
    b_cls_pre = draw_box(ax, RX, y_cls, 3.4, 0.50,
                          "Prepend [CLS] Token\n(B, 1+N, embed_dim)", COLORS["cls"], fontsize=8)
    connect(ax, b_geo_enc, "bot", b_cls_pre, "top")

    # Build decoder mask from valid mask
    y_dmask = 14.7
    b_dmask = draw_box(ax, RX, y_dmask, 3.6, 0.50,
                        "Decoder Attn Mask\n[True(CLS), valid_mask₁…ₙ]\n→ (B, 1, 1, 1+N)",
                        COLORS["mask"], fontsize=7)
    # Route valid mask to decoder mask box via right gutter
    gutter_x = 5.8
    arrow(ax, b_mask.right, b_mask.cy,
          gutter_x, b_mask.cy, color=MASK_C, lw=1.1, style="-")
    arrow(ax, gutter_x, b_mask.cy,
          gutter_x, b_dmask.cy, color=MASK_C, lw=1.1, style="-")
    arrow(ax, gutter_x, b_dmask.cy,
          b_dmask.right, b_dmask.cy, color=MASK_C, lw=1.1, style="-|>")
    side_label(ax, "valid_mask", b_mask.right + 0.15, b_mask.cy + 0.18, fontsize=7)

    connect(ax, b_cls_pre, "bot", b_dmask, "top")

    # Decoder block
    y_dblk = 12.3
    dblk_h = 3.8
    dbw = 4.6
    dec_outer = FancyBboxPatch(
        (RX - dbw / 2, y_dblk - dblk_h / 2), dbw, dblk_h,
        boxstyle="round,pad=0.18", facecolor=COLORS["dec_bg"],
        edgecolor="#E65100", linewidth=1.6, linestyle="--", zorder=1)
    ax.add_patch(dec_outer)
    ax.text(RX, y_dblk + dblk_h / 2 - 0.12, "Decoder  ×L_dec",
            fontsize=9.5, fontweight="bold", fontfamily=FONT,
            ha="center", va="top", color="#E65100", zorder=4)

    b_dsa = draw_box(ax, RX, y_dblk + 1.30, 4.0, 0.42,
                      "LayerNorm → Masked Self-Attention\n+ DropPath",
                      COLORS["attention"], fontsize=7)
    b_dr1 = draw_box(ax, RX, y_dblk + 0.70, 1.6, 0.30,
                      "⊕ Residual", COLORS["residual"], fontsize=7)
    b_dca = draw_box(ax, RX, y_dblk + 0.10, 4.0, 0.42,
                      "LayerNorm → Cross-Attention (Q=dec, KV=enc)\n+ DropPath",
                      COLORS["cross_attn"], fontsize=7)
    b_dr2 = draw_box(ax, RX, y_dblk - 0.50, 1.6, 0.30,
                      "⊕ Residual", COLORS["residual"], fontsize=7)
    b_dff = draw_box(ax, RX, y_dblk - 1.10, 3.4, 0.42,
                      "LayerNorm → FeedForward + DropPath",
                      COLORS["attention"], fontsize=7)
    b_dr3 = draw_box(ax, RX, y_dblk - 1.65, 1.6, 0.30,
                      "⊕ Residual", COLORS["residual"], fontsize=7)

    connect(ax, b_dmask, "bot", b_dsa, "top")
    connect(ax, b_dsa, "bot", b_dr1, "top")
    connect(ax, b_dr1, "bot", b_dca, "top")
    connect(ax, b_dca, "bot", b_dr2, "top")
    connect(ax, b_dr2, "bot", b_dff, "top")
    connect(ax, b_dff, "bot", b_dr3, "top")

    # Mask into masked self-attention (from gutter down to dsa right edge)
    arrow(ax, gutter_x, b_dmask.cy,
          gutter_x, b_dsa.cy, color=MASK_C, lw=1.0, style="-")
    arrow(ax, gutter_x, b_dsa.cy,
          b_dsa.right, b_dsa.cy, color=MASK_C, lw=1.0, style="-|>")
    side_label(ax, "attn\nmask", gutter_x + 0.1, b_dsa.cy + 0.25, fontsize=6.5)

    # Cross-attention KV from encoder
    arrow(ax, b_eln.right, b_eln.cy,
          b_dca.left, b_dca.cy, color="#E65100", lw=1.4)
    ax.text((b_eln.right + b_dca.left) / 2, b_dca.cy + 0.28,
            "KV from Encoder", fontsize=7.5, fontfamily=FONT,
            ha="center", va="center", color="#E65100", fontweight="bold", zorder=5)

    # Decoder LayerNorm
    y_dln = 9.6
    b_dln = draw_box(ax, RX, y_dln, 2.6, 0.42,
                      "Decoder LayerNorm", COLORS["norm"], fontsize=8.5)
    connect(ax, b_dr3, "bot", b_dln, "top")

    # ═══════════════════════════════════════════════════════════════════
    # Pool & Predict (centred)
    # ═══════════════════════════════════════════════════════════════════

    # Extract CLS + Pool
    y_ex = 8.5
    b_cls_o = draw_box(ax, CX - 1.8, y_ex, 2.5, 0.50,
                        "CLS Output\n(B, embed_dim)", COLORS["cls"], fontsize=8)
    b_pool  = draw_box(ax, CX + 1.8, y_ex, 2.6, 0.50,
                        "Max Pool (masked)\n(B, embed_dim)", COLORS["pool"], fontsize=8)
    connect(ax, b_dln, "bot", b_cls_o, "top", src_x=RX - 0.5, dst_x=CX - 1.8)
    connect(ax, b_dln, "bot", b_pool,  "top", src_x=RX + 0.5, dst_x=CX + 1.8)

    # Mask into pooling (continue gutter line down)
    arrow(ax, gutter_x, b_dsa.cy,
          gutter_x, y_ex, color=MASK_C, lw=0.9, style="-")
    arrow(ax, gutter_x, y_ex,
          b_pool.right, y_ex, color=MASK_C, lw=0.9, style="-|>")
    side_label(ax, "valid mask\nfor pooling", gutter_x + 0.1, y_ex + 0.22, fontsize=6.5)

    # Concatenate
    y_cat = 7.5
    b_cat = draw_box(ax, CX, y_cat, 3.8, 0.40,
                      "Concatenate → (B, 2 × embed_dim)", COLORS["residual"], fontsize=8.5)
    connect(ax, b_cls_o, "bot", b_cat, "top", dst_x=CX - 0.8)
    connect(ax, b_pool,  "bot", b_cat, "top", dst_x=CX + 0.8)

    # Prediction Head
    y_hd = 6.0
    hd_h = 2.0
    head_outer = FancyBboxPatch(
        (CX - 2.3, y_hd - hd_h / 2), 4.6, hd_h,
        boxstyle="round,pad=0.12", facecolor=COLORS["head_bg"],
        edgecolor=EDGE, linewidth=1.2, zorder=1)
    ax.add_patch(head_outer)
    ax.text(CX, y_hd + hd_h / 2 - 0.13, "Prediction Head",
            fontsize=9.5, fontfamily=FONT, fontweight="bold",
            ha="center", va="top", zorder=4)

    b_h1 = draw_box(ax, CX, y_hd + 0.40, 3.8, 0.35,
                     "Linear(2D→256) → LN → GELU → Dropout", COLORS["head"], fontsize=7.5)
    b_h2 = draw_box(ax, CX, y_hd - 0.10, 3.8, 0.35,
                     "Linear(256→128) → LN → GELU → Dropout", COLORS["head"], fontsize=7.5)
    b_h3 = draw_box(ax, CX, y_hd - 0.60, 2.8, 0.35,
                     "Linear(128→1) → Softplus", COLORS["head"], fontsize=8)

    connect(ax, b_cat, "bot", b_h1, "top")
    connect(ax, b_h1, "bot", b_h2, "top")
    connect(ax, b_h2, "bot", b_h3, "top")

    # Output
    y_out = 4.2
    b_out = draw_box(ax, CX, y_out, 3.4, 0.50,
                      "Geodesic Distance  (B, 1)\n≥ 0", COLORS["output"],
                      fontsize=9.5, bold=True)
    connect(ax, b_h3, "bot", b_out, "top")

    # ── Legend ─────────────────────────────────────────────────────────
    ax.text(-6.5, 3.2, "Legend:", fontsize=8.5, fontweight="bold", fontfamily=FONT, va="top")
    legend_items = [
        (COLORS["input"],      "Input"),
        (COLORS["encoder"],    "Attribute Encoder"),
        (COLORS["geodesic_enc"],"Geodesic Encoder"),
        (COLORS["cls"],        "CLS / Sequence"),
        (COLORS["mask"],       "Valid Mask Flow"),
        (COLORS["attention"],  "Self-Attn / FFN"),
        (COLORS["cross_attn"], "Cross-Attention"),
        (COLORS["pool"],       "Pooling"),
        (COLORS["head"],       "Prediction Head"),
        (COLORS["output"],     "Output"),
    ]
    for i, (c, label) in enumerate(legend_items):
        yy = 2.8 - i * 0.35
        ax.add_patch(FancyBboxPatch((-6.5, yy - 0.12), 0.4, 0.24,
                                    boxstyle="round,pad=0.04", facecolor=c,
                                    edgecolor=EDGE, linewidth=0.8))
        ax.text(-5.95, yy, label, fontsize=7.5, fontfamily=FONT, va="center")

    fig.savefig("/home/rotem.shezaf/RaDe-GS/models/GaussianPatchEncoderDecoder_architecture.png",
                dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved GaussianPatchEncoderDecoder_architecture.png")




# ═══════════════════════════════════════════════════════════════════════
# Diagram 3 — Mesh-vertex track with geodesic-from-center PE
#   (presentation version: single trunk, few boxes, large type)
#   Matches the active mesh-track configs, e.g.
#   models/configs/sphere/mesh_multilevel_iso_log/*_geo_ring4.yaml
#   (attributes xyz + geodesic_center, pos_encoding_type: geodesic_center,
#    sort_by: geodesic, geo_center_mode: drop, point_attributes: [])
# ═══════════════════════════════════════════════════════════════════════
def draw_mesh_track_transformer():
    fig, ax = plt.subplots(figsize=(11, 15.5))
    ax.set_xlim(-6.0, 6.0)
    ax.set_ylim(0.25, 17.2)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    GEO = COLORS["geodesic_enc"]      # geodesic-PE lane
    gutter_x = 5.5                    # valid-mask gutter

    # -- Title ---------------------------------------------------------
    ax.text(0, 16.75, "GaussianPatchTransformer \u2014 Mesh-Vertex Track",
            ha="center", va="center", fontsize=21, fontfamily=FONT, fontweight="bold")
    ax.text(0, 16.15,
            "geodesic-from-center positional encoding  \u00b7  ring-R patch  "
            "\u00b7  one geodesic distance per vertex",
            ha="center", va="center", fontsize=12.5, fontfamily=FONT, color="#546E7A")

    # -- Inputs --------------------------------------------------------
    b_nb = draw_box(ax, -2.1, 15.35, 6.4, 1.00,
                    "Ring-R neighbors of center vertex  v      (B, N, 5)\n"
                    "xyz (3, relative to v)   \u00b7   g_center (1)   \u00b7   d_source (1)",
                    COLORS["input"], fontsize=11)
    b_mask = draw_box(ax, 3.9, 15.35, 2.6, 1.00,
                      "Valid mask\n(B, N)", COLORS["mask"], fontsize=11)

    # -- 1. Sort by geodesic-from-center -------------------------------
    b_sort = draw_box(ax, 0, 13.90, 6.6, 0.60,
                      "1.  Sort neighbors by geodesic-from-center",
                      GEO, fontsize=12, bold=True)
    connect(ax, b_nb, "bot", b_sort, "top", src_x=-1.9, dst_x=-1.9)

    # -- Split: features vs. positional signal -------------------------
    b_feat = draw_box(ax, -2.4, 12.70, 4.4, 0.90,
                      "Neighbor features   (B, N, 4)\nxyz   \u00b7   d_source",
                      COLORS["input"], fontsize=11)
    b_peel = draw_box(ax, 2.4, 12.70, 4.4, 0.90,
                      "g_center column   (B, N, 1)\n"
                      "positional signal only \u2014 never a feature",
                      GEO, fontsize=10.5)
    connect(ax, b_sort, "bot", b_feat, "top", src_x=-2.0, dst_x=-2.4)
    connect(ax, b_sort, "bot", b_peel, "top", src_x=2.0,  dst_x=2.4)

    # -- 2 / 3. Encoder lane and PE lane -------------------------------
    b_enc = draw_box(ax, -2.4, 11.40, 4.6, 0.95,
                     "2.  Neighbor Encoder (MLP)\n"
                     "Linear \u2192 LayerNorm \u2192 GELU  \u00d73\n(B, N, 128)",
                     COLORS["encoder"], fontsize=10.5)
    b_pe = draw_box(ax, 2.4, 11.40, 4.6, 0.95,
                    "3.  Geodesic Positional Encoding\n"
                    "sin / cos ( s \u00b7 g_center ) \u2192 Linear\n(B, N, 128)",
                    GEO, fontsize=10.5)
    connect(ax, b_feat, "bot", b_enc, "top")
    connect(ax, b_peel, "bot", b_pe,  "top")

    b_add = draw_box(ax, 0, 10.15, 5.8, 0.55,
                     "\u2295   neighbor tokens  +  geodesic PE",
                     COLORS["pos"], fontsize=12)
    connect(ax, b_enc, "bot", b_add, "top", dst_x=-1.4)
    connect(ax, b_pe,  "bot", b_add, "top", dst_x=1.4)

    b_cls = draw_box(ax, 0, 9.15, 6.0, 0.70,
                     "Prepend [CLS] token   (PE = 0)\nsequence  (B, 1 + N, 128)",
                     COLORS["cls"], fontsize=11)
    connect(ax, b_add, "bot", b_cls, "top")

    # -- Transformer encoder xL ----------------------------------------
    y_blk, blk_h, bw = 7.50, 2.20, 6.2
    ax.add_patch(FancyBboxPatch(
        (-bw / 2, y_blk - blk_h / 2), bw, blk_h,
        boxstyle="round,pad=0.18", facecolor=COLORS["block_bg"],
        edgecolor=EDGE, linewidth=1.6, linestyle="--", zorder=1))
    ax.text(-bw / 2 - 0.32, y_blk, "Transformer Encoder  \u00d7L",
            fontsize=11.5, fontfamily=FONT, fontweight="bold", rotation=90,
            ha="center", va="center", color="#D32F2F", zorder=4)

    b_sa = draw_box(ax, 0, 8.00, 5.6, 0.60,
                    "LayerNorm \u2192 Multi-Head Self-Attention  \u2295 residual",
                    COLORS["attention"], fontsize=10.5)
    b_ff = draw_box(ax, 0, 7.05, 5.6, 0.60,
                    "LayerNorm \u2192 Feed-Forward MLP  \u2295 residual",
                    COLORS["attention"], fontsize=10.5)
    connect(ax, b_cls, "bot", b_sa, "top")
    connect(ax, b_sa, "bot", b_ff, "top")

    b_ln = draw_box(ax, 0, 5.65, 2.6, 0.50, "LayerNorm", COLORS["norm"], fontsize=11)
    connect(ax, b_ff, "bot", b_ln, "top")

    # -- Read-out ------------------------------------------------------
    b_cls_out = draw_box(ax, -1.9, 4.65, 3.0, 0.65,
                         "CLS output\n(B, 128)", COLORS["cls"], fontsize=10.5)
    b_pool = draw_box(ax, 1.9, 4.65, 3.4, 0.65,
                      "Masked max-pool\n(B, 128)", COLORS["pool"], fontsize=10.5)
    connect(ax, b_ln, "bot", b_cls_out, "top", src_x=-0.6, dst_x=-1.9)
    connect(ax, b_ln, "bot", b_pool,    "top", src_x=0.6,  dst_x=1.9)

    b_cat = draw_box(ax, 0, 3.70, 4.6, 0.50,
                     "Concatenate  \u2192  (B, 256)", COLORS["residual"], fontsize=11)
    connect(ax, b_cls_out, "bot", b_cat, "top", dst_x=-1.0)
    connect(ax, b_pool,    "bot", b_cat, "top", dst_x=1.0)

    b_head = draw_box(ax, 0, 2.75, 5.4, 0.90,
                      "4.  Prediction Head\n"
                      "Linear 256 \u2192 256 \u2192 128 \u2192 1   \u2192   Softplus",
                      COLORS["head"], fontsize=11)
    connect(ax, b_cat, "bot", b_head, "top")

    b_out = draw_box(ax, 0, 1.60, 5.4, 0.85,
                     "Predicted geodesic distance\n"
                     "d ( source \u2192 v )   \u2265 0",
                     COLORS["output"], fontsize=12.5, bold=True)
    connect(ax, b_head, "bot", b_out, "top")

    # -- Valid-mask flow (right gutter, three taps) ---------------------
    arrow(ax, b_mask.right, b_mask.cy, gutter_x, b_mask.cy, color=MASK_C, lw=1.2, style="-")
    arrow(ax, gutter_x, b_mask.cy, gutter_x, b_pool.cy, color=MASK_C, lw=1.2, style="-")
    for box_, lbl in ((b_sort, "invalid \u2192 end"),
                      (b_sa,   "attention mask"),
                      (b_pool, "pooling mask")):
        arrow(ax, gutter_x, box_.cy, box_.right, box_.cy, color=MASK_C, lw=1.2, style="-|>")
        side_label(ax, lbl, gutter_x + 0.08, box_.cy + 0.26, fontsize=9.5)

    # -- Caption -------------------------------------------------------
    ax.text(0, 0.85,
            "g_center \u2014 exact geodesic from v to each neighbor (MMP on the mesh): "
            "sets the neighbor order and the positional encoding, never a learned feature.",
            ha="center", va="center", fontsize=10, fontfamily=FONT, color="#37474F")
    ax.text(0, 0.52,
            "d_source \u2014 geodesic from the Fast-Marching source to each visited neighbor: "
            "the known context the prediction is built from.",
            ha="center", va="center", fontsize=10, fontfamily=FONT, color="#37474F")

    out = "/home/rotem.shezaf/RaDe-GS/models/GaussianPatchTransformer_mesh_geodesic_pe.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


# ═══════════════════════════════════════════════════════════════════════
# Diagram 4 — Mesh track, SIMPLE presentation version (16:9)
#   Two-tone: blue = neighbor features, orange = everything geodesic.
#   No tensor shapes, no numbered steps, no title; transformer collapsed
#   to a single box.  The input is a drawn mesh patch, not a text box.
# ═══════════════════════════════════════════════════════════════════════
FEAT_FILL, FEAT_EDGE = "#BBDEFB", "#1565C0"
GEO_FILL,  GEO_EDGE  = "#FFE0B2", "#E65100"
NEUT_FILL, NEUT_EDGE = "#ECEFF1", "#455A64"
GREY                 = "#78909C"


# ── shared patch-geometry helpers ─────────────────────────────────────
_TH, _PH = np.radians(25.0), np.radians(48.0)      # axonometric view


def _hex_lattice(R):
    """Triangular lattice on hex rings 0..R -> (x, y, ring, triangles)."""
    axial = [(q, r) for q in range(-R, R + 1) for r in range(-R, R + 1)
             if (abs(q) + abs(r) + abs(q + r)) // 2 <= R]
    ring = np.array([(abs(q) + abs(r) + abs(q + r)) // 2 for q, r in axial])
    x = np.array([q + r / 2.0 for q, r in axial])
    y = np.array([r * np.sqrt(3) / 2.0 for q, r in axial])
    return x, y, ring, Triangulation(x, y).triangles


def _patch_height(x, y):
    """Gentle two-bump surface the patch lives on."""
    return (1.25 * np.exp(-((x + 1.1) ** 2 + (y - 1.0) ** 2) / 4.0)
            - 0.95 * np.exp(-((x - 1.7) ** 2 + (y + 1.3) ** 2) / 5.0))


def _axon(P, th=None, ph=None):
    """(N,3) world -> screen u, w and depth (larger = farther from camera).
    `th`/`ph` (degrees) override the default yaw/elevation."""
    P = np.atleast_2d(P)
    t = _TH if th is None else np.radians(th)
    e = _PH if ph is None else np.radians(ph)
    xr = P[:, 0] * np.cos(t) - P[:, 1] * np.sin(t)
    yr = P[:, 0] * np.sin(t) + P[:, 1] * np.cos(t)
    return xr, yr * np.sin(e) + P[:, 2] * np.cos(e), \
        yr * np.cos(e) - P[:, 2] * np.sin(e)


def _rot3(yaw=0.0, pitch=0.0, roll=0.0):
    a, b, c = np.radians([yaw, pitch, roll])
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(c), -np.sin(c)], [0, np.sin(c), np.cos(c)]])
    return Rz @ Ry @ Rx


def _shade_faces(ax, X, Y, P, tris, base_hex="#C2CFD6", lw=0.8, zorder=2,
                 edge="#90A4AE"):
    """Painter-sorted, Lambert-shaded triangles."""
    base = np.array(to_rgb(base_hex))
    light = np.array([-0.35, -0.45, 1.0]); light /= np.linalg.norm(light)
    _, _, d = _axon(P)
    for t in tris[np.argsort(-d[tris].mean(axis=1))]:
        n = np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])
        n = n / (np.linalg.norm(n) + 1e-12)
        shade = 0.68 + 0.36 * max(0.0, abs(float(n @ light)))
        ax.add_patch(Polygon(np.column_stack([X[t], Y[t]]), closed=True,
                             facecolor=np.clip(base * shade, 0, 1),
                             edgecolor=edge, linewidth=lw, zorder=zorder))


def _draw_mesh_patch(ax, cx, cy, half_w, half_h):
    """Curved surface patch: center vertex v, ring neighbors, geodesic paths."""
    halo = dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5)
    lx, ly, ring, tris = _hex_lattice(3)
    P = np.column_stack([lx, ly, _patch_height(lx, ly)])
    pu, pw, _ = _axon(P)

    # fit into the panel rectangle (uniform scale)
    u0, w0 = pu.mean(), pw.mean()
    scale = min(half_w / np.abs(pu - u0).max(), half_h / np.abs(pw - w0).max()) * 0.96
    def to_ax(u, w):
        return cx + (u - u0) * scale, cy + (w - w0) * scale
    vx, vy = to_ax(pu, pw)

    _shade_faces(ax, vx, vy, P, tris)

    # geodesic paths from v along the surface
    center = int(np.argmin(lx ** 2 + ly ** 2))
    targets = [int(np.argmin((lx - a) ** 2 + (ly - b) ** 2))
               for a, b in ((3.0, 0.0), (-1.5, 2.6), (-0.5, -2.6))]
    for k, tgt in enumerate(targets):
        t = np.linspace(0.0, 1.0, 60)
        gx, gy = lx[tgt] * t, ly[tgt] * t
        gu, gw, _ = _axon(np.column_stack([gx, gy, _patch_height(gx, gy)]))
        px, py = to_ax(gu, gw)
        ax.plot(px, py, color=GEO_EDGE, lw=2.6, solid_capstyle="round", zorder=4)
        if k == 0:
            m = int(len(px) * 0.62)
            ax.text(px[m], py[m] - 0.62, "g_center", fontsize=13,
                    fontfamily=FONT, fontweight="bold", color=GEO_EDGE,
                    ha="center", va="center", zorder=7, bbox=halo)

    for r_, sz in ((3, 62), (2, 78), (1, 96)):
        m = ring == r_
        ax.scatter(vx[m], vy[m], s=sz, facecolor=FEAT_FILL, edgecolor=FEAT_EDGE,
                   linewidths=1.3, zorder=5)
    ax.scatter([vx[center]], [vy[center]], s=300, facecolor=GEO_FILL,
               edgecolor=GEO_EDGE, linewidths=2.4, zorder=6)
    ax.text(vx[center] - 0.78, vy[center] + 0.66, "v", fontsize=17,
            fontfamily=FONT, fontweight="bold", color=GEO_EDGE,
            ha="center", va="center", zorder=7, bbox=halo)

    nb = int(np.argmin((lx - 1.5) ** 2 + (ly - 1.75) ** 2))
    ax.annotate("d_source", xy=(vx[nb], vy[nb]),
                xytext=(vx[nb] + 0.55, vy[nb] + 1.15),
                fontsize=13, fontfamily=FONT, fontweight="bold",
                color=FEAT_EDGE, ha="center", va="center", zorder=7, bbox=halo,
                arrowprops=dict(arrowstyle="-", color=FEAT_EDGE, lw=1.3,
                                shrinkA=3, shrinkB=7))


def _patch_thumb(ax, cx, cy, unit, rot=None, scale=1.0, drop_frac=0.0, seed=0):
    """Small shaded patch thumbnail, optionally rotated / scaled / thinned."""
    lx, ly, ring, tris = _hex_lattice(2)
    P = np.column_stack([lx, ly, _patch_height(lx, ly)])
    if rot is not None:
        P = P @ rot.T
    P = P * scale
    u, w, _ = _axon(P)
    X, Y = cx + u * unit, cy + w * unit
    _shade_faces(ax, X, Y, P, tris, lw=0.7)

    keep = np.ones(len(lx), dtype=bool)
    if drop_frac > 0:
        idx = np.where(ring > 0)[0]
        drop = np.random.default_rng(seed).choice(
            idx, size=int(round(drop_frac * len(idx))), replace=False)
        keep[drop] = False
    m = (ring > 0) & keep
    ax.scatter(X[m], Y[m], s=46, facecolor=FEAT_FILL, edgecolor=FEAT_EDGE,
               linewidths=1.1, zorder=5)
    m = (ring > 0) & ~keep
    if m.any():
        ax.scatter(X[m], Y[m], s=46, facecolor="white", edgecolor="#CFD8DC",
                   linewidths=1.1, zorder=5)
    c = ring == 0
    ax.scatter(X[c], Y[c], s=150, facecolor=GEO_FILL, edgecolor=GEO_EDGE,
               linewidths=1.9, zorder=6)
    return X, Y


def draw_mesh_track_simple():
    fig, ax = plt.subplots(figsize=(16, 12.62))
    ax.set_position([0, 0, 1, 1])          # uniform scale, no tight-crop
    ax.set_xlim(0, 26.95)
    ax.set_ylim(-6.1, 15.16)               # y < 0 = the per-patch transform strip
    ax.axis("off")
    fig.patch.set_facecolor("white")

    Y = 8.45                               # trunk height
    Y_TOP, Y_BOT = 12.0, 4.9               # lane heights

    # ── Input: the mesh patch itself ──────────────────────────────────
    _draw_mesh_patch(ax, cx=3.0, cy=Y, half_w=2.6, half_h=5.2)

    # ── Sort by geodesic-from-center ──────────────────────────────────
    b_sort = draw_box(ax, 7.7, Y, 3.3, 3.2,
                      "Sort neighbors by\ngeodesic distance\nfrom v",
                      GEO_FILL, fontsize=14, edge_color=GEO_EDGE, linewidth=2.0)
    arrow(ax, 5.6, Y, b_sort.left, Y, lw=2.0)

    # ── Two lanes ─────────────────────────────────────────────────────
    b_enc = draw_box(ax, 11.95, Y_TOP, 3.7, 3.2, "Neighbor\nencoder  (MLP)",
                     FEAT_FILL, fontsize=15, edge_color=FEAT_EDGE, linewidth=2.0)
    b_pe = draw_box(ax, 11.95, Y_BOT, 3.7, 3.2, "Geodesic\npositional encoding",
                    GEO_FILL, fontsize=15, edge_color=GEO_EDGE, linewidth=2.0)

    ex = 9.7                                     # elbow column
    for y_lane, box in ((Y_TOP, b_enc), (Y_BOT, b_pe)):
        arrow(ax, b_sort.right, Y, ex, Y, lw=2.0, style="-")
        arrow(ax, ex, Y, ex, y_lane, lw=2.0, style="-")
        arrow(ax, ex, y_lane, box.left, y_lane, lw=2.0)

    ax.text(11.95, b_enc.top + 0.48, "xyz  \u00b7  d_source", fontsize=15,
            fontfamily=FONT, fontweight="bold", color=FEAT_EDGE,
            ha="center", va="center")
    ax.text(11.95, b_pe.top + 0.48, "g_center", fontsize=15,
            fontfamily=FONT, fontweight="bold", color=GEO_EDGE,
            ha="center", va="center")

    # ── Merge ⊕ ───────────────────────────────────────────────────────
    mx, mr = 14.45, 0.36
    ax.add_patch(Circle((mx, Y), mr, facecolor="white", edgecolor=NEUT_EDGE,
                        linewidth=2.0, zorder=3))
    ax.text(mx, Y, "\u2295", fontsize=18, fontfamily=FONT, ha="center",
            va="center", zorder=4)
    for y_lane, box in ((Y_TOP, b_enc), (Y_BOT, b_pe)):
        sgn = 1 if y_lane > Y else -1
        arrow(ax, box.right, y_lane, mx, y_lane, lw=2.0, style="-")
        arrow(ax, mx, y_lane, mx, Y + sgn * mr, lw=2.0)

    # ── Transformer ───────────────────────────────────────────────────
    b_tr = draw_box(ax, 17.1, Y, 3.3, 3.6, "Transformer\nEncoder\n\u00d7 L",
                    NEUT_FILL, fontsize=18, bold=True,
                    edge_color=NEUT_EDGE, linewidth=2.2)
    arrow(ax, mx + mr, Y, b_tr.left, Y, lw=2.0)
    ax.text(17.1, b_tr.top + 0.5, "[CLS] + neighbor tokens", fontsize=13,
            fontfamily=FONT, style="italic", color=NEUT_EDGE,
            ha="center", va="center")

    # ── Read-out + output ─────────────────────────────────────────────
    b_head = draw_box(ax, 21.05, Y, 3.6, 3.2,
                      "CLS  +  masked\npooling\n\u2192   MLP head",
                      NEUT_FILL, fontsize=15, edge_color=NEUT_EDGE, linewidth=2.0)
    arrow(ax, b_tr.right, Y, b_head.left, Y, lw=2.0)

    b_out = draw_box(ax, 25.0, Y, 3.3, 3.4,
                     "Predicted\ngeodesic distance\nd ( source \u2192 v )",
                     "#CFD8DC", fontsize=13.5, bold=True,
                     edge_color=NEUT_EDGE, linewidth=2.6)
    arrow(ax, b_head.right, Y, b_out.left, Y, lw=2.2)

    # ── Valid-mask rail (background channel) ──────────────────────────
    rail_y = 1.35
    b_mask = draw_box(ax, 3.0, rail_y, 3.2, 1.1, "valid mask",
                      "#FFFFFF", fontsize=14, text_color=GREY,
                      edge_color=GREY, linewidth=1.6)
    arrow(ax, b_mask.right, rail_y, 21.05, rail_y, color=GREY, lw=1.6, style="-")
    for x_, box, lbl in ((7.7,   b_sort, "invalid \u2192 last"),
                         (17.1,  b_tr,   "attention mask"),
                         (21.05, b_head, "pooling mask")):
        arrow(ax, x_, rail_y, x_, box.bot, color=GREY, lw=1.6)
        ax.text(x_ + 0.22, 2.45, lbl, fontsize=12.5, fontfamily=FONT,
                style="italic", color=GREY, ha="left", va="center")


    # ── Per-patch transforms (band below the pipeline) ────────────────
    ax.add_patch(FancyBboxPatch((0.5, -5.85), 25.95, 5.5,
                                boxstyle="round,pad=0.10", facecolor="#FCFCFD",
                                edgecolor=GREY, linewidth=1.4, linestyle="--",
                                zorder=0))
    ax.text(1.35, -3.1, "per-patch preprocessing", fontsize=14, fontfamily=FONT,
            fontweight="bold", rotation=90, ha="center", va="center", color=GREY)

    ty = -2.75
    thumbs = [
        (6.5,  2.05, dict(rot=_rot3(yaw=42, pitch=0, roll=15)) ,          "patch"),
        (12.3, 2.05, dict(),                                              "PCA rotation"),
        (18.1, 1.40, dict(scale=0.62),                                    "normalization"),
        (23.6, 1.40, dict(scale=0.62, drop_frac=0.45, seed=3),            "dropout"),
    ]
    for (tx, r, kw, label) in thumbs:
        _patch_thumb(ax, tx, ty, 0.85, **kw)
        ax.text(tx, -4.95, label, fontsize=15, fontfamily=FONT,
                ha="center", va="center")
    for (x1, r1, _, _), (x2, r2, _, _) in zip(thumbs, thumbs[1:]):
        arrow(ax, x1 + r1 + 0.30, ty, x2 - r2 - 0.30, ty, lw=2.0)
    ax.text(23.6, -5.48, "training only", fontsize=12, fontfamily=FONT,
            style="italic", color=GREY, ha="center", va="center")

    out = "/home/rotem.shezaf/RaDe-GS/models/GaussianPatchTransformer_mesh_simple.png"
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


# ═══════════════════════════════════════════════════════════════════════
# Diagram 5 — Dataset creation (two tracks: Sphere / TOSCA)
#   Sphere levels come from isotropic resampling, TOSCA levels from
#   butterfly subdivision; both converge on geodesic computation and a
#   split into per-vertex patches.
# ═══════════════════════════════════════════════════════════════════════
# ── real dataset meshes, rendered as legible wireframe icons ──────────
# Coarse levels / display-decimation are chosen so the triangle edges stay
# readable at icon size; the geometry itself is the real thing on disk.
_SPHERE_ROOT = "TrainData/Sphere/mesh_multilevel_iso_log/sphere0"
_CAT_LEVEL = "TrainData/TOSCA/mesh_multilevel/cat0/level_6_v3465/mesh.ply"
_CAT_RAW = "TrainData/TOSCA/matlab/low_res/cat0"          # .vert / .tri (1-based)
_CAT_ROT = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)  # body axis -> screen x
_MESH_CACHE = {}


def _sphere_level(level):
    """Real sphere mesh from the iso_log ladder, e.g. 'level_13_v48'."""
    key = ("sph", level)
    if key not in _MESH_CACHE:
        import trimesh
        m = trimesh.load(f"{_SPHERE_ROOT}/{level}/mesh.ply", process=False)
        _MESH_CACHE[key] = (np.asarray(m.vertices, float), np.asarray(m.faces))
    return _MESH_CACHE[key]


def _cat_mesh(faces, raw=False):
    """Real TOSCA cat0, quadric-decimated to `faces` triangles for legibility."""
    key = ("cat", faces, raw)
    if key not in _MESH_CACHE:
        import open3d as o3d
        if raw:
            V = np.loadtxt(f"{_CAT_RAW}.vert")
            F = np.loadtxt(f"{_CAT_RAW}.tri").astype(int) - 1
        else:
            import trimesh
            m = trimesh.load(_CAT_LEVEL, process=False)
            V, F = np.asarray(m.vertices, float), np.asarray(m.faces)
        d = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V),
                                      o3d.utility.Vector3iVector(F))
        d = d.simplify_quadric_decimation(target_number_of_triangles=int(faces))
        _MESH_CACHE[key] = (np.asarray(d.vertices), np.asarray(d.triangles))
    return _MESH_CACHE[key]


def _cat_geodesic(faces=1400):
    """Cat mesh + graph geodesic from the head vertex (edge-weighted Dijkstra)."""
    key = ("catgeo", faces)
    if key not in _MESH_CACHE:
        import scipy.sparse as sp
        from scipy.sparse.csgraph import dijkstra
        V, F = _cat_mesh(faces)
        E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        w = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
        n = len(V)
        A = sp.coo_matrix((w, (E[:, 0], E[:, 1])), shape=(n, n)).tocsr()
        A = A.maximum(A.T)
        src = int(np.argmin(((V - V.mean(0)) @ _CAT_ROT.T)[:, 0]))   # the head
        _MESH_CACHE[key] = (V, F, dijkstra(A, indices=src, directed=False), src)
    return _MESH_CACHE[key]


def _draw_real_mesh(ax, cx, cy, V, F, half, rot=None, th=None, ph=None,
                    lw=0.6, fill=FEAT_FILL, edge=FEAT_EDGE, values=None,
                    cmap="turbo", zorder=2, vrange=None, value_edge="none",
                    marks=None):
    """Painter-sorted, Lambert-shaded render of a real mesh.  `half` is the
    half-extent of the LARGER screen dimension.  Returns the projected (X, Y).
    `values` (per vertex) colour the faces over `vrange` (default: own min/max)
    with `value_edge` wireframe; `marks` (M,3) world points are drawn as dots
    when not occluded by the mesh."""
    V = np.asarray(V, float)
    mu = V.mean(0)
    P = V - mu
    if rot is not None:
        P = P @ rot.T
    norm = np.abs(P).max()
    P = P / norm
    u, w, d = _axon(P, th, ph)
    s = half / max(np.abs(u).max(), np.abs(w).max())
    X, Y = cx + u * s, cy + w * s

    Fo = F[np.argsort(-d[F].mean(1))]
    n = np.cross(P[Fo[:, 1]] - P[Fo[:, 0]], P[Fo[:, 2]] - P[Fo[:, 0]])
    n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    light = np.array([-0.35, -0.45, 1.0]); light /= np.linalg.norm(light)
    shade = 0.72 + 0.32 * np.abs(n @ light)
    if values is not None:
        v = values[Fo].mean(1)
        lo, hi = (v.min(), v.max()) if vrange is None else vrange
        v = np.clip((v - lo) / max(float(hi - lo), 1e-12), 0, 1)
        cols = np.clip(plt.get_cmap(cmap)(v)[:, :3] * (0.80 + 0.20 * shade[:, None]), 0, 1)
        edge = value_edge
    else:
        cols = np.clip(np.array(to_rgb(fill))[None] * shade[:, None], 0, 1)
    ax.add_collection(PolyCollection(np.stack([X[Fo], Y[Fo]], axis=-1),
                                     facecolors=cols, edgecolors=edge,
                                     linewidths=lw, zorder=zorder))

    if marks is not None:
        M = (np.atleast_2d(marks) - mu)
        if rot is not None:
            M = M @ rot.T
        mu_, mw, md = _axon(M / norm, th, ph)
        mx, my = cx + mu_ * s, cy + mw * s
        tri = np.stack([X[F], Y[F]], axis=-1)                     # (T,3,2)
        for px, py, pd in zip(mx, my, md):
            # screen-space barycentrics -> depth of the front-most covering face
            a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
            den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
            den = np.where(np.abs(den) < 1e-15, np.nan, den)
            l1 = ((b[:, 1] - c[:, 1]) * (px - c[:, 0]) + (c[:, 0] - b[:, 0]) * (py - c[:, 1])) / den
            l2 = ((c[:, 1] - a[:, 1]) * (px - c[:, 0]) + (a[:, 0] - c[:, 0]) * (py - c[:, 1])) / den
            l3 = 1 - l1 - l2
            inside = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
            if inside.any():
                dz = (l1 * d[F[:, 0]] + l2 * d[F[:, 1]] + l3 * d[F[:, 2]])[inside]
                if pd > np.nanmin(dz) + 0.05:
                    continue                                       # hidden behind the mesh
            ax.scatter([px], [py], s=55, facecolor="white", edgecolor="black",
                       linewidths=1.3, zorder=zorder + 5)
    return X, Y


def _draw_sphere_points(ax, cx, cy, r, V, s=30, zorder=5):
    """Front-hemisphere vertices of a sphere drawn as dots (no faces)."""
    P = np.asarray(V, float)
    P = P / np.linalg.norm(P, axis=1, keepdims=True)
    u, w, d = _axon(P)
    ax.add_patch(Circle((cx, cy), r, facecolor="none", edgecolor="#CFD8DC",
                        linewidth=1.2, zorder=zorder - 1))
    m = d < 0.05
    ax.scatter(cx + u[m] * r, cy + w[m] * r, s=s, facecolor=FEAT_FILL,
               edgecolor=FEAT_EDGE, linewidths=1.0, zorder=zorder)


def _random_sphere_points(n=110, seed=3):
    P = np.random.default_rng(seed).normal(size=(n, 3))
    return P / np.linalg.norm(P, axis=1, keepdims=True)


def draw_dataset_creation():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_position([0, 0, 1, 1])
    ax.set_xlim(0, 26.95)
    ax.set_ylim(0, 15.16)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    Y_SPH, Y_TOS, Y_WRAP, Y_PATCH = 12.7, 8.8, 4.2, 2.1
    CAP_S, CAP_T = 11.05, 7.1

    def caption(x, y, text, size=13, color="black"):
        ax.text(x, y, text, fontsize=size, fontfamily=FONT, fontweight="bold",
                color=color, ha="center", va="center")

    # ═══ Sphere: sample vertices isotropically, THEN triangulate ═══
    _draw_sphere_points(ax, 1.9, Y_SPH, 0.95, _random_sphere_points(110))
    caption(1.9, CAP_S, "random points")
    b_smp = draw_box(ax, 5.4, Y_SPH, 3.5, 1.8, "isotropic vertex\nsampling",
                     FEAT_FILL, fontsize=13, edge_color=FEAT_EDGE, linewidth=2.0)
    _draw_sphere_points(ax, 8.8, Y_SPH, 0.95, _sphere_level("level_11_v110")[0])
    caption(8.8, CAP_S, "isotropic vertices")
    b_tri = draw_box(ax, 12.3, Y_SPH, 3.5, 1.8, "triangulate\n(convex hull)",
                     FEAT_FILL, fontsize=13, edge_color=FEAT_EDGE, linewidth=2.0)
    _draw_real_mesh(ax, 16.0, Y_SPH, *_sphere_level("level_13_v48"), 0.85, lw=0.8)
    _draw_real_mesh(ax, 18.4, Y_SPH, *_sphere_level("level_10_v166"), 1.05, lw=0.6)
    caption(17.2, CAP_S, "levels", color="#37474F")
    b_fps_s = draw_box(ax, 22.0, Y_SPH, 3.4, 1.8, "FPS sources\non each level",
                       GEO_FILL, fontsize=12.5, edge_color=GEO_EDGE, linewidth=2.0)
    b_ana = draw_box(ax, 25.5, Y_SPH, 2.7, 1.8, "analytic\ngeodesic",
                     GEO_FILL, fontsize=12.5, edge_color=GEO_EDGE, linewidth=2.0)
    for x1, x2 in ((2.85, b_smp.left), (b_smp.right, 7.85), (9.75, b_tri.left),
                   (b_tri.right, 15.15), (19.45, b_fps_s.left),
                   (b_fps_s.right, b_ana.left)):
        arrow(ax, x1, Y_SPH, x2, Y_SPH, lw=2.0)

    # ═══ TOSCA: butterfly -> fine level -> FPS -> VTP -> decimate ═══
    _draw_real_mesh(ax, 2.3, Y_TOS, *_cat_mesh(350, raw=True), 1.50,
                    rot=_CAT_ROT, th=30, ph=22, lw=0.5)
    caption(2.3, CAP_T, "raw TOSCA scan")
    b_but = draw_box(ax, 6.0, Y_TOS, 3.3, 1.8, "butterfly\nsubdivision",
                     FEAT_FILL, fontsize=13, edge_color=FEAT_EDGE, linewidth=2.0)
    _draw_real_mesh(ax, 9.6, Y_TOS, *_cat_mesh(1900), 1.50,
                    rot=_CAT_ROT, th=30, ph=22, lw=0.3)
    caption(9.6, CAP_T, "fine level")
    b_fps_t = draw_box(ax, 13.3, Y_TOS, 3.0, 1.8, "FPS sources",
                       GEO_FILL, fontsize=13, edge_color=GEO_EDGE, linewidth=2.0)
    b_vtp = draw_box(ax, 17.5, Y_TOS, 3.7, 1.8, "exact geodesic\n(VTP)",
                     GEO_FILL, fontsize=13, edge_color=GEO_EDGE, linewidth=2.0)
    b_dec = draw_box(ax, 23.0, Y_TOS, 5.6, 1.8,
                     "quadric decimation\n\u2192 coarser levels",
                     FEAT_FILL, fontsize=13, edge_color=FEAT_EDGE, linewidth=2.0)
    for x1, x2 in ((3.85, b_but.left), (b_but.right, 8.15), (11.15, b_fps_t.left),
                   (b_fps_t.right, b_vtp.left), (b_vtp.right, b_dec.left)):
        arrow(ax, x1, Y_TOS, x2, Y_TOS, lw=2.0)
    _draw_real_mesh(ax, 21.65, 6.05, *_cat_mesh(700), 1.45,
                    rot=_CAT_ROT, th=30, ph=22, lw=0.45)
    _draw_real_mesh(ax, 24.45, 6.05, *_cat_mesh(300), 1.15,
                    rot=_CAT_ROT, th=30, ph=22, lw=0.5)
    ax.text(23.0, 4.95, "geodesic transferred to every level", fontsize=11.5,
            fontfamily=FONT, style="italic", color=GEO_EDGE, ha="center", va="center")

    # ═══ wrap: both lanes drop into the patch row ═══
    arrow(ax, 26.5, b_ana.bot, 26.5, Y_WRAP, lw=2.0, style="-")
    arrow(ax, b_dec.cx, b_dec.bot, b_dec.cx, Y_WRAP, lw=2.0, style="-")
    arrow(ax, 26.5, Y_WRAP, 1.8, Y_WRAP, lw=2.0, style="-")
    arrow(ax, 1.8, Y_WRAP, 1.8, Y_PATCH, lw=2.0, style="-")

    # ═══ patch row ═══
    b_ext = draw_box(ax, 6.2, Y_PATCH, 5.2, 1.9,
                     "sample vertices\n\u2192 one patch each",
                     NEUT_FILL, fontsize=13.5, edge_color=NEUT_EDGE, linewidth=2.0)
    b_gc = draw_box(ax, 14.4, Y_PATCH, 6.0, 1.9,
                    "geodesic from center\nto every neighbor",
                    GEO_FILL, fontsize=13.5, edge_color=GEO_EDGE, linewidth=2.0)
    arrow(ax, 1.8, Y_PATCH, b_ext.left, Y_PATCH, lw=2.0)
    arrow(ax, b_ext.right, Y_PATCH, b_gc.left, Y_PATCH, lw=2.0)
    _patch_thumb(ax, 21.6, Y_PATCH + 0.3, 0.66)
    caption(21.6, 0.5, "training patch")
    arrow(ax, b_gc.right, Y_PATCH, 19.9, Y_PATCH, lw=2.0)

    out = "/home/rotem.shezaf/RaDe-GS/models/GeodesicDataset_creation.png"
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


# ── standalone icons of the dataset-creation figure (DIY diagrams) ────
_ASSET_DIR = "/home/rotem.shezaf/RaDe-GS/models/diagram_assets"
_ASSET_IN_PER_UNIT = 16 / 26.95      # same physical scale as GeodesicDataset_creation.png


def _save_asset(name, draw, margin=0.15, tight=False):
    """Draw one icon at the origin, crop to its extent, save transparent PNG+SVG.
    `draw(ax)` returns the screen (X, Y) of everything it drew; `tight` also
    grows the crop to any text that sticks out of that extent."""
    import os
    fig = plt.figure()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    X, Y = draw(ax)
    x0, x1 = float(np.min(X)) - margin, float(np.max(X)) + margin
    y0, y1 = float(np.min(Y)) - margin, float(np.max(Y)) + margin
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    fig.set_size_inches((x1 - x0) * _ASSET_IN_PER_UNIT, (y1 - y0) * _ASSET_IN_PER_UNIT)
    os.makedirs(_ASSET_DIR, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(f"{_ASSET_DIR}/{name}.{ext}", dpi=600, transparent=True,
                    **(dict(bbox_inches="tight", pad_inches=0.03) if tight else {}))
    plt.close(fig)
    print(f"Saved {name}.png/.svg")
    return name


def _gdist(V, F, src):
    import gdist
    return gdist.compute_gdist(np.ascontiguousarray(V, np.float64),
                               np.ascontiguousarray(F, np.int32),
                               source_indices=np.asarray(src, np.int32))


def _fps_sources(V, F, k=5):
    """Geodesic farthest-point sampling (exact gdist), seeded at the vertex
    farthest from the centroid."""
    src = [int(np.argmax(np.linalg.norm(V - V.mean(0), axis=1)))]
    d = _gdist(V, F, src[:1])
    for _ in range(k - 1):
        src.append(int(np.argmax(d)))
        d = np.minimum(d, _gdist(V, F, src[-1:]))
    return np.array(src)


def _transfer_to_level(Vf, Ff, gf, Vc):
    """Closest point on the finest surface -> barycentric interpolation of gf."""
    import trimesh
    fine = trimesh.Trimesh(Vf, Ff, process=False)
    closest, _, tid = fine.nearest.on_surface(Vc)
    bary = trimesh.triangles.points_to_barycentric(Vf[Ff[tid]], closest)
    return (bary * gf[Ff[tid]]).sum(1)


def _geodesic_heatmap_assets(k=5):
    """Finest level: FPS k sources + exact geodesic (distance to the nearest
    source); coarser levels get it by barycentric transfer.  Wireframe heatmap,
    sources as white dots, one shared colour range per shape."""
    import trimesh
    saved = []
    wire = (0.10, 0.14, 0.16, 0.45)
    cat = dict(rot=_CAT_ROT, th=30, ph=22)
    shapes = (
        ("tosca_cat0_geo", 1.5, cat, 0.15,
         [("fine_level", _cat_mesh(1900), 0.3),
          ("coarse_1_f1100", _cat_mesh(1100), 0.4),
          ("coarse_2_f700", _cat_mesh(700), 0.45),
          ("coarse_3_f450", _cat_mesh(450), 0.5),
          ("coarse_4_f250", _cat_mesh(250), 0.55)]),
        ("sphere_geo", 1.0, {}, 0.15,
         [(l, _sphere_level(l), w) for l, w in
          (("level_8_v379", 0.45), ("level_10_v166", 0.6), ("level_12_v73", 0.75),
           ("level_14_v32", 0.85), ("level_16_v14", 0.9))]),
    )
    for prefix, half, view, margin, levels in shapes:
        (_, (Vf, Ff), _) = levels[0]
        src = _fps_sources(Vf, Ff, k)
        gf = _gdist(Vf, Ff, src)
        assert np.isfinite(gf).all(), f"{prefix}: unreachable vertices on finest level"
        S = Vf[src]
        vrange = (0.0, float(gf.max()))
        for name, (V, F), lw in levels:
            g = gf if V is Vf else _transfer_to_level(Vf, Ff, gf, V)
            marks = S if V is Vf else trimesh.Trimesh(V, F, process=False).nearest.on_surface(S)[0]
            if prefix == "sphere_geo":      # check against the analytic great-circle distance
                ana = np.arccos(np.clip((V / np.linalg.norm(V, axis=1, keepdims=True))
                                        @ (S / np.linalg.norm(S, axis=1, keepdims=True)).T,
                                        -1, 1)).min(1)
                print(f"  {name}: max |geo - analytic| = {np.abs(g - ana).max():.4f} "
                      f"(max d = {ana.max():.3f})")
            saved.append(_save_asset(
                f"{prefix}_{name}",
                lambda ax, V=V, F=F, g=g, m=marks, w=lw: _draw_real_mesh(
                    ax, 0, 0, V, F, half, lw=w, values=g, vrange=vrange,
                    value_edge=wire, marks=m, **view),
                margin=margin))

    def cbar(ax):
        grad = np.linspace(0, 1, 256)[None]
        ax.imshow(grad, cmap="turbo", extent=(0, 3, 0, 0.18), aspect="auto")
        ax.text(0, -0.12, "0", fontsize=11, fontfamily=FONT, ha="center", va="top")
        ax.text(3, -0.12, "max", fontsize=11, fontfamily=FONT, ha="center", va="top")
        ax.text(1.5, 0.30, "geodesic distance", fontsize=11,
                fontfamily=FONT, ha="center", va="bottom")
        return np.array([-0.25, 3.4]), np.array([-0.4, 0.55])
    saved.append(_save_asset("colorbar_turbo_geodesic", cbar, margin=0.0))
    return saved


# ── per-patch processing steps (the training_patch lattice, R=2) ──────
_AX_COLS = ("#C62828", "#2E7D32", "#1A237E")          # PC1/x, PC2/y, PC3/z
_PATCH_SOURCE = np.array([-7.0, -3.5, 0.0])          # far-away source -> d_source


def _patch_lattice(R=2):
    lx, ly, ring, tris = _hex_lattice(R)
    return lx, ly, ring, tris, np.column_stack([lx, ly, _patch_height(lx, ly)])


def _proj(P, unit):
    u, w, _ = _axon(P)
    return u * unit, w * unit


def _dots(ax, X, Y, m, face=FEAT_FILL, edge=FEAT_EDGE, s=46, lw=1.1, z=5, **kw):
    if np.any(m):
        ax.scatter(X[m], Y[m], s=s, facecolor=face, edgecolor=edge,
                   linewidths=lw, zorder=z, **kw)


def _center_dot(ax, X, Y, ring):
    c = ring == 0
    ax.scatter(X[c], Y[c], s=150, facecolor=GEO_FILL, edgecolor=GEO_EDGE,
               linewidths=1.9, zorder=6)


def _tag(ax, x, y, text, color="black", size=11, ha="center", va="center", **kw):
    ax.text(x, y, text, fontsize=size, fontfamily=FONT, fontweight="bold",
            color=color, ha=ha, va=va, zorder=9,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2), **kw)


def _tip_tag(ax, tip, text, color, size=11, gap=0.12):
    """Label just beyond an arrow tip, anchored away from the arrow."""
    d = np.array(tip) / (np.linalg.norm(tip) + 1e-9)
    ha = "left" if d[0] > 0.35 else "right" if d[0] < -0.35 else "center"
    va = "bottom" if d[1] > 0.35 else "top" if d[1] < -0.35 else "center"
    _tag(ax, tip[0] + gap * d[0], tip[1] + gap * d[1], text, color=color,
         size=size, ha=ha, va=va)


def _arrow3(ax, a, b, unit, color, lw=2.2):
    (x1, x2), (y1, y2) = _proj(np.array([a, b]), unit)
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=8,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                shrinkA=0, shrinkB=0, mutation_scale=13))
    return x2, y2


def _surface_curve(fn_xy, unit):
    """Lift a (x, y) curve onto the patch height field and project it."""
    x, y = fn_xy
    return _proj(np.column_stack([x, y, _patch_height(x, y)]), unit)


def _patch_step_assets(unit=0.66):
    """Images of the per-patch steps: geodesic from center, PCA before/after,
    Stage-1 / Stage-2 normalization and r1_min dropout.  Each is saved plain
    and `_labeled`."""
    from matplotlib.path import Path as MPath
    from scipy.spatial import ConvexHull
    lx, ly, ring, tris, P = _patch_lattice(2)
    nb = ring > 0
    d_src = np.linalg.norm(P - _PATCH_SOURCE, axis=1)          # geodesic from the source
    E = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e_mean = float(np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1).mean())
    cmap = plt.get_cmap("turbo")
    saved = []

    def shade(ax, Q, lw=0.7):
        X, Y = _proj(Q, unit)
        _shade_faces(ax, X, Y, Q, tris, lw=lw)
        return X, Y

    # 1. geodesic from the center to every neighbor ------------------
    def geo_center(ax, labeled):
        X, Y = shade(ax, P)
        t = np.linspace(0, 1, 50)
        for i in np.where(nb)[0]:
            cx_, cy_ = _surface_curve((lx[i] * t, ly[i] * t), unit)
            ax.plot(cx_, cy_, color=GEO_EDGE, lw=1.8, solid_capstyle="round", zorder=4)
        _dots(ax, X, Y, nb)
        _center_dot(ax, X, Y, ring)
        if labeled:
            i = int(np.argmin((lx - 2.0) ** 2 + (ly - 0.0) ** 2))
            mx, my = _surface_curve((np.array([lx[i] * 0.55]), np.array([ly[i] * 0.55])), unit)
            _tag(ax, mx[0], my[0] - 0.28, "g_center", color=GEO_EDGE)
            c = ring == 0
            _tag(ax, X[c][0] - 0.35, Y[c][0] + 0.32, "v", color=GEO_EDGE, size=13)
        return X, Y

    # 2/3. PCA canonical rotation -------------------------------------
    rot = _rot3(yaw=60, pitch=-45, roll=30)              # ~47 deg tilt, all PCs visible
    Pr = (P - P.mean(0)) @ rot.T
    lam, V = np.linalg.eigh(np.cov(Pr.T))
    V = V[:, np.argsort(lam)[::-1]]                   # columns = PC1, PC2, PC3
    for k in range(3):                                # draw each PC toward the viewer / up
        u_, w_, dz = _axon(V[:, k][None] * 1.0)
        if (k == 2 and w_[0] < 0) or (k < 2 and u_[0] + w_[0] < 0):
            V[:, k] *= -1
    Pa = Pr @ V                                       # aligned: PC1->x, PC2->y, PC3->z
    if np.linalg.det(V) < 0:
        Pa[:, 2] *= -1
    lens = (2.0, 1.5, 1.1)

    def pca(ax, Q, axes, names, labeled):
        X, Y = shade(ax, Q)
        _dots(ax, X, Y, nb)
        _center_dot(ax, X, Y, ring)
        tips = []
        for k in range(3):
            tip = _arrow3(ax, np.zeros(3), axes[k] * lens[k], unit, _AX_COLS[k])
            tips.append(tip)
            if labeled:
                _tip_tag(ax, tip, names[k], _AX_COLS[k], size=10.5)
        T = np.array(tips)
        return np.r_[X, T[:, 0]], np.r_[Y, T[:, 1]]

    # 4. dropout with the r1_min rule (drop only d_source > r1_min) ----
    r1_min = float(d_src[ring == 1].min())
    protected = nb & (d_src <= r1_min)
    eligible = np.where(nb & (d_src > r1_min))[0]
    dropped = np.zeros(len(P), bool)
    dropped[np.random.default_rng(3).choice(eligible, size=len(eligible) // 2,
                                            replace=False)] = True
    kept = nb & ~protected & ~dropped

    def iso_line(ax, level):
        """d_source == level on the surface, clipped to the patch hull."""
        gx, gy = np.meshgrid(np.linspace(-2.2, 2.2, 400), np.linspace(-2.0, 2.0, 400))
        gd = np.linalg.norm(np.stack([gx, gy, _patch_height(gx, gy)], -1) - _PATCH_SOURCE, axis=-1)
        cs = plt.figure().add_subplot().contour(gx, gy, gd, levels=[level])
        segs = cs.allsegs[0]
        plt.close(cs.axes.figure)
        hull = MPath(np.column_stack([lx, ly])[ConvexHull(np.column_stack([lx, ly])).vertices])
        for seg in segs:
            seg = seg[hull.contains_points(seg)]
            if len(seg) > 1:
                cx_, cy_ = _surface_curve((seg[:, 0], seg[:, 1]), unit)
                ax.plot(cx_, cy_, color="#2E7D32", lw=1.8, ls=(0, (4, 2.5)), zorder=4)
                yield cx_, cy_

    def dropout(ax, labeled):
        X, Y = shade(ax, P)
        lines = list(iso_line(ax, r1_min))
        _dots(ax, X, Y, kept)
        _dots(ax, X, Y, dropped, face="white", edge="#B0BEC5")
        _dots(ax, X, Y, protected, face="#C8E6C9", edge="#2E7D32", lw=1.6)
        _center_dot(ax, X, Y, ring)
        if labeled:
            j = np.where(protected)[0][np.argmin(X[protected])]
            _tag(ax, X[j] - 0.55, Y[j] - 0.05, "kept\n(≤ r1_min)", color="#2E7D32", size=9.5)
            j = np.where(dropped)[0][np.argmax(X[dropped])]
            _tag(ax, X[j] + 0.62, Y[j], "dropped", color=GREY, size=9.5)
            if lines:
                cx_, cy_ = lines[0]
                k = int(np.argmax(cy_))
                _tag(ax, cx_[k] + 0.15, cy_[k] + 0.25, "d_source = r1_min",
                     color="#2E7D32", size=9.5)
        return X, Y

    # 5/6. normalization ----------------------------------------------
    d1 = (d_src - d_src[nb].min()) / e_mean               # Stage 1: shift + mean-edge scale
    d2 = d1 / d1[nb].max()                                  # Stage 2: / max distance -> [0, 1]

    def colored(ax, Q, vals):
        X, Y = shade(ax, Q)
        m = np.where(nb)[0]
        ax.scatter(X[m], Y[m], s=52, c=cmap(vals[m]), edgecolors="black",
                   linewidths=0.8, zorder=5)
        _center_dot(ax, X, Y, ring)
        return X, Y

    def stage1(ax, labeled):
        X, Y = colored(ax, P, d1 / d1[nb].max())
        # scale bar: one mean edge length, drawn along the screen x axis (exact length)
        bx0, by = X.min() + 0.05, Y.min() - 0.35
        bl = e_mean * unit
        ax.plot([bx0, bx0 + bl], [by, by], color="black", lw=2.0, zorder=6,
                solid_capstyle="butt")
        for xx in (bx0, bx0 + bl):
            ax.plot([xx, xx], [by - 0.07, by + 0.07], color="black", lw=2.0, zorder=6)
        if labeled:
            ax.text(bx0 + bl + 0.12, by, "1 = mean edge length", fontsize=9.5,
                    fontfamily=FONT, va="center", ha="left")
            j = np.where(nb)[0][np.argmin(d1[nb])]
            _tag(ax, X[j] - 0.2, Y[j] - 0.12, "0  (min_input)", size=9.5, ha="right", va="top")
        return np.r_[X, bx0, bx0 + bl], np.r_[Y, by - 0.1, by]

    s2 = 1.0 / (d1[nb].max() * e_mean)                      # xyz: / e_mean, / max_dist
    P2 = (P - P[nb].mean(0)) * s2
    u2 = unit / s2 * 0.5                                    # draw the normalized patch at a legible size

    def stage2(ax, labeled):
        X, Y = shade_scaled(ax, P2, u2)
        m = np.where(nb)[0]
        ax.scatter(X[m], Y[m], s=52, c=cmap(d2[m]), edgecolors="black",
                   linewidths=0.8, zorder=5)
        _center_dot(ax, X, Y, ring)
        # dashed [-1, 1]^3 box + unit axes at the origin (= neighbor mean)
        cube = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
        cu, cw = _proj(cube, u2)
        for a in range(8):
            for b in range(a + 1, 8):
                if np.sum(cube[a] != cube[b]) == 1:
                    ax.plot([cu[a], cu[b]], [cw[a], cw[b]], color="#90A4AE", lw=1.0,
                            ls=(0, (3, 2.5)), zorder=1)
        for k, nm in enumerate(("x", "y", "z")):
            tip = _arrow3(ax, np.zeros(3), np.eye(3)[k], u2, _AX_COLS[k], lw=1.8)
            if labeled:
                _tip_tag(ax, tip, nm, _AX_COLS[k], size=10)
        if labeled:
            j0 = np.where(nb)[0][np.argmin(d2[nb])]
            j1 = np.where(nb)[0][np.argmax(d2[nb])]
            _tag(ax, X[j0] - 0.12, Y[j0] - 0.08, "0", size=9.5, ha="right", va="top")
            _tag(ax, X[j1] + 0.12, Y[j1] + 0.08, "1", size=9.5, ha="left", va="bottom")
            _tag(ax, cu.max() - 0.15, cw.min() + 0.1, "[−1, 1]³", color=GREY, size=9.5)
        return np.r_[X, cu], np.r_[Y, cw]

    def shade_scaled(ax, Q, u):
        X, Y = _proj(Q, u)
        _shade_faces(ax, X, Y, Q, tris, lw=0.7)
        return X, Y

    jobs = (
        ("patch_geodesic_from_center", geo_center),
        ("patch_pca_before", lambda ax, l: pca(ax, Pr, V.T, ("PC1", "PC2", "PC3"), l)),
        ("patch_pca_after", lambda ax, l: pca(ax, Pa, np.eye(3), ("x = PC1", "y = PC2", "z = PC3"), l)),
        ("patch_norm_stage1", stage1),
        ("patch_norm_stage2", stage2),
        ("patch_dropout_r1min", dropout),
    )
    for name, fn in jobs:
        for labeled in (False, True):
            saved.append(_save_asset(name + ("_labeled" if labeled else ""),
                                     lambda ax, f=fn, l=labeled: f(ax, l), tight=True))

    def cbar(ax):
        grad = np.linspace(0, 1, 256)[None]
        ax.imshow(grad, cmap="turbo", extent=(0, 3, 0, 0.18), aspect="auto")
        ax.text(0, -0.12, "0", fontsize=11, fontfamily=FONT, ha="center", va="top")
        ax.text(3, -0.12, "1", fontsize=11, fontfamily=FONT, ha="center", va="top")
        ax.text(1.5, 0.30, "normalized d_source", fontsize=11,
                fontfamily=FONT, ha="center", va="bottom")
        return np.array([-0.25, 3.25]), np.array([-0.4, 0.55])
    saved.append(_save_asset("colorbar_turbo_dsource_normalized", cbar, margin=0.0))
    return saved


def draw_dataset_assets():
    """Every icon of the dataset-creation figure as its own image, so the
    diagram can be rebuilt by hand (PowerPoint / draw.io / Inkscape)."""
    saved = []

    def sphere_pts(ax, r=0.95):
        _draw_sphere_points(ax, 0, 0, r, _sphere_level("level_11_v110")[0])
        return np.array([-r, r]), np.array([-r, r])
    saved.append(_save_asset("sphere_isotropic_vertices_v110", sphere_pts))

    # coarse enough that triangle edges stay readable at icon size
    for level, lw in (("level_16_v14", 0.9), ("level_14_v32", 0.85),
                      ("level_12_v73", 0.75), ("level_10_v166", 0.6),
                      ("level_8_v379", 0.45)):
        saved.append(_save_asset(
            f"sphere_{level}",
            lambda ax, l=level, w=lw: _draw_real_mesh(ax, 0, 0, *_sphere_level(l), 1.0, lw=w),
            margin=0.03))

    cat = dict(rot=_CAT_ROT, th=30, ph=22)
    for name, V_F, lw in (
            ("tosca_cat0_raw_scan", _cat_mesh(350, raw=True), 0.5),
            ("tosca_cat0_fine_level", _cat_mesh(1900), 0.3),
            ("tosca_cat0_coarse_1_f1100", _cat_mesh(1100), 0.4),
            ("tosca_cat0_coarse_2_f700", _cat_mesh(700), 0.45),
            ("tosca_cat0_coarse_3_f450", _cat_mesh(450), 0.5),
            ("tosca_cat0_coarse_4_f250", _cat_mesh(250), 0.55)):
        saved.append(_save_asset(
            name, lambda ax, vf=V_F, w=lw: _draw_real_mesh(ax, 0, 0, *vf, 1.5, lw=w, **cat),
            margin=0.03))

    saved.append(_save_asset("training_patch",
                             lambda ax: _patch_thumb(ax, 0, 0, 0.66)))
    saved += _geodesic_heatmap_assets()
    saved += _patch_step_assets()

    with open(f"{_ASSET_DIR}/README.md", "w") as f:
        f.write("# Dataset-creation diagram assets\n\n"
                "Transparent, tightly cropped icons (PNG @600 dpi + SVG) of\n"
                "`models/GeodesicDataset_creation.png`, drawn at the same physical\n"
                "scale. Regenerate: `python models/generate_architecture_diagrams.py assets`\n"
                "(run from the repo root).\n\n"
                "Sources: sphere = `TrainData/Sphere/mesh_multilevel_iso_log/sphere0`;\n"
                "cat = `TrainData/TOSCA/matlab/low_res/cat0` (raw) and\n"
                "`TrainData/TOSCA/mesh_multilevel/cat0/level_6_v3465`, quadric-decimated\n"
                "to the face count in the name (`f<N>`) so edges stay legible.\n\n"
                + "".join(f"- `{n}`\n" for n in saved))
    print(f"Saved {len(saved)} assets to {_ASSET_DIR}")


# ═══════════════════════════════════════════════════════════════════════
# Diagram 6 — The whole mesh pipeline, data to evaluation
# ═══════════════════════════════════════════════════════════════════════
def curved_arrow(ax, x1, y1, x2, y2, rad=0.4, color=EDGE, lw=1.8):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                shrinkA=0, shrinkB=0,
                                connectionstyle=f"arc3,rad={rad}"), zorder=3)


def draw_full_pipeline():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_position([0, 0, 1, 1])
    ax.set_xlim(0, 26.95)
    ax.set_ylim(0, 15.16)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    Y, Y_EV = 10.3, 3.5

    def caption(x, y, text, size=14, color="black"):
        ax.text(x, y, text, fontsize=size, fontfamily=FONT, fontweight="bold",
                color=color, ha="center", va="center")

    # ── 1. the meshes ─────────────────────────────────────────────────
    _draw_real_mesh(ax, 2.5, 12.2, *_sphere_level("level_10_v166"), 1.15, lw=0.6)
    _draw_real_mesh(ax, 2.5, 8.9, *_cat_mesh(700), 1.45,
                    rot=_CAT_ROT, th=30, ph=22, lw=0.45)
    caption(2.5, 7.0, "meshes at many\nresolutions")

    # ── 2. ground truth ───────────────────────────────────────────────
    b_gt = draw_box(ax, 7.3, Y, 3.8, 2.8, "geodesic\nground truth",
                    GEO_FILL, fontsize=15, edge_color=GEO_EDGE, linewidth=2.0)
    arrow(ax, 4.2, Y, b_gt.left, Y, lw=2.0)

    # ── 3. patches ────────────────────────────────────────────────────
    _patch_thumb(ax, 11.6, Y + 0.3, 0.60)
    caption(11.6, 7.9, "training patches")
    arrow(ax, b_gt.right, Y, 10.2, Y, lw=2.0)

    # ── 4. the model ──────────────────────────────────────────────────
    b_tr = draw_box(ax, 16.2, Y, 3.8, 2.8, "Transformer",
                    NEUT_FILL, fontsize=16, bold=True,
                    edge_color=NEUT_EDGE, linewidth=2.2)
    ax.text(16.2, b_tr.bot - 0.55, "one distance per patch", fontsize=12,
            fontfamily=FONT, style="italic", color=NEUT_EDGE,
            ha="center", va="center")
    arrow(ax, 13.15, Y, b_tr.left, Y, lw=2.0)

    # ── 5. Fast Marching (the model runs inside the loop) ─────────────
    b_fm = draw_box(ax, 20.9, Y, 4.2, 2.8, "Fast Marching\npropagation",
                    NEUT_FILL, fontsize=15, edge_color=NEUT_EDGE, linewidth=2.2)
    arrow(ax, b_tr.right, Y, b_fm.left, Y, lw=2.0)
    curved_arrow(ax, b_fm.right - 0.5, b_fm.top, b_fm.left + 0.5, b_fm.top,
                 rad=0.55, lw=1.8)
    ax.text(20.9, b_fm.top + 1.5, "wavefront advances", fontsize=12.5,
            fontfamily=FONT, style="italic", color=EDGE,
            ha="center", va="center")

    # ── 6. the predicted field ────────────────────────────────────────
    _cV, _cF, _cD, _cS = _cat_geodesic(1600)
    _gx, _gy = _draw_real_mesh(ax, 25.0, Y + 0.4, _cV, _cF, 1.55, rot=_CAT_ROT,
                               th=30, ph=22, lw=0.0, values=_cD, cmap="turbo")
    ax.scatter([_gx[_cS]], [_gy[_cS]], s=70, facecolor="white",
               edgecolor="black", linewidths=1.5, zorder=6)
    caption(25.0, 8.5, "predicted\ndistance field")
    arrow(ax, b_fm.right, Y, 23.6, Y, lw=2.0)

    # ── 7. evaluation ─────────────────────────────────────────────────
    b_ev = draw_box(ax, 16.4, Y_EV, 5.0, 2.2, "evaluation",
                    NEUT_FILL, fontsize=16, bold=True,
                    edge_color=NEUT_EDGE, linewidth=2.2)
    arrow(ax, b_gt.cx, b_gt.bot, b_gt.cx, Y_EV, color=GEO_EDGE, lw=1.8, style="-")
    arrow(ax, b_gt.cx, Y_EV, b_ev.left, Y_EV, color=GEO_EDGE, lw=1.8)
    ax.text(10.6, Y_EV + 0.5, "ground truth", fontsize=12.5, fontfamily=FONT,
            style="italic", color=GEO_EDGE, ha="center", va="center")
    arrow(ax, 25.0, 7.6, 25.0, Y_EV, color=NEUT_EDGE, lw=1.8, style="-")
    arrow(ax, 25.0, Y_EV, b_ev.right, Y_EV, color=NEUT_EDGE, lw=1.8)
    ax.text(22.0, Y_EV + 0.5, "prediction", fontsize=12.5, fontfamily=FONT,
            style="italic", color=NEUT_EDGE, ha="center", va="center")

    out = "/home/rotem.shezaf/RaDe-GS/models/GeodesicMesh_pipeline.png"
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")

# ═══════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════
# Diagram — DeepAccurateSolver (Huberman/Bracha/Kimmel, arXiv:2602.22275v1 Fig. 3)
# ═══════════════════════════════════════════════════════════════════════
def draw_deep_accurate_solver():
    """models/deep_accurate_solver.py — Table 4 Model 1 preset (paper defaults)."""
    fig, ax = plt.subplots(figsize=(10, 18))
    ax.set_xlim(-5.5, 5.5)
    ax.set_ylim(-0.5, 19.5)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(0, 19.0, "DeepAccurateSolver",
            ha="center", va="center", fontsize=17, fontfamily=FONT, fontweight="bold")
    ax.text(0, 18.5, "Huberman · Bracha · Kimmel, arXiv:2602.22275v1  §4.1 / Fig. 3  —  "
                     "residual point-MLP · max pooling · MLP head  (Table 4 Model 1)",
            ha="center", va="center", fontsize=9, fontfamily=FONT, color="#616161")

    # ── Row 0: Inputs ─────────────────────────────────────────────────
    y = 17.6
    b_neigh = draw_box(ax, -2.4, y, 3.8, 0.62,
                       "Neighborhood  (B, N, attr_dim + 1)\ncanonical rows [x, y, z, (geodesic_center), u]",
                       COLORS["input"], fontsize=8)
    b_point = draw_box(ax, 2.6, y, 3.0, 0.62,
                       "Point Features  (B, point_dim)\nIGNORED (paper: neighbours only)",
                       COLORS["input"], fontsize=8, linestyle="--", text_color="#757575")
    b_mask = draw_box(ax, 0.0, y - 1.0, 2.0, 0.50,
                      "Valid Mask\n(B, N)", COLORS["mask"], fontsize=8.5)

    # ── Row 1: drop the sort/cull helper column ───────────────────────
    y_drop = 15.8
    b_drop = draw_box(ax, -2.0, y_drop, 5.0, 0.55,
                      "Drop geodesic_center column  (sort/cull helper, never a feature)\n"
                      "→ (B, N, 4) = paper input v_i = (x_i, y_i, z_i, u(p_i))",
                      COLORS["pos"], fontsize=7.5)
    connect(ax, b_neigh, "bot", b_drop, "top", src_x=-2.4, dst_x=-2.4)

    # ── Encoder block (shared weights over neighbours) ────────────────
    enc_top, enc_bot = 15.1, 8.85
    ax.add_patch(FancyBboxPatch((-4.4, enc_bot), 8.8, enc_top - enc_bot,
                                boxstyle="round,pad=0.12", facecolor=COLORS["enc_bg"],
                                edgecolor=EDGE, linewidth=1.0, linestyle="--", zorder=1))
    ax.text(-4.25, enc_top - 0.22, "Shared-weight residual MLP — applied to EVERY neighbour row (Fig. 3 'MLP')",
            fontsize=8.5, fontfamily=FONT, fontweight="bold", va="center")
    xe = -1.6
    b_e1 = draw_box(ax, xe, 14.3, 4.6, 0.50, "Linear (4 → 128)  +  LeakyReLU(0.2)", COLORS["encoder"], fontsize=8.5)
    b_e2 = draw_box(ax, xe, 13.45, 4.6, 0.50, "Pres (128)   ×2", COLORS["residual"], fontsize=8.5)
    b_e3 = draw_box(ax, xe, 12.6, 4.6, 0.50, "Linear (128 → 256)  +  LeakyReLU(0.2)", COLORS["encoder"], fontsize=8.5)
    b_e4 = draw_box(ax, xe, 11.75, 4.6, 0.50, "Pres (256)   ×2", COLORS["residual"], fontsize=8.5)
    b_e5 = draw_box(ax, xe, 10.9, 4.6, 0.50, "Linear (256 → 512)   (no activation)", COLORS["encoder"], fontsize=8.5)
    b_e6 = draw_box(ax, xe, 9.85, 4.6, 0.62, "per-neighbour latent\n(B, N, 512)", COLORS["cls"], fontsize=8.5)
    connect(ax, b_drop, "bot", b_e1, "top", src_x=-2.0, dst_x=xe)
    for a, b in ((b_e1, b_e2), (b_e2, b_e3), (b_e3, b_e4), (b_e4, b_e5), (b_e5, b_e6)):
        connect(ax, a, "bot", b, "top")

    # Pres block detail (right column of the encoder box)
    xp = 2.75
    ax.text(xp, 14.45, "Pres = point residual block", fontsize=8, fontfamily=FONT,
            fontweight="bold", ha="center", va="center")
    b_p1 = draw_box(ax, xp, 13.85, 2.4, 0.42, "Linear (d → d)", COLORS["encoder"], fontsize=7.5)
    b_p2 = draw_box(ax, xp, 13.25, 2.4, 0.42, "LeakyReLU(0.2)", COLORS["attention"], fontsize=7.5)
    b_p3 = draw_box(ax, xp, 12.65, 2.4, 0.42, "Linear (d → d)", COLORS["encoder"], fontsize=7.5)
    b_p4 = draw_box(ax, xp, 12.05, 2.4, 0.42, "⊕  skip connection", COLORS["residual"], fontsize=7.5)
    b_p5 = draw_box(ax, xp, 11.45, 2.4, 0.42, "LeakyReLU(0.2)", COLORS["attention"], fontsize=7.5)
    for a, b in ((b_p1, b_p2), (b_p2, b_p3), (b_p3, b_p4), (b_p4, b_p5)):
        connect(ax, a, "bot", b, "top")
    # skip path around the two Linear layers
    sx = xp + 1.45
    arrow(ax, b_p1.right, b_p1.top + 0.02, sx, b_p1.top + 0.02, lw=1.0, style="-")
    arrow(ax, sx, b_p1.top + 0.02, sx, b_p4.cy, lw=1.0, style="-")
    arrow(ax, sx, b_p4.cy, b_p4.right, b_p4.cy, lw=1.0, style="-|>")
    ax.text(xp, 10.85, "Table 4 ✗-rows (Model 5, LPK): same layers, no ⊕",
            fontsize=7, fontfamily=FONT, ha="center", va="center", style="italic", color="#616161")
    ax.text(xp, 10.2, "solver_preset:\nmodel1 (this) · model2 avg pool · model3 slope 0.001\n"
                      "model4 ReLU · model5 no skip + ReLU\nlpk no skip + ReLU + latent 1024",
            fontsize=6.8, fontfamily=FONT, ha="center", va="center", color="#616161")

    # ── Pooling ───────────────────────────────────────────────────────
    y_pool = 8.0
    b_pool = draw_box(ax, 0.0, y_pool, 6.2, 0.70,
                      "Masked per-feature MAX pooling over VALID neighbours\n"
                      "(B, N, 512) → (B, 512)      [zero valid neighbours → 0-vector]",
                      COLORS["pool"], fontsize=8.5)
    connect(ax, b_e6, "bot", b_pool, "top", src_x=xe, dst_x=xe)
    gutter_x = 4.9
    arrow(ax, b_mask.right, b_mask.cy, gutter_x, b_mask.cy, color=MASK_C, lw=1.1, style="-")
    arrow(ax, gutter_x, b_mask.cy, gutter_x, y_pool, color=MASK_C, lw=1.1, style="-")
    arrow(ax, gutter_x, y_pool, b_pool.right, y_pool, color=MASK_C, lw=1.1, style="-|>")
    side_label(ax, "valid_mask", b_mask.right + 0.15, b_mask.cy + 0.18, fontsize=7)
    ax.text(3.3, 7.35, "diagnostics (return_embeddings): pooled latent, #non-zero entries (§7),\n"
                       "per-neighbour arg-max share = Fig. 16 attention map",
            fontsize=6.8, fontfamily=FONT, ha="center", va="center", color="#616161")

    # ── Head ──────────────────────────────────────────────────────────
    head_top, head_bot = 6.95, 3.05
    ax.add_patch(FancyBboxPatch((-4.4, head_bot), 8.8, head_top - head_bot,
                                boxstyle="round,pad=0.12", facecolor=COLORS["head_bg"],
                                edgecolor=EDGE, linewidth=1.0, linestyle="--", zorder=1))
    ax.text(-4.25, head_top - 0.22, "Regression MLP — Fig. 3 'Linear, LeakyReLU (512, 1024, 512, 256, 1)'",
            fontsize=8.5, fontfamily=FONT, fontweight="bold", va="center")
    b_h1 = draw_box(ax, 0, 6.15, 4.8, 0.48, "Linear (512 → 1024)  +  LeakyReLU(0.001)", COLORS["head"], fontsize=8.5)
    b_h2 = draw_box(ax, 0, 5.4, 4.8, 0.48, "Linear (1024 → 512)  +  LeakyReLU(0.001)", COLORS["head"], fontsize=8.5)
    b_h3 = draw_box(ax, 0, 4.65, 4.8, 0.48, "Linear (512 → 256)  +  LeakyReLU(0.001)", COLORS["head"], fontsize=8.5)
    b_h4 = draw_box(ax, 0, 3.9, 4.8, 0.48, "Linear (256 → 1)", COLORS["head"], fontsize=8.5)
    connect(ax, b_pool, "bot", b_h1, "top")
    for a, b in ((b_h1, b_h2), (b_h2, b_h3), (b_h3, b_h4)):
        connect(ax, a, "bot", b, "top")

    # ── Output ────────────────────────────────────────────────────────
    b_out = draw_box(ax, 0, 2.3, 4.6, 0.60,
                     "Canonical geodesic distance  (B, 1)\nraw linear output → denormalize (+ FM floors unless --no_floor)",
                     COLORS["output"], fontsize=8.5, bold=True)
    connect(ax, b_h4, "bot", b_out, "top")

    # ── Footer / legend ───────────────────────────────────────────────
    ax.text(-5.0, 1.55, "1,676,161 parameters (4-dim input) · MSE loss (Eq. 11) · permutation-invariant set model · "
                        "no attention, no CLS, no positional encoding",
            fontsize=7.5, fontfamily=FONT, va="center")
    ax.text(-5.0, 1.15, "Legend:", fontsize=8.5, fontweight="bold", fontfamily=FONT, va="top")
    legend_items = [
        (COLORS["input"],    "Input"),
        (COLORS["encoder"],  "Linear layer"),
        (COLORS["residual"], "Pres block / skip"),
        (COLORS["attention"],"Activation"),
        (COLORS["pool"],     "Pooling"),
        (COLORS["mask"],     "Valid Mask Flow"),
        (COLORS["head"],     "Regression head"),
        (COLORS["output"],   "Output"),
    ]
    for i, (c, label) in enumerate(legend_items):
        xx = -5.0 + (i % 4) * 2.6
        yy = 0.55 - (i // 4) * 0.4
        ax.add_patch(FancyBboxPatch((xx, yy - 0.12), 0.4, 0.24,
                                    boxstyle="round,pad=0.04", facecolor=c,
                                    edgecolor=EDGE, linewidth=0.8))
        ax.text(xx + 0.55, yy, label, fontsize=7.5, fontfamily=FONT, va="center")

    fig.savefig("/home/rotem.shezaf/RaDe-GS/models/DeepAccurateSolver_architecture.png",
                dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved DeepAccurateSolver_architecture.png")


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which not in ("all", "mesh", "mesh_simple", "dataset", "pipeline",
                     "encoder_only", "enc_dec", "deep_solver", "assets"):
        raise SystemExit("usage: generate_architecture_diagrams.py [all|mesh|"
                         "mesh_simple|dataset|pipeline|encoder_only|enc_dec|deep_solver|assets]")
    if which in ("all", "dataset"):
        draw_dataset_creation()
    if which in ("all", "assets"):
        draw_dataset_assets()
    if which in ("all", "pipeline"):
        draw_full_pipeline()
    if which in ("all", "mesh_simple"):
        draw_mesh_track_simple()
    if which in ("all", "mesh"):
        draw_mesh_track_transformer()
    if which in ("all", "encoder_only"):
        draw_gaussian_patch_transformer()
    if which in ("all", "enc_dec"):
        draw_encoder_decoder_transformer()
    if which in ("all", "deep_solver"):
        draw_deep_accurate_solver()
    print("Done!")
