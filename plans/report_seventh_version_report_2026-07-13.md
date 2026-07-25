# Report — Seventh Version Report + Presentation — DONE (2026-07-13)

**Plan:** [plan_seventh_version_report_2026-07-13.md](plan_seventh_version_report_2026-07-13.md)
(16 + 32 clickable questions; all decisions recorded there.)

## Deliverables (all in `report_presentation/notebooklm_2026-05-28/`)

| File | Content |
|---|---|
| `seventh_version_report.md` | 599-line source: two-track framing, mesh track elevated; §5 mesh method, §7 mesh results, §8 discussion, §9 Next Steps; appendices A (changelog), B (implementation), C (per-level tables + heat details + extra figures) |
| `seventh_version_report.docx` | 21 MB, built by `build_docx_v7.py` (all figures embedded) |
| `seventh_version_report.pdf` | 40 pages (LibreOffice export) |
| `presentation_v7.pptx` | 42 slides — v6 deck + title-slide refresh, v6 slide-30 deleted, 9 new mesh slides (30–38), 3 conclusions slides rewritten, sequential renumbering |
| `presentation_v7.pdf` | 42 pages |
| `figures/seventh_version/` | convergence graphs, 6 level-5 heatmaps (centaur1/david10/wolf1 value+signed), level-3 grids, 10 per-animal baseline graphs |
| `build_docx_v7.py`, `edit_pptx_v7.py` | build scripts (rerunnable; pptx script re-copies from `presentation_updated.pptx`) |

Sixth-version files untouched. Nothing committed (per decision).

## Headline content decisions

- **Macro-mean MAE (all 82 shapes × 7 levels): Ours 0.232 vs VTP 0.137 (exact class), FMM 0.564, Heat 0.844** — ours beats FMM/Heat at every level; VTP framed as the exact O(n² log n) class vs our O(n log n) fast class.
- **Convergence: slope ≈ 1.4** — ~2× FMM's measured 0.7, explicitly **below the O(h³) target**; below-h³ causes stated as (i) propagation accumulation, (ii) first-order-FMM-computed PE distances, (iii) small edge lengths untested.
- **Scientific-article format**: no supervisor attribution anywhere; supervision content became the impersonal §9 "Next Steps" (sphere benchmark first — mandatory, NOT yet run; mesh hygiene; local MMP; Mahalanobis+recursive KNN; Laplacian PE; literature; learn-FMM-delta).
- **Geodesic PE story**: method-only in §5.3; the Euclidean-failure explanation lives in §8 Discussion; short abstract mention.
- New references: [11] Jeong, Yang & Yoon (Appl. Math. Letters 154, 2024 — butterfly C² scheme), [12] Brüel-Gabrielsson, Yurochkin & Solomon (arXiv:2201.12674) with an "independently developed" note.
- Heat baseline: annotated, not filtered; one line in §7.4, full detail (3 Cholesky-failing shapes, 45 fine-level blow-ups) in Appendix C.

## Infrastructure notes (durable)

- **LibreOffice 26.2.4 portable install at `~/apps/libreoffice/opt/libreoffice26.2/program/soffice`** — conda-forge does NOT package libreoffice; installed by downloading the official deb tarball and `dpkg-deb -x` extraction (no sudo). Use `-env:UserInstallation=file:///tmp/...` for headless conversions.
- `pdftoppm`/`pdfinfo` exist at `/usr/bin` for PDF spot-checks; `pypdf` installed in geo_splat.
- pptx template trick: duplicating styled slide 28 copies its PICTURE and footer text — `edit_pptx_v7.py` strips inherited pictures and blanks the inherited footer (the v6 script did not, which is why v6-added slides carry a stray figure).

## Verification

- Docx/PDF page renders spot-checked (title slide, convergence slide, table slide, heatmap slides, conclusions, report §7.3 + appendix C.4) — no overlaps after the footer fix; appendix tables single-bold.
- Presentation = 42 slides, sequential numbering, mesh block integrated into the narrative after "Solving the jump problem".
