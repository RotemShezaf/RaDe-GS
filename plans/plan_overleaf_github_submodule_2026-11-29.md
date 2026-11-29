# Plan: Overleaf GitHub repository as a submodule of RaDe-GS — 2026-11-29

Status: **DONE** (2026-11-29) — pushed to the paper repository; the user still has to pull in Overleaf (U3).
Parent: [plan_geodesic_paper_report_skill_2026-11-17.md](plan_geodesic_paper_report_skill_2026-11-17.md).

## Request (user, 2026-11-29)

The Overleaf project is now linked to GitHub and cloned on the user's Windows computer
(`C:\Users\rotem.shezaf\OneDrive\Documents\GitHub`). Make that GitHub repository part of
RaDe-GS so the experiments report and the experiment tables are on Overleaf.

## Decisions (AskUserQuestion, 2026-11-29)

| # | Decision |
|---|---|
| 1 | The paper repository is a git **submodule** of RaDe-GS, at `paper/`. |
| 2 | "Just put in the Overleaf the current results": the generated folders are committed on the paper's **default branch** and **pushed to GitHub**. This replaces the old rule "local `auto-results` branch, never pushed" (kept as `overleaf_push: branch`). My reading of the answer — the user can still say "branch" before the first push. |
| 3 | The experiments report goes into a folder `experiments_report/` of the same Overleaf project (source + its tables / figures + PDF). The article stays the main document. |
| 4 | RaDe-GS work stays on `feat/deep-accurate-solver` (commit + push there; no merge into `main`). |
| 5 | Short plan file (this one). |

Still in force: the article text and preamble are never edited (the two `\input` lines are
inserted only after marker comments the user adds); the tool stages only the folders it
owns; no token passes through Claude.

## How it works

- Overleaf ⇄ GitHub sync is manual and uses one branch (the default one):
  Overleaf *Menu → GitHub → Pull GitHub changes into Overleaf* / *Push Overleaf changes to GitHub*.
- Registry (`report_presentation/paper_registry.yaml`): `overleaf_clone: paper`,
  `overleaf_push: main`, `overleaf_extra: [experiments_report …]`.
- `paper_report.py --stage publish` (skill `geodesic-paper-report`): fetch → default branch
  (remote edits kept; unpushed local commits merged) → replace `generated/` and
  `experiments_report/` → one commit of those paths only → `git push origin HEAD:<default>`.
  `--no_push` commits without pushing. A failed push keeps the commit; the next run merges
  the remote first.
- `experiments_report/` is self-contained (links followed, logs left out); `report.tex`
  gets two lines (`% AUTO-PATHS`) so it compiles from its folder or from the project root.

## Steps

| # | Step | Who | Status |
|---|---|---|---|
| 1 | Publish tool: `main` mode, extra folders, tests (5 new, with a stand-in bare repository) | Claude | done |
| 2 | Registry keys | Claude | done |
| 3 | Stand-alone report folder compiles from inside the folder and from the root (tectonic; 51 files, 1.5 MB) | Claude | done |
| U1 | Send the repository address (PowerShell command in the chat) | user | done |
| U2 | In Overleaf: *Push Overleaf changes to GitHub* (so the server gets the latest article) | user | not confirmed |
| 4 | `git submodule add <url> paper`; check that the server's stored GitHub login can read and push | Claude | done |
| 5 | `paper_report.py --stage all` → first push | Claude | done (commits f240b96, 5fc136b) |
| U3 | In Overleaf: *Pull GitHub changes into Overleaf*; open `experiments_report/report.tex` | user | to do |
| 6 | Commit + push RaDe-GS (`.gitmodules`, `paper` pointer, registry, plan, docs); skill snapshot; CLAUDE.md / SKILL.md / memory | Claude | done |

## Log

- 2026-11-29 — decisions taken; tool + registry + tests done (34 tests pass); report folder compiles both ways. Waiting for U1.
- 2026-11-29 — address received: `RotemShezaf/A-Transformer-Based-Local-Solver-for-the-Geodesic-Problem-on-Triangle-Meshes`
  (branch `main`; the server's stored GitHub login can read and push). Submodule `paper/` added.
  `--stage all`: 21 tables, 4 figures, 77 number macros; the full (appendix) tables gained the
  must-run rows (seeds, learning-rate runs, uniform without early stopping, ring 3). The report
  was rebuilt so its PDF matches its source (one macro moved: best-Huberman / best-of-ours
  maximum 3.2 → 3.1, the comparison now includes the new runs; 24 pages). Pushed: `generated/`
  (34 files) + `experiments_report/` (51 files); nothing else in the paper repository changed.
- Reported by the tool, left to the user: no marker comments in `main.tex` (so no table is
  shown in the article yet) and `booktabs` is not in the article preamble.

## Final report

Done as planned. The paper repository is `paper/` (submodule); every
`paper_report.py --stage all` now ends with a push to its `main` branch, and the user pulls
in Overleaf. To show the tables in the article the user adds `\usepackage{booktabs}` and,
where wanted, `\input{generated/numbers}`, `\input{generated/results_main}`,
`\input{generated/results_appendix}` (or the two marker comments, then the tool inserts the
last two). The report text itself was not rewritten for the must-run results.

## Addendum — tables inside the article (2026-11-29, later the same day)

User request after pulling in Overleaf: "now put the results table and pdf at the overleaf".
Decisions (AskUserQuestion): tables go in a NEW section after "Preliminary Results"; the
report PDF stays a separate file (`experiments_report/report.pdf`); "check what to do with
Huberman".

Done in `paper/main.tex` (commit b4e551c, pushed to `main`; this is the first time the
article itself was edited — only additions, the existing text and the supervisors' comments
are untouched):
- preamble: `\usepackage{booktabs}`;
- new section "Updated Experimental Results" before "Research Plan": `\input{generated/numbers}`,
  a five-sentence introduction (what the dagger rows are, finest-level error and all-levels
  order of ours and of the re-implemented baseline, all from the number macros), the marker
  `% AUTO-RESULTS-MAIN` and `\input{generated/results_main}`;
- new appendix section "Full experimental tables": marker `% AUTO-RESULTS-APPENDIX` and
  `\input{generated/results_appendix}`.
Compile check on the server (tectonic): OK, 35 pages, no undefined reference; one generated
table (inference settings) is 12 pt too wide.

While this was prepared, two commits arrived on GitHub from Overleaf (a long comment block by
Ron Kimmel in `main.tex` + a new file `interpolation_order.tex`); the push was rejected, the
edit was replayed on top of them without conflict. Lesson: always `git fetch` in `paper/`
right before committing — the supervisors edit `main.tex` on Overleaf.
