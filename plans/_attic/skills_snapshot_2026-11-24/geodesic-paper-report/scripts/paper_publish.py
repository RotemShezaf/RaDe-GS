"""Publish step of the geodesic-paper-report skill: where `generated/` goes and how.

Two targets (plan Q1-Q3, Q26-Q27, Q33, Q35-Q37):
  * OFFLINE (default until the Overleaf clone exists): <repo>/report_presentation/
    paper_generated/ gets generated/ + a minimal wrapper article `main.tex`.
  * OVERLEAF clone (`overleaf_clone` in the registry, when it is a git repo): branch
    `auto-results` is RECREATED from the latest default branch, generated/ is replaced,
    the two \\input lines are inserted after the marker comments, ONE commit is made.
    Nothing is ever pushed, the preamble is never edited, and a dirty clone stops the run.
The wrapper article is always compiled with tectonic (conda env `tectonic`) as the
compile check; LaTeX errors fail the run.
"""
from __future__ import annotations

import filecmp
import shutil
import subprocess
from pathlib import Path

NEEDED_PACKAGES = ("booktabs", "graphicx", "amsmath")
INPUT_LINES = {"main": r"\input{generated/results_main}", "appendix": r"\input{generated/results_appendix}"}

WRAPPER = r"""% Stand-alone preview of the auto-generated results (geodesic-paper-report skill).
% NOT the article: it only checks that everything under generated/ compiles.
\documentclass[twocolumn]{article}
\usepackage[margin=0.75in]{geometry}
\usepackage{booktabs,graphicx,amsmath,amssymb}
\title{Auto-generated results (preview)}
\date{@DATE@}
\begin{document}
\maketitle
\input{generated/numbers}
\section*{Main}
% AUTO-RESULTS-MAIN
\input{generated/results_main}
\clearpage
\appendix
\section*{Appendix}
% AUTO-RESULTS-APPENDIX
\input{generated/results_appendix}
\end{document}
"""


def git(clone: Path, *args, check=True) -> str:
    res = subprocess.run(["git", "-C", str(clone), *args], capture_output=True, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {res.stderr.strip()}")
    return res.stdout.strip()


def is_clone(path: Path) -> bool:
    return (path / ".git").exists()


def diff_summary(staged: Path, target: Path) -> dict:
    """{'new': [...], 'changed': [...], 'removed': [...], 'same': n} for staged vs target."""
    out = {"new": [], "changed": [], "removed": [], "same": 0}
    s_files = {p.relative_to(staged) for p in staged.rglob("*") if p.is_file()}
    t_files = {p.relative_to(target) for p in target.rglob("*") if p.is_file()} if target.is_dir() else set()
    for f in sorted(s_files):
        if f not in t_files:
            out["new"].append(str(f))
        elif not filecmp.cmp(staged / f, target / f, shallow=False):
            out["changed"].append(str(f))
        else:
            out["same"] += 1
    out["removed"] = sorted(str(f) for f in t_files - s_files)
    return out


def replace_dir(staged: Path, target: Path) -> None:
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(staged, target)


def insert_inputs(text: str, markers: dict) -> tuple[str, list, list]:
    """Insert the \\input lines right after their marker comments (idempotent).

    Returns (new_text, inserted_roles, missing_roles). A role whose marker is absent is
    reported, never guessed (Q27).
    """
    inserted, missing = [], []
    lines = text.split("\n")
    for role, marker in markers.items():
        idx = next((i for i, ln in enumerate(lines) if ln.strip() == marker.strip()), None)
        if idx is None:
            missing.append(role)
            continue
        want = INPUT_LINES[role]
        if idx + 1 < len(lines) and lines[idx + 1].strip() == want:
            continue
        lines.insert(idx + 1, want)
        inserted.append(role)
    return "\n".join(lines), inserted, missing


def find_article(clone: Path, markers: dict) -> Path | None:
    """The .tex that holds the main marker, else the one with \\documentclass."""
    texs = [p for p in clone.rglob("*.tex") if "generated" not in p.parts]
    for p in texs:
        if markers["main"] in p.read_text(errors="replace"):
            return p
    docs = [p for p in texs if r"\documentclass" in p.read_text(errors="replace")]
    return docs[0] if len(docs) == 1 else None


def missing_packages(clone: Path) -> list:
    blob = "\n".join(p.read_text(errors="replace") for p in clone.rglob("*.tex")
                     if "generated" not in p.parts)
    blob += "\n".join(p.read_text(errors="replace") for p in clone.rglob("*.sty"))
    return [pk for pk in NEEDED_PACKAGES if pk not in blob]


def publish_offline(staged: Path, target_root: Path, date: str) -> dict:
    target_root.mkdir(parents=True, exist_ok=True)
    summary = diff_summary(staged, target_root / "generated")
    replace_dir(staged, target_root / "generated")
    (target_root / "main.tex").write_text(WRAPPER.replace("@DATE@", date))
    return summary


def publish_overleaf(staged: Path, clone: Path, branch: str, markers: dict, message: str) -> dict:
    if git(clone, "status", "--porcelain"):
        raise RuntimeError(f"{clone} has uncommitted changes — commit or stash them first")
    git(clone, "fetch", "origin", check=False)           # offline is fine: use what we have
    default = git(clone, "symbolic-ref", "--short", "refs/remotes/origin/HEAD", check=False)
    base = default if default else "origin/master"
    git(clone, "checkout", "-B", branch, base)
    summary = diff_summary(staged, clone / "generated")
    replace_dir(staged, clone / "generated")
    article = find_article(clone, markers)
    summary["article"] = str(article.relative_to(clone)) if article else None
    summary["markers_missing"] = list(markers)
    if article is not None:
        new, inserted, missing = insert_inputs(article.read_text(), markers)
        if inserted:
            article.write_text(new)
        summary["markers_inserted"], summary["markers_missing"] = inserted, missing
    summary["packages_missing"] = missing_packages(clone)
    git(clone, "add", "-A")
    if git(clone, "status", "--porcelain"):
        git(clone, "commit", "-m", message)
        summary["commit"] = git(clone, "rev-parse", "--short", "HEAD")
    else:
        summary["commit"] = None
    summary["branch"], summary["base"] = branch, base
    return summary


def compile_preview(target_root: Path) -> tuple[bool, str]:
    """Compile the wrapper article with tectonic; returns (ok, last lines of the log)."""
    cmd = ["conda", "run", "-n", "tectonic", "tectonic", "--keep-logs", "-o", str(target_root),
           str(target_root / "main.tex")]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=target_root)
    tail = "\n".join((res.stdout + res.stderr).strip().splitlines()[-25:])
    ok = res.returncode == 0 and (target_root / "main.pdf").exists()
    return ok, tail
