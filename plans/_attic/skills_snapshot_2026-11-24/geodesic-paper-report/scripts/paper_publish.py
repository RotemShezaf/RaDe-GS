"""Publish step of the geodesic-paper-report skill: where `generated/` goes and how.

Two targets (plan Q1-Q3, Q26-Q27, Q33, Q35-Q37):
  * OFFLINE (default until the Overleaf clone exists): <repo>/report_presentation/
    paper_generated/ gets generated/ + a minimal wrapper article `main.tex`.
  * OVERLEAF clone (`overleaf_clone` in the registry, when it is a git repo — since
    2026-11-29 the git SUBMODULE `paper/`, the GitHub repository Overleaf syncs with):
    generated/ is replaced, the extra folders (`overleaf_extra`, e.g. the experiments
    report) are replaced, the two \\input lines are inserted after the marker comments
    (only where the user put the markers), ONE commit is made. Two modes
    (`overleaf_push` in the registry):
      - `main`   (user 2026-11-29): the commit goes on the DEFAULT branch — the only
                 branch Overleaf syncs — and is pushed to GitHub. Only the generated
                 folders (and the article, if it holds markers) are ever staged.
      - `branch` (the old rule): local branch `auto-results`, recreated from the default
                 branch, never pushed.
    The preamble is never edited and a dirty clone stops the run.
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


def find_article(clone: Path, markers: dict, skip: tuple = ()) -> Path | None:
    """The .tex that holds the main marker, else the one with \\documentclass.
    Folders this tool owns (`generated`, the extra folders in `skip`) are never the article."""
    own = {"generated", *skip}
    texs = [p for p in clone.rglob("*.tex") if not own & set(p.relative_to(clone).parts)]
    for p in texs:
        if markers["main"] in p.read_text(errors="replace"):
            return p
    docs = [p for p in texs if r"\documentclass" in p.read_text(errors="replace")]
    return docs[0] if len(docs) == 1 else None


def missing_packages(clone: Path, skip: tuple = ()) -> list:
    own = {"generated", *skip}
    blob = "\n".join(p.read_text(errors="replace") for p in clone.rglob("*.tex")
                     if not own & set(p.relative_to(clone).parts))
    blob += "\n".join(p.read_text(errors="replace") for p in clone.rglob("*.sty"))
    return [pk for pk in NEEDED_PACKAGES if pk not in blob]


def publish_offline(staged: Path, target_root: Path, date: str) -> dict:
    target_root.mkdir(parents=True, exist_ok=True)
    summary = diff_summary(staged, target_root / "generated")
    replace_dir(staged, target_root / "generated")
    (target_root / "main.tex").write_text(WRAPPER.replace("@DATE@", date))
    return summary


PATH_FIX_TAG = "% AUTO-PATHS"


def tex_path_fix(text: str, folder: str) -> str:
    """Make a stand-alone .tex in sub-folder `folder` compile whether LaTeX runs inside
    that folder or in the project root (Overleaf compiles an open file that has its own
    \\documentclass; the working directory is the file's folder, but do not depend on it)."""
    if PATH_FIX_TAG in text:
        return text
    fix = (f"{PATH_FIX_TAG}: files are found from this folder or from the project root\n"
           f"\\makeatletter\\def\\input@path{{{{{folder}/}}{{./}}}}\\makeatother\n"
           f"\\graphicspath{{{{{folder}/}}{{./}}}}\n")
    key = "\\usepackage{graphicx}"
    i = text.find(key)
    if i < 0:
        return text
    j = text.find("\n", i) + 1
    return text[:j] + fix + text[j:]


def stage_extra(extra: dict, root: Path, out: Path) -> Path:
    """Copy one `overleaf_extra` entry into out/<name> as a SELF-CONTAINED folder:
    symlinks are followed (Overleaf / Windows have none), logs are left out."""
    src, dst = root / extra["source"], out / extra["name"]
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    skip = shutil.ignore_patterns("*.log", "*.aux", "*.out", ".gitignore", ".cache", "*.json")
    for item in extra["files"]:
        s_item = src / item
        if not s_item.exists():
            raise RuntimeError(f"overleaf_extra '{extra['name']}': {s_item} does not exist")
        if s_item.is_dir():
            shutil.copytree(s_item, dst / item, ignore=skip)          # follows symlinks
        else:
            shutil.copy2(s_item, dst / item)
    for tex in extra.get("path_fix", []):
        f = dst / tex
        f.write_text(tex_path_fix(f.read_text(), extra["name"]))
    return dst


def default_branch(clone: Path) -> str:
    """'origin/<default>' — from origin/HEAD, else the first of main / master that exists."""
    ref = git(clone, "symbolic-ref", "--short", "refs/remotes/origin/HEAD", check=False)
    if ref:
        return ref
    for cand in ("origin/main", "origin/master"):
        if git(clone, "rev-parse", "--verify", "--quiet", cand, check=False):
            return cand
    return "origin/master"


def publish_overleaf(staged: Path, clone: Path, branch: str, markers: dict, message: str,
                     mode: str = "branch", extras: tuple = (), push: bool = True) -> dict:
    """mode 'branch': local `branch` recreated from the default branch, never pushed.
    mode 'main': commit on the default branch and (push=True) push it; `extras` are
    (name, staged_dir) folders replaced next to generated/."""
    if mode not in ("branch", "main"):
        raise RuntimeError(f"overleaf_push must be 'main' or 'branch', got {mode!r}")
    if git(clone, "status", "--porcelain"):
        raise RuntimeError(f"{clone} has uncommitted changes — commit or stash them first")
    git(clone, "fetch", "origin", check=False)           # offline is fine: use what we have
    base = default_branch(clone)
    if mode == "main":
        branch = base.split("/", 1)[1]
        local = git(clone, "rev-parse", "--verify", "--quiet", branch, check=False)
        if local and git(clone, "rev-list", "--count", f"{base}..{branch}", check=False) not in ("", "0"):
            # earlier commits that were never pushed: keep them, bring in the remote ones
            git(clone, "checkout", branch)
            git(clone, "merge", "--no-edit", base)
        else:
            git(clone, "checkout", "-B", branch, base)
    else:
        git(clone, "checkout", "-B", branch, base)
    summary = diff_summary(staged, clone / "generated")
    replace_dir(staged, clone / "generated")
    owned = ["generated"]
    summary["extras"] = {}
    for name, src in extras:
        summary["extras"][name] = diff_summary(src, clone / name)
        replace_dir(src, clone / name)
        owned.append(name)
    skip = tuple(n for n, _ in extras)
    article = find_article(clone, markers, skip)
    summary["article"] = str(article.relative_to(clone)) if article else None
    summary["markers_missing"] = list(markers)
    if article is not None:
        new, inserted, missing = insert_inputs(article.read_text(), markers)
        if inserted:
            article.write_text(new)
        summary["markers_inserted"], summary["markers_missing"] = inserted, missing
    summary["packages_missing"] = missing_packages(clone, skip)
    if article is not None and summary.get("markers_inserted"):
        owned.append(str(article.relative_to(clone)))
    git(clone, "add", "-A", "--", *owned)                # only what this tool owns
    if git(clone, "diff", "--cached", "--name-only"):
        git(clone, "commit", "-m", message)
        summary["commit"] = git(clone, "rev-parse", "--short", "HEAD")
    else:
        summary["commit"] = None
    summary["branch"], summary["base"], summary["mode"] = branch, base, mode
    summary["pushed"], summary["push_error"] = False, None
    if mode == "main" and push:
        ahead = git(clone, "rev-list", "--count", f"{base}..HEAD", check=False)
        if ahead not in ("", "0"):
            res = subprocess.run(["git", "-C", str(clone), "push", "origin", f"HEAD:{branch}"],
                                 capture_output=True, text=True)
            summary["pushed"] = res.returncode == 0
            if res.returncode != 0:
                summary["push_error"] = res.stderr.strip().splitlines()[-1] if res.stderr.strip() else "push failed"
        else:
            summary["pushed"] = None                     # nothing new to push
    return summary


def compile_preview(target_root: Path) -> tuple[bool, str]:
    """Compile the wrapper article with tectonic; returns (ok, last lines of the log)."""
    cmd = ["conda", "run", "-n", "tectonic", "tectonic", "--keep-logs", "-o", str(target_root),
           str(target_root / "main.tex")]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=target_root)
    tail = "\n".join((res.stdout + res.stderr).strip().splitlines()[-25:])
    ok = res.returncode == 0 and (target_root / "main.pdf").exists()
    return ok, tail
