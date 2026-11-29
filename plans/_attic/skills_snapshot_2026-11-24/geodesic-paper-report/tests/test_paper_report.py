"""Unit tests for the geodesic-paper-report skill (formatting, completeness, hide-empty,
markers, number macros). Run:  pytest ~/.claude/skills/geodesic-paper-report/tests -q
"""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_data as D          # noqa: E402
import paper_publish as P       # noqa: E402
import paper_tables as T        # noqa: E402


def _row(key, vals, group="Ours", label=None, **kw):
    """vals: {level: mae | None}"""
    stats = {l: ({"n": 2, "mae_mean": v, "mae_std": v / 10, "linf_mean": 3 * v, "linf_std": v / 5}
                 if v is not None else {"n": 1}) for l, v in vals.items()}
    return {"key": key, "group": group, "label": label or key, "md": key, "stats": stats,
            "has_data": any(v is not None for v in vals.values()), "n_results": 0, **kw}


def _ts(rows, star=False):
    levels = sorted(rows[0]["stats"])
    return {"id": "t", "levels": levels, "expected": 2, "rows": rows,
            "h": {l: 0.05 * 1.5 ** i for i, l in enumerate(levels)}, "V": {l: 1000 // l for l in levels},
            "orders": {}, "ds": {"id": "t", "name_tex": "toy", "shapes_tex": "two shapes",
                                 "gt_tex": "truth", "star": star, "main_rows": ["a", "MAIN_HUBERMAN", "b"],
                                 "main_huberman": "h", "rows": []}}


class TestSci:
    def test_basic(self):
        assert T.sci(1.41e-5) == r"$1.41\times10^{-5}$"
        assert T.sci(9.999e-4) == r"$1.00\times10^{-3}$"      # rounding never prints 10.00
        assert T.sci(3.0) == r"$3.00\times10^{0}$"

    def test_missing(self):
        assert T.sci(None) == T.PENDING and T.sci(float("nan")) == T.PENDING and T.sci(0) == T.PENDING


class TestVisibility:
    def test_hide_empty_rows(self):
        a = _row("a", {1: 1e-3, 2: 2e-3})
        e = _row("e", {1: None, 2: None})
        s = _row("s", {1: None, 2: None}, show_when_empty=True)
        ts = _ts([a, e, s])
        assert [r["key"] for r in D.visible_rows(ts)] == ["a", "s"]       # e hidden, s kept

    def test_main_rows_resolve_huberman(self):
        ts = _ts([_row("a", {1: 1e-3}), _row("h", {1: 2e-3}), _row("b", {1: 3e-3})])
        assert D.resolve_main_rows(ts) == ["a", "h", "b"]
        ts["ds"]["main_huberman"] = None
        assert D.resolve_main_rows(ts) == ["a", "b"]

    def test_partial_row_keeps_dash(self):
        a = _row("a", {1: 1e-3, 2: None})
        tex = T.error_table(_ts([a]), [a], "mae", "tab:x")
        assert re.search(r"a & \\textbf\{1\.00\}.*& --", tex)


class TestErrorTable:
    def test_best_bold_among_shown_rows_only(self):
        a, b, c = _row("a", {1: 5e-3}), _row("b", {1: 2e-3}), _row("c", {1: 1e-4})
        ts = _ts([a, b, c])
        tex = T.error_table(ts, [a, b], "mae", "tab:x")        # c (the global best) not shown
        assert r"b & \textbf{2.00}" in tex and r"\textbf{5.00}" not in tex
        assert r"$\times10^{-3}$" in tex                        # scale from the shown rows

    def test_two_panels_for_many_levels(self):
        r = _row("a", {l: 1e-3 * l for l in range(1, 17)})
        tex = T.error_table(_ts([r]), [r], "mae", "tab:x")
        assert tex.count("Level &") == 2 and tex.count(r"\bottomrule") == 1
        r9 = _row("a", {l: 1e-3 * l for l in range(1, 10)})
        assert T.error_table(_ts([r9]), [r9], "mae", "tab:x").count("Level &") == 1

    def test_star_dataset(self):
        a = _row("a", {1: 1e-3})
        h = _row("h", {1: None}, label=r"Huberman et al.$^\dagger$", show_when_empty=True)
        tex = T.error_table(_ts([a, h], star=True), [a, h], "mae", "tab:x")
        assert "toy$^*$" in tex and T.STAR_NOTE in tex and T.DAGGER_NOTE in tex
        assert r"--$^*$" in tex                                  # the pending starred row
        plain = T.error_table(_ts([a]), [a], "mae", "tab:x")
        assert "$^*$" not in plain and T.DAGGER_NOTE not in plain

    def test_balanced_braces_and_columns(self):
        rows = [_row("a", {1: 1e-3, 2: 2e-3, 3: None}), _row("b", {1: 3e-3, 2: 1e-3, 3: 4e-3})]
        tex = T.error_table(_ts(rows), rows, "linf", "tab:x")
        assert tex.count("{") == tex.count("}")
        body = [ln for ln in tex.splitlines() if ln.endswith(r"\\")]
        assert len({ln.count("&") for ln in body}) == 1          # every row has the same width


class TestNumbers:
    def test_macro_names_are_letters_only(self):
        assert T._macro_name("sphere", "ours", "FinestMAE") == "SphereOursFinestMAE"
        assert T._macro_name("k4", "r3") == "KFourRThree"
        assert re.fullmatch(r"[A-Za-z]+", T._macro_name("a_b-1", "x.y"))

    def test_numbers_content(self):
        o = _row("o", {1: 1e-5, 2: 1e-4}, family="ours")
        h = _row("h", {1: 2e-4, 2: 1e-3}, family="huberman")
        ts = _ts([o, h])
        ts["ds"].update(main_rows=["MAIN_HUBERMAN", "o"], main_huberman="h")
        ts["orders"] = {"o": {"mae_asym": 3.8, "mae_all": 3.5}, "h": {"mae_asym": 3.0, "mae_all": 2.6}}
        tex, vals = T.numbers({"sphere": ts}, None)
        assert vals["SphereOursFinestMAE"] == r"$1.00\times10^{-5}$"
        assert vals["SphereHubermanOverOursFinest"] == "20.0"
        assert vals["SphereOursOrder"] == "3.80" and vals["SphereNumShapes"] == "2"
        assert tex.count(r"\providecommand") == len(vals)
        for line in tex.strip().splitlines():                    # safe to \input twice
            assert line.startswith(r"\providecommand{\\"[:-1]) and r"\renewcommand" in line


class TestMarkers:
    M = {"main": "% AUTO-RESULTS-MAIN", "appendix": "% AUTO-RESULTS-APPENDIX"}

    def test_insert_after_marker_and_idempotent(self):
        text = "a\n% AUTO-RESULTS-MAIN\nb\n% AUTO-RESULTS-APPENDIX\nc"
        new, ins, miss = P.insert_inputs(text, self.M)
        assert ins == ["main", "appendix"] and miss == []
        lines = new.split("\n")
        assert lines[lines.index("% AUTO-RESULTS-MAIN") + 1] == P.INPUT_LINES["main"]
        again, ins2, _ = P.insert_inputs(new, self.M)
        assert again == new and ins2 == []

    def test_missing_marker_reported_not_guessed(self):
        new, ins, miss = P.insert_inputs("no markers here\n\\section{Experiments}", self.M)
        assert new == "no markers here\n\\section{Experiments}" and ins == [] and set(miss) == {"main", "appendix"}


class TestDiff:
    def test_diff_summary(self, tmp_path):
        s, t = tmp_path / "s", tmp_path / "t"
        (s / "tables").mkdir(parents=True); (t / "tables").mkdir(parents=True)
        (s / "tables/a.tex").write_text("1"); (t / "tables/a.tex").write_text("1")
        (s / "tables/b.tex").write_text("2"); (t / "tables/b.tex").write_text("X")
        (s / "new.tex").write_text("n"); (t / "old.tex").write_text("o")
        d = P.diff_summary(s, t)
        assert d["new"] == ["new.tex"] and d["changed"] == ["tables/b.tex"]
        assert d["removed"] == ["old.tex"] and d["same"] == 1

    def test_missing_target(self, tmp_path):
        s = tmp_path / "s"; s.mkdir(); (s / "a").write_text("1")
        assert P.diff_summary(s, tmp_path / "nope")["new"] == ["a"]


# ───────────── 2026-11-17: jump exclusion, both orders, extra order rows, precision table ─────────────

def _power_law_with_jump(n=14, p=3.0, jump_at=10, jump=6.0, plateau=0.2):
    """h ascending; error ~ h^p up to `jump_at`, one-level jump, then a plateau."""
    import numpy as np
    h = 0.05 * 1.3 ** np.arange(n)
    y = 1e-2 * h ** p
    y[jump_at:] = y[jump_at - 1] * jump * (h[jump_at:] / h[jump_at]) ** plateau
    return h, y


class TestJumpExclusion:
    def test_jump_is_not_in_the_asymptotic_range(self):
        import numpy as np
        g = D.mit._skill_graphs()
        h, y = _power_law_with_jump()
        new = g.auto_asymptotic_mask(h, y)
        old = g.auto_asymptotic_mask(h, y, jump_k=0)
        assert new[:10].all() and not new[10:].any()          # stops BEFORE the jump
        assert old[10] and not old[11:].any()                 # the old rule swallowed the jump point
        assert abs(g._fit_order(h[new], y[new])[0] - 3.0) < 1e-9
        assert g._fit_order(h[old], y[old])[0] > 3.1          # ...and the jump inflated the order

    def test_clean_power_law_is_untouched(self):
        import numpy as np
        g = D.mit._skill_graphs()
        h = 0.05 * 1.3 ** np.arange(12)
        y = 1e-2 * h ** 2.0 * (1 + 0.02 * np.sin(np.arange(12)))    # noisy, no jump
        assert g.auto_asymptotic_mask(h, y).all()
        assert (g.auto_asymptotic_mask(h, y) == g.auto_asymptotic_mask(h, y, jump_k=0)).all()

    def test_pre_asymptotic_starts_after_the_jump(self):
        h, y = _power_law_with_jump()
        levels = list(range(1, len(h) + 1))                   # level 1 = finest = smallest h
        row = _row("a", {l: float(v) for l, v in zip(levels, y)})
        ts = _ts([row])
        ts["h"] = {l: float(v) for l, v in zip(levels, h)}
        o = D.mit.orders(ts)[0]
        assert o["range_asym"] == "1--10"                     # fine side of the jump
        assert o["range_pre"] == "11--14"                     # the jump interval (10 -> 11) is in neither
        assert abs(o["mae_asym"] - 3.0) < 1e-6 and abs(o["mae_pre"] - 0.2) < 1e-6


class TestOrderTable:
    def _ts_with_orders(self, rows):
        ts = _ts(rows)
        ts["orders"] = {o["key"]: o for o in D.mit.orders(ts)}
        return ts

    def test_headers_name_both_orders(self):
        a = _row("a", {l: 1e-3 * 1.5 ** (2 * l) for l in range(1, 7)})
        tex = T.order_table(self._ts_with_orders([a]), [a], "tab:o")
        assert "all levels & asymptotic & pre-asympt." in tex

    def test_extra_rows_under_heading_and_partial_range(self):
        a = _row("a", {l: 1e-3 * 1.5 ** (2 * l) for l in range(1, 7)})
        full = {l: 1e-3 * 1.5 ** (2 * l) for l in range(1, 9)}
        f64 = _row("f64", full, label="run64")
        f32 = _row("f32", {l: (v if l >= 5 else None) for l, v in full.items()}, label="run32")
        ts2 = self._ts_with_orders([f64, f32])
        tex = T.order_table(self._ts_with_orders([a]), [a], "tab:o",
                            extra=[{"heading": "Other ladder", "ts": ts2, "rows": [f64, f32]}])
        assert r"\multicolumn{7}{l}{\emph{Other ladder}}" in tex
        assert re.search(r"run32 & 2\.00\{\\tiny\$\\pm\$0\.00\} \{\\tiny\(5--8\)\}", tex)     # partial row names its levels
        assert re.search(r"run64 & 2\.00\{\\tiny\$\\pm\$0\.00\} & ", tex)                      # complete row does not
        assert "evaluated on part of the ladder" in tex and "different set of spheres" in tex

    def test_order_rows_falls_back_to_main_rows(self):
        ts = _ts([_row("a", {1: 1e-3}), _row("h", {1: 2e-3}), _row("b", {1: 3e-3}), _row("c", {1: 4e-3})])
        assert D.resolve_main_rows(ts, "order_rows") == ["a", "h", "b"]
        ts["ds"]["order_rows"] = ["a", "MAIN_HUBERMAN", "b", "c"]
        assert D.resolve_main_rows(ts, "order_rows") == ["a", "h", "b", "c"]
        assert D.resolve_main_rows(ts) == ["a", "h", "b"]               # main table unchanged


class TestPrecisionTable:
    def test_pending_cells_and_ratio(self):
        f64 = _row("f64", {1: 1.0e-3, 2: 2.0e-3, 3: 4.0e-3}, label="run64")
        f32 = _row("f32", {1: None, 2: 2.2e-3, 3: 4.0e-3}, label="run32")
        tex = T.precision_table(_ts([f64, f32]), [f64, f32], "tab:p", "f32 / f64")
        assert tex.count(r"\emph{Mean absolute error}") == 1 and tex.count("Maximum error") == 1
        assert re.search(r"run32 & -- & 2\.20", tex)                    # empty place kept
        assert re.search(r"f32 / f64 & -- & 1\.10 & 1\.00", tex)
        assert "not fully evaluated yet" in tex
        assert r"\textbf" not in tex                                    # a comparison, not a ranking


class TestFigureLabels:
    def test_both_orders_in_the_legend(self):
        import paper_figures as F
        assert F._with_orders("Ours", 3.531, 3.629) == "Ours (3.53 | 3.63)"
        assert F._with_orders("Ours", None, None) == "Ours"


# ───────────── 2026-11-24: ± on the orders, model tables ─────────────

class TestSlopeStandardError:
    def test_exact_power_law_has_zero_error(self):
        import numpy as np
        h = 0.05 * 1.5 ** np.arange(8)
        st = D.mit.fit_stats(h, 3e-2 * h ** 2.5)
        assert abs(st["p"] - 2.5) < 1e-9 and st["se"] < 1e-9 and abs(st["r2"] - 1) < 1e-12

    def test_matches_the_textbook_formula(self):
        import numpy as np
        rng = np.random.default_rng(0)
        h = 0.05 * 1.5 ** np.arange(12)
        y = 1e-2 * h ** 3.0 * np.exp(rng.normal(0, 0.2, 12))
        st = D.mit.fit_stats(h, y)
        lx, ly = np.log(h), np.log(y)
        p, c = np.polyfit(lx, ly, 1)
        se = np.sqrt(((ly - c - p * lx) ** 2).sum() / 10 / ((lx - lx.mean()) ** 2).sum())
        assert abs(st["se"] - se) < 1e-12 and 0 < st["se"] < 0.5

    def test_two_points_have_no_error_estimate(self):
        st = D.mit.fit_stats([0.1, 0.2], [1e-3, 8e-3])
        assert abs(st["p"] - 3.0) < 1e-9 and st["se"] is None
        assert D.mit._pm({"x": 3.0, "x_se": None}, "x") == "3.00"
        assert D.mit._pm({"x": 3.531, "x_se": 0.114}, "x", tex=False) == "3.53 ± 0.11"


def _model_row(**kw):
    base = {"key": "m", "group": "Ours", "label": "Ours, $V^4$", "family": "transformer", "is_family": False,
            "arch": {"layers": 2, "width": 128, "heads": 8, "ff_width": 512, "pool": "max", "pe": "geodesic_center",
                     "pe_sin_dim": 64, "pe_learnable_scale": True},
            "n_params": 572162, "n_buffers": 7936, "ring": 4, "model_cap": 60, "saved_cap": 72,
            "data_dtype": "float64", "weights_dtype": ["float32"], "data_tex": "log ladder", "allocation_power": 4,
            "train_examples_per_epoch": 6398976, "batch_size": 512, "lr": 1.5e-4, "warmup_epochs": 10, "min_lr": 5e-7,
            "epochs_run": 150, "epochs_max": 150, "best_epoch": 147, "early_stopping": True, "patience": 30,
            "stopped_epoch": None, "best_val_mae": 3.0e-5, "finest": (1, 1.41e-5, 1), "train_hours": 13.6,
            "loss": "mse", "grad_clip": 1.0, "seed": 42}
    return {**base, **kw}


class TestModelTables:
    def test_counts_and_recipe_are_printed(self):
        t = T.model_tables([_model_row()])
        assert "572{,}162" in t["tab_models_arch"] and "7{,}936" in t["tab_models_arch"]
        assert "transformer, 2 layers, width 128, 8 heads, FF 512" in t["tab_models_arch"]
        assert "150 / 150 (148)" in t["tab_models_train"] and "patience 30" in t["tab_models_train"]
        assert "seed 42" in t["tab_models_train"]                      # shared settings come from the rows

    def test_early_stop_and_partial_level_are_visible(self):
        r = _model_row(key="h", label="3-ring, uniform", family="deep_solver", n_buffers=0,
                       arch={"in_dim": 4, "stage_widths": [128, 256], "latent": 512, "head_dims": [1024, 512, 256, 1],
                             "pool": "max", "pe": "none"},
                       epochs_run=95, epochs_max=200, best_epoch=64, stopped_epoch=95, finest=(9, 8e-4, 2))
        t = T.model_tables([r])
        assert "stopped at 95" in t["tab_models_train"] and "95 / 200 (65)" in t["tab_models_train"]
        assert r"{\tiny(level 9)}" in t["tab_models_train"]            # not the finest level of the ladder
        assert "point-MLP 4-128-256-512, head 1024-512-256-1" in t["tab_models_arch"]

    def test_unreadable_checkpoint_is_not_printed(self):
        assert T.model_tables([{"key": "x", "error": "boom"}]) == {}


# ───────────────────── Overleaf GitHub repository (submodule, push to main) ─────────────────────
def _git(cwd, *a):
    import subprocess
    r = subprocess.run(["git", "-C", str(cwd), *a], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def _paper_repo(tmp_path):
    """bare 'GitHub' repository + a clone with an article that holds the main marker."""
    import subprocess
    bare, seed, clone = tmp_path / "gh.git", tmp_path / "seed", tmp_path / "paper"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(bare)], check=True)
    subprocess.run(["git", "clone", "-q", str(bare), str(seed)], check=True)
    for k, v in (("user.email", "t@example.com"), ("user.name", "t")):
        _git(seed, "config", k, v)
    (seed / "main.tex").write_text("\\documentclass{article}\n\\usepackage{booktabs,graphicx,amsmath}\n"
                                   "\\begin{document}\n% AUTO-RESULTS-MAIN\n\\end{document}\n")
    _git(seed, "add", "-A"); _git(seed, "commit", "-qm", "article"); _git(seed, "push", "-q", "origin", "HEAD:main")
    subprocess.run(["git", "clone", "-q", str(bare), str(clone)], check=True)
    for k, v in (("user.email", "t@example.com"), ("user.name", "t")):
        _git(clone, "config", k, v)
    return bare, seed, clone


MARKERS = {"main": "% AUTO-RESULTS-MAIN", "appendix": "% AUTO-RESULTS-APPENDIX"}


class TestOverleafMain:
    def _staged(self, tmp_path, val="1"):
        st = tmp_path / "st" / "generated"; st.mkdir(parents=True, exist_ok=True)
        (st / "numbers.tex").write_text(val)
        return st

    def _extra(self, tmp_path):
        src = tmp_path / "rep"; (src / "real").mkdir(parents=True, exist_ok=True)
        (src / "real" / "t.tex").write_text("x"); (src / "report.log").write_text("log")
        if not (src / "generated").exists():
            (src / "generated").symlink_to(src / "real")
        (src / "report.tex").write_text("\\documentclass{article}\n\\usepackage{graphicx}\n\\begin{document}\n")
        ex = {"name": "experiments_report", "source": "rep", "files": ["report.tex", "generated"],
              "path_fix": ["report.tex"]}
        return P.stage_extra(ex, tmp_path, tmp_path / "extra")

    def test_stage_extra_is_self_contained(self, tmp_path):
        d = self._extra(tmp_path)
        assert (d / "generated" / "t.tex").read_text() == "x" and not (d / "generated").is_symlink()
        assert not (d / "report.log").exists()
        t = (d / "report.tex").read_text()
        assert "\\def\\input@path{{experiments_report/}{./}}" in t
        assert "\\graphicspath{{experiments_report/}{./}}" in t
        assert P.tex_path_fix(t, "experiments_report") == t          # idempotent

    def test_push_to_main_only_owned_paths(self, tmp_path):
        bare, _, clone = _paper_repo(tmp_path)
        s = P.publish_overleaf(self._staged(tmp_path), clone, "auto-results", MARKERS, "m", mode="main",
                               extras=(("experiments_report", self._extra(tmp_path)),))
        assert s["mode"] == "main" and s["branch"] == "main" and s["pushed"] is True
        assert s["article"] == "main.tex" and s["markers_inserted"] == ["main"]   # report.tex is not the article
        files = _git(bare, "ls-tree", "-r", "--name-only", "main").split("\n")
        assert "generated/numbers.tex" in files and "experiments_report/generated/t.tex" in files
        assert "\\input{generated/results_main}" in _git(bare, "show", "main:main.tex")
        # second run, nothing changed -> no commit, nothing to push
        s2 = P.publish_overleaf(self._staged(tmp_path), clone, "auto-results", MARKERS, "m", mode="main",
                                extras=(("experiments_report", self._extra(tmp_path)),))
        assert s2["commit"] is None and s2["pushed"] is None

    def test_remote_edits_are_kept(self, tmp_path):
        bare, seed, clone = _paper_repo(tmp_path)
        P.publish_overleaf(self._staged(tmp_path), clone, "auto-results", MARKERS, "m", mode="main")
        _git(seed, "pull", "-q", "origin", "main")
        (seed / "intro.tex").write_text("written on Overleaf"); _git(seed, "add", "-A")
        _git(seed, "commit", "-qm", "overleaf edit"); _git(seed, "push", "-q", "origin", "HEAD:main")
        s = P.publish_overleaf(self._staged(tmp_path, "2"), clone, "auto-results", MARKERS, "m", mode="main")
        assert s["pushed"] is True
        assert _git(bare, "show", "main:intro.tex") == "written on Overleaf"
        assert _git(bare, "show", "main:generated/numbers.tex") == "2"

    def test_no_push_keeps_commit_and_next_run_pushes(self, tmp_path):
        bare, _, clone = _paper_repo(tmp_path)
        s = P.publish_overleaf(self._staged(tmp_path), clone, "auto-results", MARKERS, "m", mode="main", push=False)
        assert s["commit"] and s["pushed"] is False
        assert "generated/numbers.tex" not in _git(bare, "ls-tree", "-r", "--name-only", "main")
        s2 = P.publish_overleaf(self._staged(tmp_path), clone, "auto-results", MARKERS, "m", mode="main")
        assert s2["commit"] is None and s2["pushed"] is True
        assert "generated/numbers.tex" in _git(bare, "ls-tree", "-r", "--name-only", "main")

    def test_branch_mode_never_pushes(self, tmp_path):
        bare, _, clone = _paper_repo(tmp_path)
        s = P.publish_overleaf(self._staged(tmp_path), clone, "auto-results", MARKERS, "m")
        assert s["mode"] == "branch" and s["branch"] == "auto-results" and s["pushed"] is False
        assert _git(bare, "branch", "--list") .replace("*", "").split() == ["main"]
