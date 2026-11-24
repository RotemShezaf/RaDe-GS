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
