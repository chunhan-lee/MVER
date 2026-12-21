"""T030 [US3] — safe formula evaluator: validate_formula / compile_formula.

TDD red until ui/services/formula_eval.py lands (T032).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ui.services.formula_eval import FormulaError, compile_formula, validate_formula

_BANDS = ["Green", "Red", "RedEdge", "NIR"]


def _rng_bands():
    rng = np.random.RandomState(0)
    shape = (5, 5)
    green = rng.uniform(0.05, 0.10, shape).astype(np.float32)
    red = rng.uniform(0.03, 0.08, shape).astype(np.float32)
    red_edge = rng.uniform(0.15, 0.30, shape).astype(np.float32)
    nir = rng.uniform(0.30, 0.50, shape).astype(np.float32)
    return green, red, red_edge, nir


class TestValidateFormula:
    def test_accepts_band_and_operator_expression(self) -> None:
        validate_formula("(NIR - Red) / (NIR + Red)", _BANDS)  # no raise

    def test_accepts_case_insensitive_underscore_band(self) -> None:
        validate_formula("nir / red_edge", _BANDS)  # no raise

    def test_accepts_power_and_unary_minus(self) -> None:
        validate_formula("-NIR ^ 2", _BANDS)  # no raise

    def test_allows_whitelisted_functions(self) -> None:
        validate_formula("sqrt(abs(NIR - Red))", _BANDS)  # no raise

    def test_rejects_empty_formula(self) -> None:
        with pytest.raises(FormulaError):
            validate_formula("", _BANDS)

    def test_rejects_unbalanced_parens(self) -> None:
        with pytest.raises(FormulaError):
            validate_formula("(NIR - Red / (NIR + Red)", _BANDS)

    def test_rejects_unknown_token(self) -> None:
        with pytest.raises(FormulaError):
            validate_formula("NIR - Blue", _BANDS)

    def test_rejects_disallowed_call(self) -> None:
        with pytest.raises(FormulaError):
            validate_formula("open('x')", _BANDS)

    def test_rejects_disallowed_attribute(self) -> None:
        with pytest.raises(FormulaError):
            validate_formula("NIR.sum()", _BANDS)

    def test_rejects_string_literal(self) -> None:
        with pytest.raises(FormulaError):
            validate_formula("NIR + 'x'", _BANDS)


class TestCompileFormula:
    def test_matches_known_vi_numerically(self) -> None:
        from pipeline.vi_calculation.indices import compute_vi

        green, red, red_edge, nir = _rng_bands()
        f = compile_formula("(NIR - Red) / (NIR + Red)")
        result = f(green=green, red=red, red_edge=red_edge, nir=nir)
        expected = compute_vi("NDVI", green=green, red=red, red_edge=red_edge, nir=nir)
        np.testing.assert_allclose(result, expected, rtol=1e-5)

    def test_division_by_zero_is_nan(self) -> None:
        zeros = np.zeros((3, 3), dtype=np.float32)
        f = compile_formula("Green / Red")
        result = f(green=zeros, red=zeros, red_edge=zeros, nir=zeros)
        assert np.all(np.isnan(result))

    def test_rejects_invalid_formula_at_compile_time(self) -> None:
        with pytest.raises(FormulaError):
            compile_formula("NIR - Blue")


def test_no_eval_or_exec_used() -> None:
    import ui.services.formula_eval as mod

    source = Path(mod.__file__).read_text(encoding="utf-8")
    assert "eval(" not in source
    assert "exec(" not in source
