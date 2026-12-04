"""Standard errors of fit_physical, checked against closed forms and against an independent optimiser.

The residual is r = (ln M - ln I) w. For a power law M = B q^-p it is linear in (ln B, p), so the least-squares
covariance is exact: cov(ln B, p) = (X^T X)^-1 chi2_red with X = [w, -w ln q], and sigma_B = B sigma_lnB (the
Jacobian column of B is exactly that of ln B divided by B). B ~ 1e-8 next to p ~ 4 is the badly scaled case in which an
unscaled inversion of J^T J loses its digits.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from halosaxs.core import physical_fit as pf
from halosaxs.core.physical_fit import TermSpec, fit_physical


def _power_law_case(seed=3, n=70, rel_noise=0.02, sigma_rel=0.02, floor=0.03):
    rng = np.random.default_rng(seed)
    q = np.logspace(np.log10(0.003), np.log10(0.3), n)
    I = 2.0e-8 * q ** -4.15 * np.exp(rng.normal(0, rel_noise, n))
    sigma = sigma_rel * I
    terms = [TermSpec("power_law", "grain_", values={"B": 1e-8, "p": 4.0}, bounds={"p": (3.0, 5.0), "B": (0, np.inf)})]
    return q, I, sigma, terms, floor


def _closed_form(q, I, sigma, floor, B, p):
    w = 1.0 / np.sqrt((sigma / I) ** 2 + floor ** 2)
    X = np.column_stack([w, -w * np.log(q)])
    r = (math.log(B) - p * np.log(q) - np.log(I)) * w
    chi2 = float(r @ r)
    cov = np.linalg.inv(X.T @ X) * chi2 / (q.size - 2)
    return B * math.sqrt(cov[0, 0]), math.sqrt(cov[1, 1])


def test_power_law_errors_equal_the_closed_form():
    q, I, sigma, terms, floor = _power_law_case()
    fit = fit_physical("pl", q, I, sigma, terms, floor=floor)
    sB, sp = _closed_form(q, I, sigma, floor, fit.value("grain_B"), fit.value("grain_p"))
    # the closed form is exact; what remains is the O(h^2) truncation of the central difference in B (h = 1e-5 B)
    assert fit.params["grain_B"].stderr == pytest.approx(sB, rel=1e-6)
    assert fit.params["grain_p"].stderr == pytest.approx(sp, rel=1e-6)
    assert fit.covariance_ok


def test_errors_are_independent_of_the_finite_difference_step(monkeypatch):
    q, I, sigma, terms, floor = _power_law_case(seed=7)
    terms = terms + [TermSpec("flat_background", "flat_", values={"C": 0.1})]
    I = I + 0.3
    ref = fit_physical("pl", q, I, 0.02 * I, terms, floor=floor)
    for step in (1e-4, 1e-6):
        monkeypatch.setattr(pf, "STDERR_REL_STEP", step)
        other = fit_physical("pl", q, I, 0.02 * I, terms, floor=floor)
        for k in ("grain_B", "grain_p", "flat_C"):
            assert other.value(k) == ref.value(k)                      # the minimisation does not use the step
            assert other.params[k].stderr == pytest.approx(ref.params[k].stderr, rel=1e-3), (k, step)


def test_errors_agree_with_minpack_on_a_correlated_three_term_model():
    """MINPACK's leastsq builds its covariance from a QR factorisation of the scaled Jacobian: an independent route.
    Started at the engine's solution it stays there; the errors must agree within its own finite-difference error."""
    import lmfit

    rng = np.random.default_rng(1)
    q = np.logspace(np.log10(0.003), np.log10(0.6), 80)
    I = (2e-8 * q ** -4.2 + 0.3 + 50.0 / (1 + (q * 60.0) ** 2) ** 2) * (1 + rng.normal(0, 0.02, q.size))
    terms = [TermSpec("power_law", "grain_", values={"B": 1e-8, "p": 4.0}, bounds={"p": (3.0, 5.0), "B": (0, np.inf)}),
             TermSpec("flat_background", "flat_", values={"C": 0.1}),
             TermSpec("dab", "dab_", values={"A": 10.0, "xi": 40.0}, bounds={"xi": (5.0, 2000.0)})]
    fit = fit_physical("dab", q, I, 0.02 * I, terms, starts=[{"dab_xi": 20.0}, {"dab_xi": 300.0}])
    w = 1.0 / np.sqrt((0.02) ** 2 + fit.floor ** 2)
    lnI = np.log(I)

    def resid(p):
        m = np.sum(list(pf.model_components(terms, p.valuesdict(), q, None, 12).values()), axis=0)
        return (np.log(np.clip(m, 1e-300, None)) - lnI) * w

    start = {k: p.value for k, p in fit.params.items() if p.vary}
    ref = lmfit.Minimizer(resid, pf.build_parameters(terms, start)).minimize(method="leastsq")
    # MINPACK continues along the shallow (B, p) valley from the engine's stopping point (chi2 slightly lower, B moved
    # by ~0.5 %), so the two errors are compared at MINPACK's point: our computation evaluated there.
    assert ref.chisqr <= fit.chi2 * (1 + 1e-9)
    vals = ref.params.valuesdict()
    bounds = {k: (float(p.min), float(p.max)) for k, p in ref.params.items()}
    ours, why = pf.standard_errors(terms, vals, bounds, list(start), q, lnI, np.full(q.size, w), None, 12,
                                   float(ref.chisqr))
    assert why == "ok"
    for k in start:
        assert ours[k] == pytest.approx(ref.params[k].stderr, rel=2e-2), k
    # at the engine's own solution the grain exponent's error is of the same size (the unscaled inversion gave ~0.02)
    assert fit.params["grain_p"].stderr == pytest.approx(ours["grain_p"], rel=0.1)
    assert fit.params["grain_p"].stderr > 0.03


def test_fixed_parameters_have_no_error_and_a_parameter_at_a_bound_is_handled():
    q, I, sigma, terms, floor = _power_law_case(seed=11)
    terms[0].fixed["p"] = 4.15
    fit = fit_physical("fixed", q, I, sigma, terms)
    assert fit.params["grain_p"].stderr is None and fit.params["grain_B"].stderr > 0
    # a flat level pressed against its lower bound 0: one-sided difference, no crash, finite or undefined error
    terms2 = [TermSpec("power_law", "grain_", values={"B": 1e-8, "p": 4.0}, bounds={"p": (3.0, 5.0), "B": (0, np.inf)}),
              TermSpec("flat_background", "flat_", values={"C": 0.0})]
    fit2 = fit_physical("bound", q, I, sigma, terms2)
    se = fit2.params["flat_C"].stderr
    assert se is None or (np.isfinite(se) and se >= 0)


def test_standard_errors_reports_why_it_cannot():
    q = np.logspace(-2, -1, 3)
    lnI = np.zeros(3)
    w = np.ones(3)
    terms = [TermSpec("power_law", "grain_", values={"B": 1.0, "p": 4.0})]
    errs, why = pf.standard_errors(terms, {"grain_B": 1.0, "grain_p": 4.0},
                                   {"grain_B": (0, np.inf), "grain_p": (1, 4.5)}, ["grain_B", "grain_p"],
                                   q[:2], lnI[:2], w[:2], None, 12, 1.0)
    assert errs is None and "2 points for 2 free parameters" in why
    terms = [TermSpec("flat_background", "a_", values={"C": 1.0}), TermSpec("flat_background", "b_", values={"C": 1.0})]
    errs, why = pf.standard_errors(terms, {"a_C": 1.0, "b_C": 1.0}, {"a_C": (0, np.inf), "b_C": (0, np.inf)},
                                   ["a_C", "b_C"], q, lnI, w, None, 12, 1.0)
    assert errs is None and "rank-deficient" in why                    # two identical flat terms: degenerate
