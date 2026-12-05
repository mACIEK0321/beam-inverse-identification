"""Verification of the forward solver (plan stage 2).

Tolerances (DECISIONS.md D-011):
* closed-form cases: rtol 1e-10 (both methods are exact up to round-off there);
* fast vs reference / scipy.quad on variable sections: rtol 1e-3 required by the plan,
  we additionally assert 1e-8 to catch regressions, with atol relative to the field scale
  for values near zero (e.g. w close to the clamp).
"""

import numpy as np
import pytest
from scipy.integrate import quad

from beam_project import units
from beam_project.physics.forward import (
    bending_moment,
    check_physical_limits,
    curvature,
    physical_limit_violations,
    predict_sensors,
    sensor_values,
    solve_forward,
)
from beam_project.schemas import BeamCase, BeamGeometry, Material, SensorLayout

from conftest import ALU, STEEL, random_case

METHODS = ["fast", "reference"]
PRISM = BeamGeometry(L=1.0, b=0.03, h0=0.04, h1=0.04, h2=0.04)
I_PRISM = 0.03 * 0.04**3 / 12


def _close(a, b, rtol, scale=None):
    scale = np.max(np.abs(b)) if scale is None else scale
    np.testing.assert_allclose(a, b, rtol=rtol, atol=rtol * scale + 1e-300)


@pytest.mark.parametrize("method", METHODS)
def test_no_loads_gives_zero_fields(method):
    r = solve_forward(BeamCase(PRISM, STEEL, ()), method=method)
    for f in (r.M, r.V, r.w, r.theta, r.sigma_top, r.eps_top):
        assert np.all(f == 0.0)
    assert r.sigma_max == 0.0 and r.w_max == 0.0 and r.reaction_force == 0.0


@pytest.mark.parametrize("method", METHODS)
def test_prismatic_tip_load(method):
    F, L, E = 100.0, 1.0, STEEL.E
    r = solve_forward(BeamCase.from_xi(PRISM, STEEL, [F], [1.0]), method=method)
    assert r.M[0] == pytest.approx(F * L, rel=1e-12)
    assert r.w[-1] == pytest.approx(F * L**3 / (3 * E * I_PRISM), rel=1e-10)
    assert r.theta[-1] == pytest.approx(F * L**2 / (2 * E * I_PRISM), rel=1e-10)
    assert r.sigma_top[0] == pytest.approx(6 * F * L / (0.03 * 0.04**2), rel=1e-12)
    assert r.sigma_max == pytest.approx(6 * F * L / (0.03 * 0.04**2), rel=1e-12)
    assert r.sigma_max_x == 0.0
    # full analytic deflection line w(x) = F x^2 (3L - x) / (6EI)
    _close(r.w, F * r.x**2 * (3 * L - r.x) / (6 * E * I_PRISM), 1e-10)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("a", [0.15, 0.37, 0.6, 0.95])
def test_prismatic_interior_load(method, a):
    F, L, E = 80.0, 1.0, ALU.E
    r = solve_forward(BeamCase.from_xi(PRISM, ALU, [F], [a]), method=method)
    EI = E * I_PRISM
    assert r.w[-1] == pytest.approx(F * a**2 * (3 * L - a) / (6 * EI), rel=1e-10)
    beyond = r.x > a * L
    assert np.all(r.M[beyond] == 0.0)
    # beyond the load the beam is straight: w = w(a) + theta(a) (x - a)
    wa, ta = F * a**3 / (3 * EI), F * a**2 / (2 * EI)
    _close(r.w[beyond], wa + ta * (r.x[beyond] - a), 1e-10)
    assert r.reaction_force == pytest.approx(F)
    assert r.reaction_moment == pytest.approx(F * a)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("K", [2, 3])
def test_superposition(method, K, rng):
    for _ in range(5):
        c = random_case(rng, K=K)
        total = solve_forward(c, method=method)
        parts = [solve_forward(c.with_loads([f], [xi]), method=method) for f, xi in zip(c.load_F, c.load_xi)]
        for name in ("M", "V", "w", "theta", "sigma_top", "eps_top"):
            _close(getattr(total, name), sum(getattr(p, name) for p in parts), 1e-10)


@pytest.mark.parametrize("method", METHODS)
def test_scaling_with_E_and_F(method, rng):
    c = random_case(rng, K=3)
    r = solve_forward(c, method=method)
    c2E = BeamCase(c.geometry, Material("x", 2 * c.material.E, c.material.fy), c.loads)
    r2E = solve_forward(c2E, method=method)
    _close(r2E.w, r.w / 2, 1e-12)
    _close(r2E.eps_top, r.eps_top / 2, 1e-12)
    _close(r2E.sigma_top, r.sigma_top, 1e-12)
    r2F = solve_forward(c.with_loads(2 * c.load_F, c.load_xi), method=method)
    for name in ("M", "w", "theta", "sigma_top", "eps_top"):
        _close(getattr(r2F, name), 2 * getattr(r, name), 1e-12)
    assert r2F.sigma_max == pytest.approx(2 * r.sigma_max, rel=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_boundary_conditions(method, rng):
    for _ in range(10):
        c = random_case(rng)
        r = solve_forward(c, method=method)
        assert r.x[0] == 0.0 and r.x[-1] == pytest.approx(c.geometry.L)
        assert r.w[0] == 0.0 and r.theta[0] == 0.0
        assert r.M[-1] == 0.0 and r.sigma_top[-1] == 0.0
        assert np.all(np.diff(r.w) >= 0)  # downward loads only -> monotone deflection
        assert r.w_max == pytest.approx(r.w[-1], rel=1e-12) and r.w_max_x == pytest.approx(c.geometry.L)


def _quad_w(case, x):
    """Independent check: scipy.quad split at breakpoints."""
    if x == 0:
        return 0.0, 0.0
    pts = sorted({p for p in [case.geometry.L / 2, *case.load_x] if 0 < p < x})
    th = quad(lambda s: curvature(case, s), 0, x, points=pts or None, epsabs=0, epsrel=1e-12, limit=200)[0]
    w = quad(lambda s: (x - s) * curvature(case, s), 0, x, points=pts or None, epsabs=0, epsrel=1e-12, limit=200)[0]
    return th, w


@pytest.mark.parametrize("extreme", [False, True])
def test_variable_section_against_scipy_quad(extreme, rng):
    for _ in range(4):
        c = random_case(rng, extreme=extreme)
        xs = c.geometry.L * np.array([0.1, 0.33, 0.5, 0.77, 1.0])
        rf = solve_forward(c, x_eval=xs, method="fast")
        rr = solve_forward(c, x_eval=xs, method="reference")
        q = np.array([_quad_w(c, x) for x in xs])
        _close(rr.theta, q[:, 0], 1e-9)
        _close(rr.w, q[:, 1], 1e-9)
        _close(rf.w, q[:, 1], 1e-8)


def test_fast_vs_reference_100_random_cases(rng):
    """Plan stage 2: >= 100 random cases incl. extreme geometries, rel. error < 0.1 %."""
    worst = {"w": 0.0, "sigma": 0.0, "w_max": 0.0}
    for k in range(120):
        c = random_case(rng, extreme=(k % 3 == 0))
        rf = solve_forward(c, method="fast")
        rr = solve_forward(c, method="reference")
        scale_w = np.max(np.abs(rr.w))
        worst["w"] = max(worst["w"], np.max(np.abs(rf.w - rr.w)) / scale_w)
        worst["sigma"] = max(worst["sigma"], np.max(np.abs(rf.sigma_top - rr.sigma_top)) / rr.sigma_max)
        worst["w_max"] = max(worst["w_max"], abs(rf.w_max - rr.w_max) / rr.w_max)
        assert rf.sigma_max == rr.sigma_max  # exact extremum, method independent
    assert worst["w"] < 1e-3 and worst["sigma"] < 1e-3 and worst["w_max"] < 1e-3
    assert worst["w"] < 1e-8  # regression guard; real value ~1e-15


def test_fast_solver_grid_convergence(rng):
    c = random_case(rng, extreme=True, K=3)
    ref = solve_forward(c, method="reference").w
    errs = [np.max(np.abs(solve_forward(c, n_base=n).w - ref)) / ref.max() for n in (2, 4, 8)]
    # breakpoints + eval points are always nodes, so even coarse base grids are accurate,
    # but the error must not grow with refinement
    assert errs[-1] <= errs[0] + 1e-15
    assert max(errs) < 1e-6


def test_sigma_extremum_exact_vs_dense_grid(rng):
    for _ in range(50):
        c = random_case(rng, extreme=bool(rng.integers(2)))
        r = solve_forward(c)
        xd = np.linspace(0, c.geometry.L, 200001)
        sd = np.abs(6 * bending_moment(c, xd) / (c.geometry.b * c.geometry.h(xd) ** 2))
        assert sd.max() <= r.sigma_max * (1 + 1e-12)
        assert sd.max() == pytest.approx(r.sigma_max, rel=1e-6)
        assert xd[np.argmax(sd)] == pytest.approx(r.sigma_max_x, abs=2e-3 * c.geometry.L)


def test_interior_stress_maximum_on_tapered_segment():
    """h falls from 50 to 35 mm: d(M/h^2)/dx = 0 has an interior root -> max not at the clamp."""
    g = BeamGeometry(L=1.0, b=0.03, h0=0.05, h1=0.035, h2=0.035)
    c = BeamCase.from_xi(g, STEEL, [100.0], [1.0])
    r = solve_forward(c)
    # segment 1: M = 100 (1 - x), h = 0.05 - 0.03 x  -> x* = (m1 c0 - 2 c1 m0)/(c1 m1) = 1/3
    m0, m1, c0, c1 = 100.0, -100.0, 0.05, -0.03
    x_star = (m1 * c0 - 2 * c1 * m0) / (c1 * m1)
    assert x_star == pytest.approx(1 / 3)
    assert r.sigma_max_x == pytest.approx(x_star, rel=1e-12)
    sig_clamp = 6 * 100.0 / (0.03 * 0.05**2)
    sig_mid = 6 * 50.0 / (0.03 * 0.035**2)
    assert r.sigma_max > max(sig_clamp, sig_mid)  # larger than at both segment ends


def test_units_independent_numeric_case():
    """Hand calculation: steel, L = 1 m, b = 30 mm, h = 40 mm, F = 100 N at the tip.
    I = 0.03*0.04^3/12 = 1.6e-7 m^4; w = 100/(3*210e9*1.6e-7) = 0.99206 mm;
    sigma = 6*100/(0.03*0.0016) = 12.5 MPa; eps = 12.5e6/210e9 = 59.524 microstrain."""
    r = solve_forward(BeamCase.from_xi(PRISM, STEEL, [100.0], [1.0]))
    assert units.m_to_mm(r.w[-1]) == pytest.approx(0.992063, rel=1e-6)
    assert units.pa_to_mpa(r.sigma_max) == pytest.approx(12.5, rel=1e-12)
    assert units.strain_to_microstrain(r.eps_top[0]) == pytest.approx(59.5238, rel=1e-6)
    assert units.mm_to_m(units.m_to_mm(0.123)) == pytest.approx(0.123)


def test_determinism(rng):
    c = random_case(rng, K=3)
    a, b = solve_forward(c), solve_forward(c)
    for name in ("w", "sigma_top", "theta"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


def test_sensor_values_match_field():
    c = BeamCase.from_xi(BeamGeometry(0.8, 0.03, 0.05, 0.03, 0.025), STEEL, [100, 60], [0.3, 0.8])
    xi = np.array([0.1, 0.5, 0.98])
    lay = SensorLayout(xi, has_w=[True, True, False], has_eps=[True, False, True])
    obs = predict_sensors(c, lay)
    w, eps = sensor_values(c, xi, method="reference")
    np.testing.assert_allclose(obs.w[[0, 1]], w[[0, 1]], rtol=1e-10)
    np.testing.assert_allclose(obs.eps[[0, 2]], eps[[0, 2]], rtol=1e-12)
    assert np.isnan(obs.w[2]) and np.isnan(obs.eps[1])


def test_x_eval_outside_beam_raises():
    c = BeamCase.from_xi(PRISM, STEEL, [10.0], [0.5])
    with pytest.raises(ValueError):
        solve_forward(c, x_eval=np.array([0.0, 1.5]))
    with pytest.raises(ValueError):
        solve_forward(c, method="nope")


def test_physical_limit_filters():
    ok = BeamCase.from_xi(PRISM, STEEL, [50.0], [0.9])
    assert check_physical_limits(ok, solve_forward(ok))
    stubby = BeamCase.from_xi(BeamGeometry(0.4, 0.03, 0.05, 0.05, 0.05), STEEL, [50.0], [0.9])
    assert "slenderness" in physical_limit_violations(stubby, solve_forward(stubby))
    tapered = BeamCase.from_xi(BeamGeometry(1.0, 0.03, 0.054, 0.03, 0.02), STEEL, [50.0], [0.9])
    assert "taper_ratio" in physical_limit_violations(tapered, solve_forward(tapered))
    thin = BeamCase.from_xi(BeamGeometry(1.0, 0.025, 0.018, 0.018, 0.018), ALU, [250, 250, 250], [0.3, 0.6, 0.95])
    v = physical_limit_violations(thin, solve_forward(thin))
    assert "stress" in v and "deflection" in v
