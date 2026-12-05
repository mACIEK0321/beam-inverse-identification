"""Virtual sensors, noise, masks, parametrisation, sampling and identifiability (stage 3)."""

from collections import Counter

import numpy as np
import pytest

from beam_project.config import load_config
from beam_project.data.generate import sample_load_positions, sample_valid_case
from beam_project.data.noise import NoiseScales, add_noise, compute_noise_scales, make_observation, sample_failures
from beam_project.inverse.parametrization import (
    is_valid_configuration,
    v_from_xi,
    xi_from_shares,
    xi_from_v,
)
from beam_project.physics.forward import solve_forward
from beam_project.physics.identifiability import find_alternative, jacobian_summary, sensitivity_jacobian
from beam_project.physics.sensors import (
    CANDIDATE_XI,
    LAYOUTS,
    active_vector,
    clean_all_candidates,
    clean_observation,
    layout_from_config,
    layout_without_positions,
    make_layout,
)
from beam_project.schemas import BeamCase, BeamGeometry, SensorLayout

from conftest import STEEL, random_case

SCALES = NoiseScales(s_w=1e-3, s_eps=1e-4, source="test")


def test_layouts_are_nested_and_on_candidates():
    order = ["S3", "S5", "S8", "S12"]
    for small, big in zip(order, order[1:]):
        assert set(LAYOUTS[small]) <= set(LAYOUTS[big])
    for name in order:
        lay = make_layout(name, "both")
        assert lay.xi.size == 12 and lay.has_w.sum() == len(LAYOUTS[name]) == lay.has_eps.sum()
    assert make_layout("S8", "w").has_eps.sum() == 0
    assert make_layout("S8", ("eps",)).layout_id == "S8_eps"
    with pytest.raises(KeyError):
        make_layout("S7")
    with pytest.raises(ValueError):
        make_layout("S8", ("temperature",))


def test_layout_from_config_matches_defaults():
    cfg = load_config()
    lay = layout_from_config(cfg)
    assert lay.layout_id == "S8_both"
    np.testing.assert_allclose(lay.xi, CANDIDATE_XI)
    lay2 = layout_without_positions(lay, [0.98, 0.5])
    assert lay2.has_w.sum() == 6 and lay2.has_eps.sum() == 6


def test_clean_observation_matches_field_grid(rng):
    """The 12 candidate positions are points of the 101-point grid -> identical values."""
    c = random_case(rng, K=3)
    r = solve_forward(c)
    w, eps = clean_all_candidates(c)
    idx = np.rint(CANDIDATE_XI * 100).astype(int)
    np.testing.assert_allclose(w, r.w[idx], rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(eps, r.eps_top[idx], rtol=1e-12, atol=1e-18)
    obs = clean_observation(c, make_layout("S3", "both"))
    assert obs.n_active == 6 and np.isnan(obs.w[0])


def test_noise_scales_are_global_rms():
    w = np.array([[1.0, 2.0], [3.0, 4.0]]) * 1e-3
    e = np.array([[1.0, -1.0], [1.0, -1.0]]) * 1e-4
    s = compute_noise_scales(w, e)
    assert s.s_w == pytest.approx(np.sqrt(np.mean(w**2)))
    assert s.s_eps == pytest.approx(1e-4)
    with pytest.raises(ValueError):
        compute_noise_scales(w, e[:1])
    with pytest.raises(ValueError):
        NoiseScales(0.0, 1.0)


def test_noise_statistics_and_pairing():
    clean = np.zeros(12)
    w, e = add_noise(np.zeros((20000, 12)), np.zeros((20000, 12)), 0.05, SCALES, np.random.default_rng(1))
    assert np.std(w) == pytest.approx(0.05 * SCALES.s_w, rel=0.02)
    assert np.std(e) == pytest.approx(0.05 * SCALES.s_eps, rel=0.02)
    w0, e0 = add_noise(clean, clean, 0.0, SCALES, np.random.default_rng(1))
    assert np.all(w0 == 0) and np.all(e0 == 0)
    # same rng state -> same noise per channel for different layouts (paired comparison)
    o3 = make_observation(clean, clean, make_layout("S3"), 0.05, SCALES, np.random.default_rng(7))
    o12 = make_observation(clean, clean, make_layout("S12"), 0.05, SCALES, np.random.default_rng(7))
    np.testing.assert_array_equal(o3.w[o3.mask_w], o12.w[o3.mask_w])


def test_failures_never_remove_everything_and_respect_layout():
    lay = make_layout("S3", "both")
    rng = np.random.default_rng(3)
    for _ in range(200):
        mw, me = sample_failures(lay.has_w, lay.has_eps, rng, n_fail=2, p_missing=0.5)
        assert not np.any(mw & ~lay.has_w) and not np.any(me & ~lay.has_eps)
        assert 1 <= mw.sum() + me.sum() <= 4
    mw, me = sample_failures(lay.has_w, lay.has_eps, rng, n_fail=100)
    assert mw.sum() + me.sum() == 1


def test_missing_channels_are_nan_not_zero(rng):
    c = random_case(rng)
    w, e = clean_all_candidates(c)
    obs = make_observation(w, e, make_layout("S8"), 0.01, SCALES, rng, n_fail=3)
    assert obs.n_active == 13
    assert np.all(np.isnan(obs.w[~obs.mask_w])) and np.all(np.isnan(obs.eps[~obs.mask_eps]))
    assert active_vector(obs, SCALES.s_w, SCALES.s_eps).size == 13


@pytest.mark.parametrize("K", [1, 2, 3])
def test_parametrization_roundtrip_and_validity(K):
    rng = np.random.default_rng(K)
    for _ in range(200):
        v = rng.uniform(0, 1, size=K)
        xi = xi_from_v(v)
        assert is_valid_configuration(xi)
        np.testing.assert_allclose(xi_from_v(v_from_xi(xi)), xi, atol=1e-12)
    shares = rng.dirichlet(np.ones(K + 1), size=50)
    assert all(is_valid_configuration(x) for x in xi_from_shares(shares))
    assert is_valid_configuration(xi_from_v(np.zeros(K))) and is_valid_configuration(xi_from_v(np.ones(K)))


def test_sampled_positions_are_valid_and_uniform():
    rng = np.random.default_rng(0)
    xs = np.array([sample_load_positions(rng, 1, 0.15, 0.95, 0.12)[0] for _ in range(20000)])
    assert xs.min() >= 0.15 and xs.max() <= 0.95
    hist, _ = np.histogram(xs, bins=8, range=(0.15, 0.95))
    assert hist.min() > 0.9 * hist.mean()
    for _ in range(500):
        assert is_valid_configuration(sample_load_positions(rng, 3, 0.15, 0.95, 0.12))


def test_sample_valid_case_respects_filters():
    cfg = load_config()
    rng = np.random.default_rng(11)
    rej = Counter()
    for K in (1, 2, 3):
        case, resp = sample_valid_case(rng, cfg, K=K, rejections=rej)
        assert case.K == K
        g = case.geometry
        assert g.L / g.h_max >= 10 and g.h_max / g.h_min <= 2.5
        assert resp.sigma_max <= 0.5 * case.material.fy and resp.w_max / g.L <= 0.02
        assert is_valid_configuration(case.load_xi)


def test_jacobian_full_rank_with_both_channels(rng):
    c = random_case(rng, K=2)
    s = jacobian_summary(sensitivity_jacobian(c, make_layout("S8", "both"), SCALES))
    assert s["full_rank"] and s["n_obs"] == 16 and np.isfinite(s["cond"])
    # force columns are exact (the response is linear in F)
    J = sensitivity_jacobian(c, make_layout("S8", "both"), SCALES)
    J2 = sensitivity_jacobian(c.with_loads(2 * c.load_F, c.load_xi), make_layout("S8", "both"), SCALES)
    np.testing.assert_allclose(J2[:, :2], J[:, :2], rtol=1e-6)


@pytest.mark.parametrize("channels", ["w", "eps", "both"])
def test_sensors_before_all_loads_see_only_two_resultants(channels):
    """Plan stage 3 'important observation': sensors in front of all loads only see
    sum(F) and sum(F a) -> Jacobian rank <= 2 whatever K is."""
    g = BeamGeometry(1.0, 0.03, 0.05, 0.04, 0.03)
    c = BeamCase.from_xi(g, STEEL, [100, 60, 150], [0.4, 0.6, 0.85])
    lay = SensorLayout(np.array([0.05, 0.1, 0.2, 0.3]), has_w=[channels != "eps"] * 4, has_eps=[channels != "w"] * 4)
    s = jacobian_summary(sensitivity_jacobian(c, lay, SCALES))
    assert s["rank"] <= 2 and not s["full_rank"]
    # and a single equivalent load (same sum F and sum F a) reproduces them exactly
    P, A = c.load_F.sum(), (c.load_F * c.load_xi).sum() / c.load_F.sum()
    eq = c.with_loads([P], [A])
    w1, e1 = clean_all_candidates(c, lay.xi)
    w2, e2 = clean_all_candidates(eq, lay.xi)
    np.testing.assert_allclose(w1, w2, rtol=1e-9)
    np.testing.assert_allclose(e1, e2, rtol=1e-12)


def test_find_alternative_detects_resultant_ambiguity():
    """Two loads close to each other with sensors only in front: a single load fits ~exactly."""
    g = BeamGeometry(1.0, 0.03, 0.05, 0.04, 0.03)
    c = BeamCase.from_xi(g, STEEL, [100, 100], [0.6, 0.8])
    lay = SensorLayout(CANDIDATE_XI, has_w=CANDIDATE_XI <= 0.5, has_eps=CANDIDATE_XI <= 0.5)
    alt = find_alternative(c, lay, SCALES, K_alt=1, rng=np.random.default_rng(0), n_starts=4)
    assert alt is not None and alt["rms"] < 1e-6
    assert alt["F"][0] == pytest.approx(200, rel=1e-4) and alt["xi"][0] == pytest.approx(0.7, abs=1e-4)
