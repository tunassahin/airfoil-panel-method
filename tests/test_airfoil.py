import numpy as np
import pytest

import airfoil as af


# ---------------------------------------------------------------- geometry

def test_naca_geometry_closed_and_thickness():
    nodes = af.naca4("0012", 200)
    assert np.allclose(nodes[0], nodes[-1], atol=1e-12)          # closed trailing edge
    x, y = nodes[:, 0], nodes[:, 1]
    assert x.min() == pytest.approx(0.0, abs=1e-12)
    assert x.max() == pytest.approx(1.0, abs=1e-12)
    assert np.ptp(y) == pytest.approx(0.12, rel=0.01)            # 12 % thick
    assert np.allclose(y[:101], -y[100:][::-1], atol=1e-12)      # symmetric section


def test_bad_codes_rejected():
    with pytest.raises(ValueError):
        af.naca4("23012")
    with pytest.raises(ValueError):
        af.naca4("0012", 101)


# ---------------------------------------------------------------- inviscid vs exact

def test_lift_matches_exact_karman_trefftz():
    nodes, _, cl_exact = af.karman_trefftz(n=200, alpha_deg=4.0)
    inv = af.solve_inviscid(nodes, 4.0)
    assert inv.cl == pytest.approx(cl_exact, rel=1e-3)


def test_pressure_matches_exact_karman_trefftz():
    nodes, cp_exact, _ = af.karman_trefftz(n=200, alpha_deg=4.0)
    inv = af.solve_inviscid(nodes, 4.0)
    cp_mid = 0.5 * (cp_exact[:-1] + cp_exact[1:])
    body = (inv.xc > 0.01) & (inv.xc < 0.97)
    assert np.max(np.abs(inv.cp[body] - cp_mid[body])) < 0.05


def test_second_order_convergence():
    errs = []
    for n in (80, 320):
        nodes, _, cl_exact = af.karman_trefftz(n=n, alpha_deg=4.0)
        errs.append(abs(af.solve_inviscid(nodes, 4.0).cl - cl_exact))
    assert errs[1] < errs[0] / 10           # 4x panels -> >10x smaller error


def test_symmetric_airfoil_at_zero_alpha():
    inv = af.solve_inviscid(af.naca4("0012"), 0.0)
    assert abs(inv.cl) < 1e-10
    assert abs(inv.cm_quarter) < 1e-10


def test_lift_slope_includes_thickness_effect():
    # thick airfoils exceed the thin-airfoil 2*pi slope by roughly (1 + 0.77 t/c)
    nodes = af.naca4("0012")
    slope = af.solve_inviscid(nodes, 5.0).cl / np.radians(5.0)
    assert slope == pytest.approx(2 * np.pi * (1 + 0.77 * 0.12), rel=0.02)


@pytest.mark.parametrize("code", ["2412", "4412"])
def test_zero_lift_angle_vs_thin_airfoil_theory(code):
    nodes = af.naca4(code)
    c0, c5 = af.solve_inviscid(nodes, 0.0).cl, af.solve_inviscid(nodes, 5.0).cl
    alpha_l0 = -5.0 * c0 / (c5 - c0)
    assert alpha_l0 == pytest.approx(af.thin_airfoil_alpha_l0(code), abs=0.2)


def test_circulation_and_pressure_lift_agree():
    inv = af.solve_inviscid(af.naca4("2412"), 4.0)
    assert inv.cl_pressure == pytest.approx(inv.cl, rel=0.01)


# ---------------------------------------------------------------- boundary layer

S = np.linspace(0.0, 1.0, 2001)
U = np.ones_like(S)


def test_laminar_flat_plate_vs_blasius():
    re = 1e5
    surf = af.march(S, U, re)
    assert not surf.turbulent.any()
    assert 2 * surf.theta[-1] == pytest.approx(1.328 / np.sqrt(re), rel=0.02)


def test_turbulent_flat_plate_vs_prandtl():
    re = 1e7
    surf = af.march(S, U, re, force_turbulent_at=0.0)
    assert 2 * surf.theta[-1] == pytest.approx(0.074 * re ** -0.2, rel=0.05)
    assert 1.3 < surf.H[-1] < 1.45


def test_michel_transition_on_flat_plate():
    surf = af.march(S, U, 1e7)
    k = np.argmax(surf.turbulent)
    assert 1e6 < S[k] * 1e7 < 5e6            # natural transition near Re_x ~ 2-3 million


# ---------------------------------------------------------------- full analysis

def test_naca0012_drag_vs_experiment():
    # Abbott & von Doenhoff, NACA 0012, Re = 6e6, smooth: cd0 ~ 0.0057
    r = af.analyse("0012", 0.0, 6e6)
    assert r.attached
    assert r.cd == pytest.approx(0.0057, rel=0.15)


def test_drag_trends():
    free = af.analyse("0012", 0.0, 3e6).cd
    assert af.analyse("0012", 4.0, 3e6).cd > free           # drag rises with alpha
    assert af.analyse("0012", 0.0, 3e6, trip_x=0.05).cd > free  # tripping adds drag
    assert af.analyse("0012", 0.0, 1e7).cd < free           # and falls with Re


def test_transition_moves_forward_on_suction_side():
    r0, r4 = af.analyse("0012", 0.0, 3e6), af.analyse("0012", 4.0, 3e6)
    assert r4.upper.x_transition < r0.upper.x_transition
    assert r4.lower.x_transition > r0.lower.x_transition


def test_trailing_edge_separation_flagged():
    assert not af.analyse("4412", 8.0, 3e6).attached


@pytest.mark.parametrize("code", ["2012", "0000", "2400"])
def test_impossible_sections_are_rejected(code):
    """Camber without a position used to end in a division by zero, zero thickness in a
    lift coefficient of a body that encloses nothing."""
    with pytest.raises(ValueError):
        af.analyse(code, 2.0)
