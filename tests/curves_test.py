from __future__ import annotations

import numpy as np
import pytest
from femto.curves import abv
from femto.curves import arctan
from femto.curves import circ
from femto.curves import euler_S2
from femto.curves import euler_S4
from femto.curves import flat_sine
from femto.curves import joined_arc
from femto.curves import rad
from femto.curves import sbend_dx
from femto.curves import septic
from femto.curves import sin
from femto.curves import sine_curvature
from femto.curves import spline
from femto.curves import tapered_arc
from femto.waveguide import Waveguide


@pytest.fixture
def values() -> list[list[float]]:
    dx = [1, 2, 3, 4, 5, 10]
    dy = [-0.1, 0.4, 0.6, 1, -0.08, 0.001]
    dz = [0, 0, 1, 3, 0.54, 0.004]
    return dx, dy, dz


@pytest.mark.parametrize(
    'fx',
    [sin, spline, arctan, rad, abv, euler_S2, euler_S4, sine_curvature, flat_sine, septic, tapered_arc, joined_arc],
)
def test_curves(fx, values):
    disp_x, disp_y, disp_z = values

    for dx, dy, dz in zip(disp_x, disp_y, disp_z):
        x, y, z = fx(dx=dx, dy=dy, dz=dz, radius=10, num_points=100)

        assert pytest.approx(x[-1]) == dx
        assert pytest.approx(y[-1]) == dy
        assert pytest.approx(z[-1]) == dz


def second_derivative(fx, **kwargs):
    x, y, _ = fx(dx=1.0, dy=1.0, dz=0.0, num_points=2001, **kwargs)
    return np.gradient(np.gradient(y, x), x)


@pytest.mark.parametrize(
    'fx, kwargs, peak',
    [
        (sine_curvature, {}, 2 * np.pi),
        (flat_sine, {}, 5.13),
        (flat_sine, {'harmonic': 0.0}, 2 * np.pi),
        (septic, {}, 7.51),
        (tapered_arc, {'ramp': 0.3}, 8 / 1.7),
        (tapered_arc, {'ramp': 0.5}, 8 / 1.5),
        (tapered_arc, {'ramp': 0.5, 'smooth': False}, 8 / 1.5),
        (tapered_arc, {'ramp': 1.0}, 8.0),
    ],
)
def test_smooth_curves_curvature(fx, kwargs, peak):
    d2y = second_derivative(fx, **kwargs)

    assert np.abs(d2y).max() == pytest.approx(peak, rel=5e-3)
    # curvature vanishes at the ends and at the inflection point, and it never jumps
    assert np.abs(d2y[[0, 1000, -1]]).max() < 0.02 * peak
    assert np.abs(np.diff(d2y)).max() < 0.02 * peak


@pytest.mark.parametrize('fx', [tapered_arc, joined_arc])
@pytest.mark.parametrize('ramp', [-0.1, 0.0, 1.1])
def test_ramp_error(fx, ramp):
    with pytest.raises(ValueError):
        fx(dx=1, dy=0.1, dz=0, num_points=100, ramp=ramp)


@pytest.mark.parametrize('harmonic', [-0.1, 0.4])
def test_flat_sine_harmonic_error(harmonic):
    with pytest.raises(ValueError):
        flat_sine(dx=1, dy=0.1, dz=0, num_points=100, harmonic=harmonic)


@pytest.mark.parametrize('ramp', [0.1, 0.5, 1.0])
@pytest.mark.parametrize('start, end', [(True, True), (True, False), (False, True), (False, False)])
def test_joined_arc_ends(ramp, start, end):
    x, y, _ = joined_arc(dx=1, dy=1, dz=0, num_points=4001, ramp=ramp, ramp_start=start, ramp_end=end)
    slope = np.gradient(y, x)
    d2y = np.gradient(slope, x)
    peak = np.abs(d2y).max()

    # parallel to the x-axis at both ends
    assert np.abs(slope[[0, -1]]).max() < 5e-3
    # zero curvature towards a straight segment, full curvature towards another bend
    assert d2y[2] / peak == pytest.approx(0 if start else 1, abs=0.02)
    assert d2y[-3] / peak == pytest.approx(0 if end else -1, abs=0.02)


def test_joined_arc_mirror():
    _, y0, _ = joined_arc(dx=1, dy=1, dz=0, num_points=501, ramp_start=True, ramp_end=False)
    _, y1, _ = joined_arc(dx=1, dy=1, dz=0, num_points=501, ramp_start=False, ramp_end=True)
    np.testing.assert_allclose(y1, 1 - y0[::-1], atol=1e-6)


def test_joined_arc_mzi():
    # MZI without straight sections: the curvature is ramped only at the ends, and it never jumps
    dy, radius = 0.0365, 15
    wg = Waveguide(radius=radius, samplesize=(50, 3))
    wg.start([-2, 0, 0.035]).linear([2, 0, 0])
    for i in range(4):
        ends = {'ramp_start': i == 0, 'ramp_end': i == 3}
        dx = sbend_dx(joined_arc, dy=dy, radius=radius, **ends)
        assert dx < sbend_dx(tapered_arc, dy=dy, radius=radius)
        wg.bend(dy=dy * (-1) ** i, dz=0, fx=joined_arc, disp_x=dx, num_points=1000, **ends)
    wg.linear([2, 0, 0]).end()

    _, k = wg.curvature()
    assert wg.lasty == pytest.approx(0)
    assert wg.curvature_radius.min() == pytest.approx(radius, rel=0.01)
    assert np.abs(np.diff(k[:, 1])).max() < 0.03 / radius


@pytest.mark.parametrize('dy, dz', [(0.0365, 0.0), (-0.0365, 0.0), (0.06, 0.03)])
@pytest.mark.parametrize('fx', [circ, sin, spline, sine_curvature, flat_sine, septic, tapered_arc, joined_arc])
def test_sbend_dx(fx, dy, dz):
    if fx in (circ, sin) and dz:
        pytest.skip('the z-profile of the curve is different from the y-profile')
    dx = sbend_dx(fx, dy=dy, dz=dz, radius=15)

    wg = Waveguide(radius=15, samplesize=(50, 3))
    wg.start([-2, 0, 0.035]).linear([2, 0, 0]).bend(dy=dy, dz=dz, fx=fx, disp_x=dx, num_points=1000)
    wg.linear([2, 0, 0]).end()
    assert wg.curvature_radius[5:-5].min() == pytest.approx(15, rel=0.02)


def test_sbend_dx_circular():
    assert sbend_dx(circ, dy=0.0365, radius=15) == pytest.approx(Waveguide.get_sbend_parameter(0.0365, 15)[1])


def test_sbend_dx_scaling():
    # four times the radius, twice the length
    assert sbend_dx(septic, dy=0.04, radius=60) == pytest.approx(2 * sbend_dx(septic, dy=0.04, radius=15), rel=2e-3)


@pytest.mark.parametrize('dy, radius', [(0.0, 15), (0.04, 0), (0.04, -1), (10, 1)])
def test_sbend_dx_error(dy, radius):
    with pytest.raises(ValueError):
        sbend_dx(sin, dy=dy, radius=radius)
