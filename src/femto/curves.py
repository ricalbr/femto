from __future__ import annotations

from typing import Any
from typing import Callable

import numpy as np
import numpy.typing as npt
import scipy.integrate as integrate
from femto.helpers import path_curvature
from scipy import optimize
from scipy import special
from scipy.interpolate import BPoly

# Define array types
nparray = npt.NDArray[np.float64]
ptarray = tuple[nparray, nparray, nparray]


def euler(radius: float, theta: float, dz: float, num_points: int, **kwargs: Any | None) -> ptarray:
    L = 2 * abs(radius) * theta  # total length of the Euler bend
    f = np.sqrt(np.pi * abs(radius) * L)  # Fresnel integral function are defined as function of (pi*t^2/2)

    t = np.linspace(0, L, num_points // 2)
    y, x = special.fresnel(t / f)
    z = np.linspace(0, dz, x.size)
    return f * x, f * y, z


def sin(dx: float, dy: float, dz: float, num_points: int, flat_peaks: float = 0, **kwargs: Any | None) -> ptarray:
    x = np.linspace(0, dx, num_points)
    tmp_cos = np.cos(np.pi / dx * x)
    y = 0.5 * dy * (1 - np.sqrt((1 + flat_peaks**2) / (1 + flat_peaks**2 * tmp_cos**2)) * tmp_cos)
    z = 0.5 * dz * (1 - np.cos(np.pi / dx * x))
    return x, y, z


def double_sin(dy1: float, dy2: float, radius: float, num_points: int = 100, **kwargs: Any | None) -> ptarray:
    # First part of the curve, sinusoidal S-bend with dy1 y-displacement
    dx1 = np.sqrt(4 * np.abs(dy1) * radius - dy1**2)
    x1, y1, _ = sin(dx=dx1, dy=dy1, dz=0, num_points=num_points, flat_peaks=0)

    # Second part of the curve, sinusoidal S-bend with dy2 y-displacement and dx2 x-displacement to match the curvature
    # of the first section.
    # Closed form: dx2 = np.sqrt(4*np.abs(dy2)*radius - np.abs(dy1*dy2))
    dx2 = dx1 * np.sqrt(np.abs(dy2 / dy1))
    x2, y2, _ = sin(dx=dx2, dy=dy2, dz=0, num_points=num_points, flat_peaks=0)

    x = np.concatenate([x1, x2 + x1[-1]])
    y = np.concatenate([y1, y2 + y1[-1]])
    z = np.zeros_like(x)

    return x, y, z


def jack_curve(dx: float, dy: float, dz: float, num_points: int, **kwargs: Any | None) -> ptarray:
    dx1 = dx
    dx2 = kwargs['dx2'] or dx1

    k = np.pi / (2 * dx1 + dx2)
    C = np.sqrt(2 / 3)
    A = dy / (np.cos(np.arcsin(C)) - np.cos(3 * np.arcsin(C)))
    x = np.linspace(0, dx, num_points)
    y = A * (np.cos(k * x) - np.cos(3 * k * x))
    z = np.linspace(0, dz, x.size)
    return x, y, z


def spline(
    dx: float,
    dy: float,
    dz: float,
    num_points: int,
    y_derivatives: tuple[tuple[float, float], tuple[float, float]] = ((0.0, 0.0), (0.0, 0.0)),
    z_derivatives: tuple[tuple[float, float], tuple[float, float]] = ((0.0, 0.0), (0.0, 0.0)),
    **kwargs: Any | None,
) -> ptarray:
    """Spline curve.

    Returns a spline curve with the specified derivatives at the endpoints.

    Parameters
    ----------
    dx: float
        x-displacement of the curve [mm].
    dy: float
        y-displacement of the curve [mm].
    dz: float
        z-displacement of the curve [mm].
    num_points: int
        Number of points in the curve.
    y_derivatives: tuple, optional
        Derivatives at the start and end points for the y-coordinate.
        Format: ((y'(0), y''(0)), (y'(dx), y''(dx))).
    z_derivatives: tuple, optional
        Derivatives at the start and end points for the z-coordinate.
        Format: ((z'(0), z''(0)), (z'(dx), z''(dx))).

    Returns
    -------
    tuple
        (x, y, z) coordinates of the spline curve.
    """
    x = np.linspace(0, dx, num_points)
    y = BPoly.from_derivatives([0, dx], [[0, *y_derivatives[0]], [dy, *y_derivatives[-1]]])(x)
    z = BPoly.from_derivatives([0, dx], [[0, *z_derivatives[0]], [dz, *z_derivatives[-1]]])(x)
    return x, y, z


def spline_bridge(dx: float, dy: float, dz: float, num_points: int, **kwargs: Any | None) -> ptarray:
    """Spline bridge curve.

    Returns a symmetric bridge curve composed of two spline segments.
    The first segment goes from (0, 0, 0) to (dx/2, dy/2, dz) with matching
    derivatives at the junction. The second segment goes to (dx, dy, 0).

    Parameters
    ----------
    dx: float
        x-displacement of the bridge [mm].
    dy: float
        y-displacement of the bridge [mm].
    dz: float
        z-displacement (height) of the bridge [mm].
    num_points: int
        Number of points in the curve.

    Returns
    -------
    tuple
        (x, y, z) coordinates of the bridge curve.
    """
    xi, yi, zi = spline(
        dx=dx / 2,
        dy=dy / 2,
        dz=dz,
        num_points=num_points // 2,
        y_derivatives=((0.0, 0.0), (dy / dx, 0.0)),
        z_derivatives=((0.0, 0.0), (0.0, 0.0)),
    )
    xf, yf, zf = spline(
        dx=dx / 2,
        dy=dy / 2,
        dz=-dz,
        num_points=num_points // 2,
        y_derivatives=((dy / dx, 0.0), (0.0, 0.0)),
        z_derivatives=((0.0, 0.0), (0.0, 0.0)),
    )
    return np.append(xi, xf + xi[-1]), np.append(yi, yf + yi[-1]), np.append(zi, zf + zi[-1])


def tanh(dx: float, dy: float, dz: float, num_points: int, s: float = 1.0, **kwargs: Any | None) -> ptarray:
    x = np.linspace(-dx / 2, dx / 2, num_points)
    y = dy / 2 * np.tanh(x * s)
    z = np.linspace(0, dz, x.size)
    return x + dx / 2, y + dy / 2, z


def erf(dx: float, dy: float, dz: float, num_points: int, s: float = 1.0, **kwargs: Any | None) -> ptarray:
    x = np.linspace(-dx / 2, dx / 2, num_points)
    y = dy / 2 * (1 + special.erf(x * s))
    z = np.linspace(0, dz, x.size)
    return x + dx / 2, y, z


def arctan(dx: float, dy: float, dz: float, num_points: int, s: float = 1.0, **kwargs: Any | None) -> ptarray:
    x = np.linspace(-dx / 2, dx / 2, num_points)
    y = 2 / np.pi * np.arctan(np.pi * (x * s) / 2)
    z = np.linspace(0, dz, x.size)
    return x + dx / 2, y * dy / (y[-1] - y[0]) + dy / 2, z


def rad(dx: float, dy: float, dz: float, num_points: int, s: float = 1.0, **kwargs: Any | None) -> ptarray:
    x = np.linspace(-dx / 2, dx / 2, num_points)
    y = x * s / (np.sqrt(1 + (x * s) ** 2))
    z = np.linspace(0, dz, x.size)
    return x + dx / 2, y * dy / (y[-1] - y[0]) + dy / 2, z


def abv(dx: float, dy: float, dz: float, num_points: int, s: float = 1.0, **kwargs: Any | None) -> ptarray:
    x = np.linspace(-dx / 2, dx / 2, num_points)
    y = x * s * 1 / (1 + abs(x * s))
    z = np.linspace(0, dz, x.size)
    return x + dx / 2, y * dy / (y[-1] - y[0]) + dy / 2, z


def euler_S2(
    dx: float,
    dy: float,
    dz: float,
    radius: float,
    num_points: int,
    theta: float = np.pi / 24,
    n: int = 1,
    **kwargs: Any | None,
) -> ptarray:
    k = 1 / (theta**n * radius ** (n + 1) * (n + 1) ** n)
    s_f = (theta * (n + 1) / k) ** (1 / (n + 1))
    s_vals = np.linspace(0, s_f, num_points // 2)

    x1 = np.array([integrate.quad(lambda var: np.cos(k * var ** (n + 1) / (n + 1)), 0, s)[0] for s in s_vals])
    y1 = np.array([integrate.quad(lambda var: np.sin(k * var ** (n + 1) / (n + 1)), 0, s)[0] for s in s_vals])

    # first, rotate by the final angle
    x2_data, y2_data = np.dot(-np.eye(2), np.stack([x1, y1], 0))
    x2_data, y2_data = x2_data[::-1] + 2 * x1[-1], y2_data[::-1] + 2 * y1[-1]

    x_data = np.concatenate([x1, x2_data], 0)
    y_data = np.concatenate([y1, y2_data], 0)

    x = x_data * dx / x_data[-1]
    y = y_data * dy / y_data[-1]
    z = np.linspace(0, dz, x.size)
    return x, y, z


def euler_S4(
    dx: float,
    dy: float,
    dz: float,
    radius: float,
    num_points: int,
    theta: float = np.pi / 24,
    n: int = 1,
    **kwargs: Any | None,
) -> ptarray:
    k = 1 / (theta**n * radius ** (n + 1) * (n + 1) ** n)
    s_f = (theta * (n + 1) / k) ** (1 / (n + 1))
    s_vals = np.linspace(0, s_f, num_points // 2)

    x1 = np.array([integrate.quad(lambda var: np.cos(k * var ** (n + 1) / (n + 1)), 0, s)[0] for s in s_vals])
    y1 = np.array([integrate.quad(lambda var: np.sin(k * var ** (n + 1) / (n + 1)), 0, s)[0] for s in s_vals])

    x2, y2 = np.dot(
        np.array([[np.cos(2 * theta), np.sin(2 * theta)], [-np.sin(2 * theta), np.cos(2 * theta)]]),
        np.stack([x1, y1], 0),
    )
    x2, y2 = -x2[::-1] + x2[-1] + x1[-1], y2[::-1] - y2[-1] + y1[-1]
    x21 = np.concatenate([x1, x2], 0)
    y21 = np.concatenate([y1, y2], 0)

    x2, y2 = np.dot(np.array([[-1, 0], [0, -1]]), np.stack([x21, y21], 0))
    x2, y2 = x2[::-1] - x2[-1] + x21[-1], y2[::-1] - y2[-1] + y21[-1]
    x_data, y_data = np.concatenate([x21, x2], 0), np.concatenate([y21, y2], 0)

    x = x_data * dx / x_data[-1]
    y = y_data * dy / y_data[-1]
    z = np.linspace(0, dz, x.size)
    return x, y, z


def arc(dy: float, dz: float, num_points: int, radius: float, theta_offset: float = 0, **kwargs: Any | None) -> ptarray:
    thetaf = np.arccos(1 - np.abs(dy) / (2 * radius))
    theta = theta_offset - np.pi / 2 + np.linspace(0, thetaf, num_points)
    x, y = radius * np.cos(theta), radius * (np.sin(theta) + 1)
    z = np.linspace(0, dz, x.size)
    return x, y, z


def circ(dy: float, dz: float, num_points: int, radius: float, **kwargs: Any | None) -> ptarray:
    x1, y1, _ = arc(dy=dy, dz=dz / 2, num_points=num_points, radius=radius, theta_offset=0)
    x2, y2, _ = arc(dy=dy, dz=dz / 2, num_points=num_points, radius=radius, theta_offset=np.pi)

    # Normalize the x2, y2 arrays, flip them and add the last point of x1, y1
    x2 = np.flip(x2 - x2[-1]) + x1[-1]
    y2 = np.flip(y2 - y2[-1]) + y1[-1]

    x = np.concatenate([x1, x2], 0)
    y = np.concatenate([y1, y2], 0)
    z = np.linspace(0, dz, x.size)

    return x, np.sign(dy) * y, z


def _integrate_curvature(k: nparray, num_points: int) -> nparray:
    """Integrate twice (trapezoidal rule) a curvature profile, and normalize the result to a unit displacement."""
    slope = np.concatenate([[0.0], np.cumsum(k[1:] + k[:-1])])
    profile = np.concatenate([[0.0], np.cumsum(slope[1:] + slope[:-1])])
    return np.interp(np.linspace(0, 1, num_points), np.linspace(0, 1, k.size), profile / profile[-1])


def sine_curvature(dx: float, dy: float, dz: float, num_points: int, **kwargs: Any | None) -> ptarray:
    """S-bend with sinusoidal curvature.

    The curvature is a full period of a sine: it is zero at both ends and at the inflection point, so there are no
    curvature jumps when the bend is joined to straight segments. For small slopes, the minimum curvature radius is
    ``dx**2 / (2 * pi * dy)``.

    Parameters
    ----------
    dx: float
        x-displacement of the curve [mm].
    dy: float
        y-displacement of the curve [mm].
    dz: float
        z-displacement of the curve [mm].
    num_points: int
        Number of points in the curve.

    Returns
    -------
    tuple
        (x, y, z) coordinates of the curve.
    """
    u = np.linspace(0, 1, num_points)
    profile = u - np.sin(2 * np.pi * u) / (2 * np.pi)
    return dx * u, dy * profile, dz * profile


def flat_sine(
    dx: float,
    dy: float,
    dz: float,
    num_points: int,
    harmonic: float = 0.2,
    **kwargs: Any | None,
) -> ptarray:
    """S-bend with flattened sinusoidal curvature.

    A third harmonic flattens the peaks of the curvature of ``sine_curvature``, so that the bend is shorter for the same
    minimum radius. The curvature is still zero at both ends and at the inflection point. For small slopes and with the
    default value of ``harmonic``, the minimum curvature radius is ``dx**2 / (5.13 * dy)``.

    Parameters
    ----------
    dx: float
        x-displacement of the curve [mm].
    dy: float
        y-displacement of the curve [mm].
    dz: float
        z-displacement of the curve [mm].
    num_points: int
        Number of points in the curve.
    harmonic: float, optional
        Amplitude of the third harmonic relative to the fundamental, in the interval [0, 1/3]. With 0 the curve is
        equal to ``sine_curvature``. The default value is 0.2, which gives the shortest bend.

    Returns
    -------
    tuple
        (x, y, z) coordinates of the curve.
    """
    if not 0 <= harmonic <= 1 / 3:
        raise ValueError(f'harmonic should be in the interval [0, 1/3]. Given {harmonic}.')

    u = np.linspace(0, 1, num_points)
    ripple = np.sin(2 * np.pi * u) / (2 * np.pi) + harmonic * np.sin(6 * np.pi * u) / (18 * np.pi)
    profile = u - ripple / (1 + harmonic / 3)
    return dx * u, dy * profile, dz * profile


def septic(dx: float, dy: float, dz: float, num_points: int, **kwargs: Any | None) -> ptarray:
    """S-bend with a 7th-order polynomial profile.

    Slope, curvature and rate of change of the curvature are all zero at both ends. For small slopes, the minimum
    curvature radius is ``dx**2 / (7.51 * dy)``.

    Parameters
    ----------
    dx: float
        x-displacement of the curve [mm].
    dy: float
        y-displacement of the curve [mm].
    dz: float
        z-displacement of the curve [mm].
    num_points: int
        Number of points in the curve.

    Returns
    -------
    tuple
        (x, y, z) coordinates of the curve.
    """
    u = np.linspace(0, 1, num_points)
    profile = u**4 * (35 - 84 * u + 70 * u**2 - 20 * u**3)
    return dx * u, dy * profile, dz * profile


def tapered_arc(
    dx: float,
    dy: float,
    dz: float,
    num_points: int,
    ramp: float = 0.5,
    smooth: bool = True,
    **kwargs: Any | None,
) -> ptarray:
    """S-bend made of two arcs with gradual curvature transitions.

    Each half of the bend ramps the curvature up from zero, keeps it constant and ramps it down to zero. For small
    slopes, the minimum curvature radius is ``dx**2 * (2 - ramp) / (8 * dy)``.

    Parameters
    ----------
    dx: float
        x-displacement of the curve [mm].
    dy: float
        y-displacement of the curve [mm].
    dz: float
        z-displacement of the curve [mm].
    num_points: int
        Number of points in the curve.
    ramp: float, optional
        Fraction of each half of the bend used by the curvature ramps, in the interval (0, 1]. Small values approach
        the circular S-bend, with 1 there is no section with constant curvature. The default value is 0.5.
    smooth: bool, optional
        If ``True`` the ramps are raised cosines, otherwise they are linear (partial Euler bend). The default value is
        ``True``.

    Returns
    -------
    tuple
        (x, y, z) coordinates of the curve.
    """
    if not 0 < ramp <= 1:
        raise ValueError(f'ramp should be in the interval (0, 1]. Given {ramp}.')

    # Curvature profile on a fine grid, independent of the number of points of the curve
    t = np.linspace(0, 1, 20001)
    half = 2 * np.minimum(t, 1 - t)
    k = np.clip(2 * np.minimum(half, 1 - half) / ramp, 0, 1)
    if smooth:
        k = np.sin(np.pi / 2 * k) ** 2
    k = np.where(t <= 0.5, k, -k)

    profile = _integrate_curvature(k, num_points)
    return dx * np.linspace(0, 1, num_points), dy * profile, dz * profile


def joined_arc(
    dx: float,
    dy: float,
    dz: float,
    num_points: int,
    ramp: float = 0.5,
    ramp_start: bool = True,
    ramp_end: bool = False,
    **kwargs: Any | None,
) -> ptarray:
    """S-bend to be joined to other bends without curvature jumps.

    The curvature is ramped only at the ends that meet a straight segment. The other ends are kept at full curvature,
    to be joined directly to another bend that turns in the same direction, such as the second bend of a coupler with
    zero interaction length. This makes the S-bend shorter than ``tapered_arc``.

    The curvature is continuous at the joint only if the two bends have the same minimum radius. Use ``sbend_dx`` to
    compute the length of each of them.

    Parameters
    ----------
    dx: float
        x-displacement of the curve [mm].
    dy: float
        y-displacement of the curve [mm].
    dz: float
        z-displacement of the curve [mm].
    num_points: int
        Number of points in the curve.
    ramp: float, optional
        Length of the curvature transitions, in the interval (0, 1]. The ramps at the ends are ``ramp * dx / 4`` long,
        the inversion of the curvature at the inflection point is ``ramp * dx / 2`` long. The default value is 0.5.
    ramp_start: bool, optional
        Flag to ramp the curvature from zero at the start of the bend. The default value is ``True``.
    ramp_end: bool, optional
        Flag to ramp the curvature to zero at the end of the bend. The default value is ``False``.

    Returns
    -------
    tuple
        (x, y, z) coordinates of the curve.
    """
    if not 0 < ramp <= 1:
        raise ValueError(f'ramp should be in the interval (0, 1]. Given {ramp}.')

    t = np.linspace(0, 1, 20001)

    def step(v: nparray) -> nparray:
        return np.asarray(np.sin(np.pi / 2 * np.clip(v, 0, 1)) ** 2)

    def curvature(inflection: float) -> nparray:
        k = 1 - 2 * step((t - inflection) / (ramp / 2) + 0.5)
        if ramp_start:
            k = k * step(t / (ramp / 4))
        if ramp_end:
            k = k * step((1 - t) / (ramp / 4))
        return k

    # Place the inflection point such that the two ends of the bend are parallel
    inflection = optimize.brentq(lambda v: np.sum(curvature(v)[1:] + curvature(v)[:-1]), 0.25, 0.75)
    profile = _integrate_curvature(curvature(inflection), num_points)
    return dx * np.linspace(0, 1, num_points), dy * profile, dz * profile


def sbend_dx(
    fx: Callable[..., ptarray],
    dy: float,
    radius: float,
    dz: float = 0.0,
    **kwargs: Any | None,
) -> float:
    """Length of an S-bend with a given minimum curvature radius.

    Compute the `x`-displacement for which the tightest point of the ``fx`` profile has a curvature radius equal to
    ``radius``. The result can be used as the ``disp_x`` argument of the ``Waveguide`` methods.

    Parameters
    ----------
    fx: Callable
        Function that returns a triple of (`x`, `y`, `z`) coordinates describing the profile of the S-bend.
    dy: float
        y-displacement of the S-bend [mm].
    radius: float
        Minimum curvature radius [mm].
    dz: float, optional
        z-displacement of the S-bend [mm]. The default value is 0.0.
    kwargs: optional
        Additional arguments for the `fx` function.

    Returns
    -------
    float
        `x`-displacement of the S-bend [mm].
    """
    if radius <= 0:
        raise ValueError(f'Radius should be a positive value. Given {radius}.')
    disp = float(np.hypot(dy, dz))
    if disp == 0:
        raise ValueError('The displacement of the S-bend is zero.')
    if disp >= 4 * radius:
        raise ValueError(f'Displacement {disp} is too large for a S-bend of radius {radius}.')

    # Start from the circular S-bend. The curvature scales as 1/dx**2, few iterations are enough to converge.
    dx = float(np.sqrt(4 * radius * disp - disp**2))
    for _ in range(50):
        points = np.stack(fx(dx=dx, dy=dy, dz=dz, num_points=2001, **dict(kwargs, radius=radius)), axis=1)
        curvature = np.linalg.norm(path_curvature(points)[1], axis=1)
        ratio = float(radius * curvature.max())
        if abs(ratio - 1) < 1e-3:
            return dx
        dx *= np.sqrt(ratio)
    raise ValueError(f'Cannot find an x-displacement with minimum radius {radius} for the given curve.')


def series(curve: ptarray, n: int) -> ptarray:
    x1, y1, z1 = curve
    x, y, z = np.array([]), np.array([]), np.array([])

    for i in range(0, n):
        x2 = x1 + x1[-1] * i
        y2 = ((-1) ** i) * y1 + y1[-1] * (1 - (-1) ** i) / 2
        z2 = ((-1) ** i) * z1 + z1[-1] * (1 - (-1) ** i) / 2
        x = np.append(x, x2)
        y = np.append(y, y2)
        z = np.append(z, z2)
    return x, y, z


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    # x, y, z = spline(0.5, 0.3, dz=0.0, num_points=100)
    # x, y, z = sin(dx=0.5, dy=0.6, dz=0.0, num_points=100, flat_peaks=1)
    x, y, z = double_sin(dx=0.5, dy1=0.045, dz=0.0, dy2=-0.077, radius=10, num_points=100, flat_peaks=0)
    # x, y, z = spline_bridge(dx=5, dy=0.06, dz=0.03, num_points=100)
    # x, y, z = tanh(dx=10, dy=0.08, dz=0, num_points=200)
    # x, y, z = tanh(dx=1000, dy=0.04, dz=0, num_points=200, s=1/200)
    # z, y, z = erf(dx=10, dy=0.08, dz=0, num_points=200)
    # z, y, z = arctan(dx=10, dy=0.08, dz=0, num_points=200)
    # z, y, z = rad(dx=10, dy=0.08, dz=0, num_points=200)
    # z, y, z = abv(dx=10, dy=0.08, dz=0, num_points=200)
    # x, y, z = euler_S2(theta=np.pi / 24, radius=15000, dx=5, dy=0.40, dz=0, n=1, num_points=1000)
    # x, y, z = euler_S4(theta=np.pi / 24, radius=15000, dx=5, dy=0.40, dz=0, n=1, num_points=1000)
    # x, y, z = circ(dx=5, dy=-0.40, dz=0, num_points=1000, radius=10)

    # x, y, _ = series(erf(s=1, dy=0.040, dx=5, dz=0, num_points=100), 6)

    plt.figure(1)
    plt.clf()
    plt.plot(x, y)
    plt.show()
