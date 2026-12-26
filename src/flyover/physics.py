"""Sound from a moving aircraft: what a fixed listener hears, and how to read it back.

A straight pass is described by four numbers: f0 (pitch at closest approach), v (speed),
d (closest slant distance) and tca, the moment the sound emitted at closest approach
*arrives*. All radial velocities are taken at the emission time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

C_STANDARD = 340.0


def straight_flyby(ta, f0, v, d, tca, c=C_STANDARD):
    """Heard frequency at arrival times ta for a straight, level, constant-speed pass."""
    s = np.asarray(ta, float) - tca + d / c  # arrival measured from emission at closest approach
    a = c * c - v * v
    x = (c * c * s - np.sqrt(c**4 * s * s - a * (c * c * s * s - d * d))) / a  # emission time
    r = np.sqrt(d * d + (v * x) ** 2)
    return f0 / (1 + v * v * x / (r * c))


def heard_curve(te, pos, c=C_STANDARD, wind=(0.0, 0.0)):
    """Arrival time, frequency ratio and range for an arbitrary path.

    te: emission times; pos: (n, 3) metres east, north, up relative to the listener.
    Uniform wind carries the wavefront: |pos + wind * tau| = c * tau, solved for the delay tau.
    The frequency ratio is dte/dta, which holds for any path and any uniform wind.
    """
    te, pos = np.asarray(te, float), np.asarray(pos, float)
    w = np.array([wind[0], wind[1], 0.0])
    rng = np.sqrt((pos**2).sum(1))
    a = c * c - w @ w
    b = pos @ w
    tau = (b + np.sqrt(b * b + a * rng**2)) / a
    ta = te + tau
    return ta, 1 / np.gradient(ta, te), rng


@dataclass
class Flyby:
    f0: float
    v: float
    d: float
    tca: float
    sd: np.ndarray  # one-sigma errors in the order f0, v, d, tca
    rms: float
    cov: np.ndarray  # covariance of (tca, v, ln d) with f0 marginalised
    info: np.ndarray  # J^T J of (f0, v, ln d, tca) for unit frame noise
    chi2: float  # sum of squared residuals in Hz^2


def fit_flyby(t, f, c=C_STANDARD) -> Flyby | None:
    """Least-squares fit of a straight pass; None if it does not converge to a physical one."""
    t, f = np.asarray(t, float), np.asarray(f, float)
    hi, lo = np.percentile(f, 97), np.percentile(f, 3)
    f0 = (hi + lo) / 2
    v = np.clip(c * (hi - lo) / (hi + lo), 15, 150)
    tm = t[np.argmin(np.abs(f - f0))]

    def resid(p):
        return straight_flyby(t, p[0], p[1], np.exp(p[2]), p[3], c) - f

    best = None
    for d in (300.0, 1000.0, 2500.0):
        r = least_squares(
            resid, [f0, v, np.log(d), tm], x_scale=[1, 5, 0.2, 1],
            bounds=([0.5 * f0, 5, np.log(20), t[0] - 30], [2 * f0, 250, np.log(20000), t[-1] + 30]),
        )  # fmt: skip
        if best is None or r.cost < best.cost:
            best = r
    s2 = 2 * best.cost / max(len(t) - 4, 1)
    try:
        cov = np.linalg.inv(best.jac.T @ best.jac) * s2
    except np.linalg.LinAlgError:
        return None
    f0, v, logd, tca = best.x
    if np.any(np.diag(cov) <= 0):
        return None
    sd = np.sqrt(np.diag(cov)) * [1, 1, np.exp(logd), 1]
    if np.any(best.active_mask) or not np.all(np.isfinite(sd)):
        return None
    return Flyby(
        f0,
        v,
        float(np.exp(logd)),
        tca,
        sd,
        float(np.sqrt(s2)),
        cov[np.ix_([3, 1, 2], [3, 1, 2])],
        best.jac.T @ best.jac,
        2 * best.cost,
    )
