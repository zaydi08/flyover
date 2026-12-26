"""From a traced curve to the measured flyover the search takes."""

from __future__ import annotations

import numpy as np

from .extract import AudioError
from .ripple import Ripple
from .trace import Curve


def curve_to_event(curve: Curve, kind: str = "propeller"):
    """Fit speed, distance and closest time. Raises AudioError if the curve can't pin them down.

    A jet can be traced two ways. Its falling engine tone gives the same Event as a propeller's. The
    ripple of its ground echo sinks and climbs again, and gives a Ripple: the closest time, and
    distance / speed as one number.
    """
    if kind == "jet" and curve.ok and _is_ripple(curve):
        return _ripple(curve)
    # Imported here so that showing a spectrogram doesn't load the search code.
    from ..physics import fit_flyby
    from ..sim import Event

    if not curve.ok:
        raise AudioError(curve.error)
    fit = fit_flyby(curve.times, curve.freqs)
    if fit is None or fit.sd[2] / fit.d > 0.25 or not (20 < fit.v < 200 and 80 < fit.d < 6000):
        raise AudioError("This curve is too short or too faint to tell how far away the plane was.")
    # Point-to-point scatter, which the fit's own shape errors don't affect.
    noise = max(float(np.std(np.diff(curve.freqs, 2))) / np.sqrt(6), 0.1)
    return Event(fit.tca, fit.v, fit.d, fit.cov, fit.info, fit.chi2, curve.times, curve.freqs, noise)


def _is_ripple(curve: Curve) -> bool:
    # Only a ripple is drawn from its formula, so only a ripple fits a parabola in pitch**2 exactly.
    t, y = curve.times - curve.times.mean(), curve.freqs**2 / np.mean(curve.freqs**2)
    fit = np.polyfit(t, y, 2)
    return fit[0] > 0 and float(np.abs(np.polyval(fit, t) - y).max()) < 1e-6


def _ripple(curve: Curve) -> Ripple:
    # pitch**2 is a parabola in time: p**2 * (1 + ((t - time) / tau)**2)
    middle = curve.times.mean()
    a, b, c = np.polyfit(curve.times - middle, curve.freqs**2, 2)
    low = c - b * b / (4 * a) if a > 0 else 0
    if low <= 0 or not curve.times[0] <= middle - b / (2 * a) <= curve.times[-1]:
        raise AudioError("This curve doesn't show the jet at its closest.")
    return Ripple(float(middle - b / (2 * a)), float(np.sqrt(low / a)), curve.z)
