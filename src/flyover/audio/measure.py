"""From a traced curve to the measured flyover the search takes."""

from __future__ import annotations

import numpy as np

from .extract import AudioError
from .ripple import LN_TAU_SD, TIME_SD, Ripple
from .trace import Curve

# How sure a find is of being an aircraft at all, by the detector's word for it. None is a box drawn by
# hand. Rough, from how often finds matched tracked aircraft, allowing for aircraft adsb.lol doesn't have.
SURE_TONE = {"likely": 0.9, "possible": 0.5, None: 0.7}
SURE_RIPPLE = {"likely": 0.4, "possible": 0.2, None: 0.2}
# What a jet's tone gets wrong beyond its own fit, as a covariance of (closest time, ln tau, ln speed). From 34
# finds matched to tracks on the tuning recordings: 4.8 s, 23% and 16% in all.
# TONES_ERROR is the same for a plane measured from all its tones together: 4.3 s, 21% and 12% in 39 matches,
# rounded up because pairs too far apart to match aren't counted.
TONES_ERROR = np.array([[4.5**2, 0, 0], [0, 0.22**2, 0.5 * 0.22 * 0.15], [0, 0.5 * 0.22 * 0.15, 0.15**2]])
MAX_FAR = 11000.0  # m; a propeller plane was heard clearly from 6.1 km
JET_ERROR = np.array([[3.0**2, 0, 0], [0, 0.17**2, 0.5 * 0.17 * 0.15], [0, 0.5 * 0.17 * 0.15, 0.15**2]])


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
    if fit is None or fit.sd[2] / fit.d > 0.25 or not (20 < fit.v < 200 and 80 < fit.d < MAX_FAR):
        raise AudioError("This curve is too short or too faint to tell how far away the plane was.")
    # Point-to-point scatter, which the fit's own shape errors don't affect.
    noise = max(float(np.std(np.diff(curve.freqs, 2))) / np.sqrt(6), 0.1)
    return Event(fit.tca, fit.v, fit.d, fit.cov, fit.info, fit.chi2, curve.times, curve.freqs, noise)


def _is_ripple(curve: Curve) -> bool:
    # Only a ripple is drawn from its formula, so only a ripple fits a parabola in pitch**2 exactly.
    t, y = curve.times - curve.times.mean(), curve.freqs**2 / np.mean(curve.freqs**2)
    fit = np.polyfit(t, y, 2)
    return fit[0] > 0 and float(np.abs(np.polyval(fit, t) - y).max()) < 1e-6


def _from_all_tones(event) -> bool:
    # That curve is drawn from its formula too (tones.py), so it leaves no scatter. A traced one always does.
    return float(event.chi2) < 1e-6


def _ripple(curve: Curve) -> Ripple:
    # pitch**2 is a parabola in time: p**2 * (1 + ((t - time) / tau)**2)
    middle = curve.times.mean()
    a, b, c = np.polyfit(curve.times - middle, curve.freqs**2, 2)
    low = c - b * b / (4 * a) if a > 0 else 0
    if low <= 0 or not curve.times[0] <= middle - b / (2 * a) <= curve.times[-1]:
        raise AudioError("This curve doesn't show the jet at its closest.")
    return Ripple(float(middle - b / (2 * a)), float(np.sqrt(low / a)), curve.z)


def to_pass(event, kind: str = "propeller", confidence: str | None = None):
    """What the search takes for one plane, from what curve_to_event gave. Tau is distance / speed."""
    from ..everywhere import Pass
    from ..locate import straight_pass_error

    if isinstance(event, Ripple):
        sure = SURE_RIPPLE[confidence]
        return Pass(event.time_s, TIME_SD, float(np.log(event.tau)), LN_TAU_SD, kind, confidence=sure)
    # The fit's (tca, v, ln d) as (tca, ln tau, ln v).
    turn = np.array([[1, 0, 0], [0, -1 / event.v, 1], [0, 1 / event.v, 0]])
    if _from_all_tones(event):
        cov = TONES_ERROR
    else:
        cov = turn @ (event.cov if kind == "jet" else straight_pass_error(event)) @ turn.T
        if kind == "jet":
            cov = cov + JET_ERROR
    sd = np.sqrt(np.diag(cov))
    ln_v = float(np.log(event.v))
    ln_tau = float(np.log(event.d)) - ln_v
    return Pass(event.tca, float(sd[0]), ln_tau, float(sd[1]), kind, ln_v, cov, SURE_TONE[confidence])
