"""From a traced curve to the measured flyover the search takes."""

from __future__ import annotations

import numpy as np

from .extract import AudioError
from .trace import Curve


def curve_to_event(curve: Curve):
    """Fit speed, distance and closest time. Raises AudioError if the curve can't pin them down."""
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
