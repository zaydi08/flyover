"""Simulated flyover sound with an exactly known answer. For tests and benchmarks.

Anything measured on these signals is a SIMULATED result and must be labelled so.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Pass:
    """A straight, level pass at constant speed."""

    f0: float  # Hz, the note the plane emits
    v: float  # m/s
    d: float  # m, closest slant distance
    tca: float  # s, when the plane is closest (emission time)
    c: float = 340.0

    def emission_time(self, t_a: np.ndarray) -> np.ndarray:
        """Solve t_a = t_e + sqrt(d^2 + v^2 (t_e - tca)^2) / c for t_e."""
        u = np.asarray(t_a, float) - self.tca
        m2 = 1 - (self.v / self.c) ** 2
        root = np.sqrt((self.v / self.c * u) ** 2 + m2 * (self.d / self.c) ** 2)
        return self.tca + (u - root) / m2

    def frequency(self, t_a: np.ndarray) -> np.ndarray:
        t_e = self.emission_time(t_a) - self.tca
        rate = self.v**2 * t_e / np.sqrt(self.d**2 + (self.v * t_e) ** 2)
        return self.f0 / (1 + rate / self.c)

    def sound(self, t_a: np.ndarray, harmonics=((1, 1.0),), phase: float = 0.0) -> np.ndarray:
        """Amplitude is 1 for the first harmonic at the closest point."""
        t_e = self.emission_time(t_a)
        r = np.sqrt(self.d**2 + (self.v * (t_e - self.tca)) ** 2)
        cycles = 2 * np.pi * self.f0 * (t_e - self.tca) + phase
        return sum(a * np.sin(k * cycles) for k, a in harmonics) * self.d / r


def coloured_noise(n: int, rate: int, rng: np.random.Generator, slope: float = 1.0) -> np.ndarray:
    """Noise with power falling as 1/f**slope, like wind and distant traffic."""
    spec = rng.normal(size=n // 2 + 1) + 1j * rng.normal(size=n // 2 + 1)
    f = np.maximum(np.fft.rfftfreq(n, 1 / rate), 20.0)
    x = np.fft.irfft(spec * f ** (-slope / 2), n)
    return (x / x.std()).astype(np.float32)


def noise_density(x: np.ndarray, rate: int, f: float, band: float = 20.0) -> float:
    """Noise power per Hz around f."""
    p = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / rate)
    sel = np.abs(freqs - f) < band
    return float(2 * p[sel].mean() / (rate * len(x)))


def add_pass(
    noise: np.ndarray, rate: int, p: Pass, snr_db: float, harmonics=((1, 1.0),), phase: float = 0.0
) -> np.ndarray:
    """Add a pass whose first harmonic is ``snr_db`` above the noise in a 1 Hz band."""
    t = np.arange(len(noise)) / rate
    amp = np.sqrt(2 * noise_density(noise, rate, p.f0) * 10 ** (snr_db / 10))
    return (noise + amp * p.sound(t, harmonics, phase)).astype(np.float32)


def add_jet(noise: np.ndarray, rate: int, p: Pass, height: float, level_db: float, rng, mic: float = 1.5) -> np.ndarray:
    """A pass without tones: a roar heard directly and again off the ground, level_db above the noise at its closest."""
    n = len(noise)
    t = np.arange(n) / rate
    distance = np.hypot(p.d, p.v * (t - p.tca))
    roar = rng.normal(size=n + rate).astype(np.float32) * float(np.std(noise)) * 10 ** (level_db / 20)
    delay = 2 * mic * height / (p.c * distance) * rate  # samples
    echo = np.interp(np.arange(n) + rate - 1 - delay, np.arange(n + rate), roar)
    return (noise + (roar[rate - 1 : rate - 1 + n] + 0.8 * echo) * p.d / distance).astype(np.float32)
