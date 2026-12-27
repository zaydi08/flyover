"""All signals here are SIMULATED, with known answers and fixed seeds."""

import subprocess
import wave

import numpy as np
import pytest

from flyover.audio import AudioError, AudioSession, Box, trace_box
from flyover.audio import cuts as C
from flyover.audio import spectrogram as S
from flyover.audio.extract import find_gaps, load, probe
from flyover.audio.measure import curve_to_event, to_pass
from flyover.audio.ripple import Ripple, find_ripples, measure
from flyover.audio.synth import Pass, add_jet, add_pass, coloured_noise, noise_density
from flyover.audio.together import find_together
from flyover.audio.tones import find_whines
from flyover.audio.trace import Curve

RATE = 4000


def write_wav(path, x, rate):
    x = np.clip(x / max(np.abs(x).max(), 1e-9) * 0.5, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    return path


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def add_tone(x, f, snr_db):
    """A steady tone, snr_db above the noise in a 1 Hz band."""
    amp = np.sqrt(2 * noise_density(x, RATE, f) * 10 ** (snr_db / 10))
    return (x + amp * np.sin(2 * np.pi * f * np.arange(len(x)) / RATE)).astype(np.float32)


def clicks(rate, seconds, at):
    x = np.zeros(int(rate * seconds), np.float32)
    for t in at:
        n = int(0.02 * rate)
        i = int(t * rate)
        x[i : i + n] = np.sin(2 * np.pi * 500 * np.arange(n) / rate)
    return x


def onsets(rec, at):
    env = np.abs(rec.samples)
    out = []
    for t in at:
        a = int((t - 0.2) * rec.rate)
        seg = env[a : a + int(0.4 * rec.rate)]
        out.append(a / rec.rate + np.argmax(seg > 0.3 * seg.max()) / rec.rate)
    return np.array(out)


# --- the simulator itself ---------------------------------------------------


def test_synth_solves_the_sound_delay_and_matches_the_doppler_formulas():
    p = Pass(100, 60, 800, 30)
    t = np.linspace(0, 200, 200001)
    te = p.emission_time(t)
    assert np.allclose(te + np.hypot(p.d, p.v * (te - p.tca)) / p.c, t, atol=1e-9)
    f = p.frequency(t)
    assert np.allclose(np.gradient(te, t)[1:-1] * p.f0, f[1:-1], atol=1e-4)
    far = p.frequency(np.array([-1e5, 1e5]))
    assert p.c * (far[0] - far[1]) / (far[0] + far[1]) == pytest.approx(p.v, rel=1e-4)
    # The brief's slope, df/dt = -f0 v^2 / (c d), at the emission-time closest point.
    k = np.argmin(np.abs(te - p.tca))
    assert np.gradient(f, t)[k] == pytest.approx(-p.f0 * p.v**2 / (p.c * p.d), rel=1e-3)


# --- extraction -------------------------------------------------------------


@pytest.mark.parametrize(
    "ext,args", [("wav", []), ("m4a", ["-c:a", "aac"]), ("mp3", ["-c:a", "libmp3lame"]), ("ogg", ["-c:a", "libopus"])]
)
def test_timing_survives_every_format(tmp_path, ext, args):
    at = [1.0, 20.0, 59.0]
    src = write_wav(tmp_path / "a.wav", clicks(48000, 60, at), 48000)
    out = tmp_path / f"b.{ext}"
    ffmpeg("-i", src, *args, out)
    rec = load(out)
    assert np.abs(onsets(rec, at) - at).max() < 0.03
    assert find_gaps(out) == []


def test_sound_that_starts_after_the_picture_keeps_its_offset(tmp_path):
    src = write_wav(tmp_path / "a.wav", clicks(48000, 10, [2.0]), 48000)
    out = tmp_path / "v.mp4"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:s=64x64:r=10:d=12",
        "-itsoffset",
        "1.5",
        "-i",
        src,
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:a",
        "aac",
        out,
    )
    assert probe(out).has_video
    assert abs(onsets(load(out), [3.5])[0] - 3.5) < 0.03


def test_a_gap_in_the_file_clock_is_filled_and_reported(tmp_path):
    src = write_wav(tmp_path / "a.wav", clicks(48000, 20, [5.0, 15.0]), 48000)
    out = tmp_path / "g.mkv"
    ffmpeg("-i", src, "-af", "asetpts='PTS+if(gte(T,10),3/TB,0)'", "-c:a", "pcm_s16le", out)
    (gap,) = find_gaps(out)
    assert gap.length_s == pytest.approx(3, abs=0.05) and gap.time_s == pytest.approx(10, abs=0.1)
    assert np.abs(onsets(load(out), [5.0, 18.0]) - [5.0, 18.0]).max() < 0.03


def test_metadata_is_read_as_a_suggestion(tmp_path):
    src = write_wav(tmp_path / "a.wav", clicks(48000, 3, [1.0]), 48000)
    out = tmp_path / "m.mov"
    ffmpeg(
        "-i",
        src,
        "-c:a",
        "aac",
        "-metadata",
        "creation_time=2026-12-20T21:00:00Z",
        "-metadata",
        "location=+41.8781-087.6298/",
        out,
    )
    info = AudioSession(out).info()
    assert info["metadata_time"].startswith("2026-12-20T21:00:00")
    assert info["metadata_location"] == pytest.approx([41.8781, -87.6298], abs=1e-3)


def test_unusable_files_give_a_readable_error(tmp_path):
    (tmp_path / "x.mp4").write_text("not a video")
    ffmpeg("-f", "lavfi", "-i", "color=s=64x64:d=1", tmp_path / "mute.mp4")
    for name in ("x.mp4", "mute.mp4", "missing.mp4"):
        with pytest.raises(AudioError):
            AudioSession(tmp_path / name)


# --- spectrogram ------------------------------------------------------------


def test_noise_averages_one_whatever_its_colour_or_loudness():
    rng = np.random.default_rng(1)
    x = coloured_noise(RATE * 120, RATE, rng, slope=1.5)
    x[RATE * 60 :] *= 5
    s = S.spectrogram(x, RATE, fmin=40)
    away = np.abs(s.times - 60) > 6
    for band in ((40, 100), (100, 400), (400, 1000)):
        sel = (s.freqs >= band[0]) & (s.freqs < band[1])
        assert s.snr[away][:, sel].mean() == pytest.approx(1, abs=0.12)


def test_a_steady_tone_is_not_erased_as_background():
    rng = np.random.default_rng(2)
    x = add_tone(coloured_noise(RATE * 60, RATE, rng), 200, 15)
    s = S.spectrogram(x, RATE)
    k = np.argmin(np.abs(s.freqs - 200))
    assert np.median(s.snr[:, k]) > 20


def test_steady_lines_finds_hum_but_not_a_plane():
    rng = np.random.default_rng(3)
    x = add_tone(coloured_noise(RATE * 300, RATE, rng), 120, 15)
    x = add_pass(x, RATE, Pass(200, 60, 800, 150), 25)
    lines = S.steady_lines(x, RATE)
    assert len(lines) and np.abs(lines - 120).max() < 1.5


def test_image_axes_are_exact(tmp_path):
    t = np.arange(RATE * 40) / RATE
    x = np.random.default_rng(4).normal(size=len(t)) * 0.01
    x += np.where((t > 20) & (t < 30), np.sin(2 * np.pi * 300 * t), 0)
    s = AudioSession(write_wav(tmp_path / "a.wav", x, RATE)).spectrogram(0, 40, 100, 500, 400, 200)
    im = s["image"].astype(float)
    assert im.shape == (200, 400) and im.max() == 255
    row = im[:, 240:260].mean(axis=1).argmax()
    assert s["f0_hz"] + (row + 0.5) * s["df_hz"] == pytest.approx(300, abs=2)
    cols = np.flatnonzero(im[row] > 200) * s["dt_s"]
    assert cols.min() == pytest.approx(20, abs=1) and cols.max() == pytest.approx(30, abs=1)


# --- box tracing ------------------------------------------------------------


@pytest.mark.parametrize("p", [Pass(90, 55, 600, 60), Pass(180, 70, 1500, 60), Pass(400, 60, 300, 60)])
def test_trace_follows_the_true_curve(p):
    rng = np.random.default_rng(5)
    x = add_pass(coloured_noise(RATE * 120, RATE, rng), RATE, p, 20)
    t = np.array([35, 95.0])
    hi, lo = p.frequency(t)
    c = trace_box(x, RATE, Box(35, 95, lo * 0.97, hi * 1.03))
    assert c.ok, c.error
    err = c.freqs - p.frequency(c.times)
    assert np.median(np.abs(err)) < 0.5
    assert np.mean(np.abs(err) < 4 * c.sigmas) > 0.9


def test_noise_and_level_hum_are_refused():
    rng = np.random.default_rng(6)
    x = coloured_noise(RATE * 90, RATE, rng)
    c = trace_box(x, RATE, Box(10, 70, 100, 140))
    assert not c.ok and c.error
    c = trace_box(add_tone(x, 120, 15), RATE, Box(10, 70, 100, 140))
    assert not c.ok and "level" in c.error


def test_tiny_and_outside_boxes_are_refused():
    x = np.random.default_rng(7).normal(size=RATE * 30).astype(np.float32)
    assert not trace_box(x, RATE, Box(5, 6, 100, 140)).ok
    assert not trace_box(x, RATE, Box(50, 90, 100, 140)).ok


def test_box_becomes_a_measured_flyover(tmp_path):
    p = Pass(120, 60, 900, 60)
    x = add_pass(coloured_noise(RATE * 120, RATE, np.random.default_rng(11)), RATE, p, 20)
    s = AudioSession(write_wav(tmp_path / "a.wav", x, RATE))
    e = s.event(Box(20, 105, 95, 150))
    assert e.v == pytest.approx(p.v, rel=0.03)
    assert e.d == pytest.approx(p.d, rel=0.05)
    assert e.tca == pytest.approx(p.tca + p.d / p.c, abs=0.2)  # the search uses arrival time
    out = s.trace({"id": 7, "t_start_s": 20, "t_end_s": 105, "f_low_hz": 95, "f_high_hz": 150})
    assert out["id"] == 7 and out["ok"] and len(out["points"]) > 50
    with pytest.raises(AudioError):
        s.event(Box(20, 105, 300, 350))


# --- cuts -------------------------------------------------------------------


def test_background_change_is_found_and_unedited_noise_is_not(tmp_path):
    rng = np.random.default_rng(8)
    a, b = (coloured_noise(16000 * 30, 16000, rng, s) for s in (1.0, 1.0))
    same = write_wav(tmp_path / "same.wav", a, 16000)
    cut = write_wav(tmp_path / "cut.wav", np.concatenate([a, b * 4]), 16000)
    assert AudioSession(same).cuts() == []
    (c,) = AudioSession(cut).cuts()
    assert c["time_s"] == pytest.approx(30, abs=0.2)


def test_slow_swell_is_not_a_cut():
    rng = np.random.default_rng(9)
    x = coloured_noise(16000 * 60, 16000, rng)
    x *= 1 + 3 * np.clip((np.arange(len(x)) / 16000 - 29) / 3, 0, 1).astype(np.float32)
    assert C.background_steps(C.band_levels([x])) == []


def test_hum_phase_jump_reveals_a_matched_background_cut():
    rng = np.random.default_rng(10)
    t = np.arange(RATE * 60) / RATE
    hum = np.sin(2 * np.pi * 60.01 * t)
    cut = np.where(t < 30, hum, np.sin(2 * np.pi * 60.01 * t + 2.0))
    noise = coloured_noise(len(t), RATE, rng)
    assert C.hum_breaks((noise + hum).astype(np.float32), RATE) == []
    (c,) = C.hum_breaks((noise + cut).astype(np.float32), RATE)
    assert c.time_s == pytest.approx(30, abs=0.5)


def test_a_machine_near_the_mains_pitch_is_not_mains():
    """A steady tone at 240.38 Hz skipped in an unedited video near a helicopter. Mains stays closer to 240."""
    t = np.arange(60 * RATE) / RATE
    noise = np.random.default_rng(3).normal(0, 1, len(t))
    for pitch, cuts in ((240.05, 1), (240.38, 0)):
        tone = np.sin(2 * np.pi * pitch * t + np.where(t < 30, 0, 2.0))
        assert len(C.hum_breaks((noise + tone).astype(np.float32), RATE)) == cuts


def test_a_drifting_grid_or_a_switched_machine_is_not_a_cut():
    """Both raised false alarms on real street recordings."""
    rng = np.random.default_rng(12)
    t = np.arange(RATE * 60) / RATE
    noise = coloured_noise(len(t), RATE, rng)
    slide = 1.2 * np.tanh((t - 30) / 2)  # 2.4 radians over about 5 s
    drift = np.sin(2 * np.pi * 100 * t + slide)
    louder = np.sin(2 * np.pi * 100 * t) + np.where(t > 30, 2 * np.sin(2 * np.pi * 100 * t + 2), 0)
    for hum in (drift, louder):
        assert C.hum_breaks((noise + hum).astype(np.float32), RATE) == []


def test_scene_change_in_video(tmp_path):
    out = tmp_path / "v.mp4"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=64x64:r=10:d=5",
        "-f",
        "lavfi",
        "-i",
        "color=c=white:s=64x64:r=10:d=5",
        "-filter_complex",
        "[0][1]concat=n=2:v=1",
        out,
    )
    (c,) = C.scene_changes(out)
    assert c.time_s == pytest.approx(5, abs=0.2)


# --- automatic detection ----------------------------------------------------


def test_finds_two_planes_and_boxes_them(tmp_path):
    a, b = Pass(95, 70, 700, 80), Pass(160, 85, 1100, 220)
    x = coloured_noise(RATE * 300, RATE, np.random.default_rng(13))
    for p in (a, b):
        x = add_pass(x, RATE, p, 20, harmonics=((1, 1.0), (2, 0.6)))
    s = AudioSession(write_wav(tmp_path / "a.wav", add_tone(x, 120, 15), RATE))
    found = [f for f in s.find_flyovers() if f["confidence"] == "likely"]
    assert len(found) == 2
    for f, p in zip(found, (a, b), strict=True):
        assert f["time_s"] == pytest.approx(p.tca + p.d / p.c, abs=3)
        assert s.trace(f["box"])["ok"]


def test_ignores_noise_hum_sirens_cars_and_music():
    from flyover.audio.detect import find_flyovers

    n = RATE * 180
    t = np.arange(n) / RATE
    x = coloured_noise(n, RATE, np.random.default_rng(14))
    level = np.sqrt(2 * noise_density(x, RATE, 200) * 10**2)  # 20 dB in 1 Hz
    siren = np.sin(2 * np.pi * np.cumsum(500 + 200 * np.sin(2 * np.pi * t / 6)) / RATE)
    notes = np.random.default_rng(15).choice([110, 131, 147, 165, 196, 220], n // 1000 + 1).repeat(1000)[:n]
    music = np.sin(2 * np.pi * np.cumsum(notes) / RATE)
    car = add_pass(x, RATE, Pass(130, 14, 12, 90), 25)
    sounds = {
        "noise": x,
        "hum": add_tone(x, 120, 25),
        "siren": x + level * siren,
        "music": x + level * music,
        "car": car,
    }
    for name, sound in sounds.items():
        found = find_flyovers(sound.astype(np.float32), RATE)
        assert not [f for f in found if f.confidence == "likely"], name


def test_ignores_an_engine_that_speeds_up_and_slows_down():
    from flyover.audio.detect import find_flyovers

    n = RATE * 180
    t = np.arange(n) / RATE
    x = coloured_noise(n, RATE, np.random.default_rng(17))
    level = np.sqrt(2 * noise_density(x, RATE, 100) * 10**2)
    # Revs climb by a third over 10 s, then settle again: the falling half looks like a pass.
    turns = np.cumsum(60 * (1 + 0.33 * np.exp(-(((t - 90) / 9) ** 2)))) / RATE
    loud = np.exp(-(((t - 90) / 25) ** 2))
    engine = sum(np.sin(2 * np.pi * k * turns) for k in (1, 2, 3, 4))
    assert find_flyovers((x + level * loud * engine).astype(np.float32), RATE) == []


def test_very_short_recordings_do_not_crash():
    from flyover.audio.detect import find_flyovers

    x = np.random.default_rng(16).normal(size=RATE * 3).astype(np.float32)
    assert find_flyovers(x, RATE) == [] and find_flyovers(x[:RATE], RATE) == []


FULL = 12000


def quiet_with_jet(rng, level_db=6.0):
    p = Pass(0, 90, 1200, 130)
    return p, add_jet(coloured_noise(FULL * 260, FULL, rng, slope=0.5), FULL, p, 700, level_db, rng)


def test_a_jet_is_found_by_its_ripple_and_measured(tmp_path):
    p, x = quiet_with_jet(np.random.default_rng(21))
    s = AudioSession(write_wav(tmp_path / "a.wav", x, FULL))
    (found,) = s.find_flyovers()
    assert found["kind"] == "jet" and found["confidence"] == "likely"
    curve = s.trace(found["box"])
    assert curve["ok"] and curve["kind"] == "jet"
    points = Curve(True, None, [], *(np.array([q[k] for q in curve["points"]]) for k in ("t_s", "f_hz", "sigma_hz")))
    got = curve_to_event(points, "jet")
    assert abs(got.time_s - p.tca) < 3
    assert abs(np.log(got.tau / (p.d / p.v))) < 0.25


def test_the_ripple_pitch_follows_distance():
    # Bands must turn where the plane is closest, and nothing is there to be found in the noise alone.
    p, x = quiet_with_jet(np.random.default_rng(22))
    got = measure(x, FULL, 100, 160)
    assert got.band(np.array([p.tca + p.d / p.v]), 1000.0)[0] == pytest.approx(1000 * np.sqrt(2), rel=0.1)
    assert find_ripples(coloured_noise(FULL * 260, FULL, np.random.default_rng(23)), FULL) == []


def test_level_bands_and_sweeps_are_not_jets():
    rng = np.random.default_rng(24)
    n = FULL * 200
    t = np.arange(n) / FULL
    roar = rng.normal(size=n)
    machine = roar + np.roll(roar, 9)  # an echo that never changes
    sweep = np.sin(2 * np.pi * np.cumsum(900 + 400 * np.sin(2 * np.pi * t / 7)) / FULL) * 2 + roar  # siren
    for x in (machine, sweep):
        assert find_ripples(x.astype(np.float32), FULL) == []


def test_audible_shrinks_with_noise_and_admits_silence(tmp_path):
    x = coloured_noise(FULL * 1200, FULL, np.random.default_rng(25))
    x[FULL * 700 : FULL * 1000] *= 4  # 12 dB louder
    x[FULL * 1190 :] = 0
    got = AudioSession(write_wav(tmp_path / "a.wav", x, FULL)).audible()
    assert got["dt_s"] == 5 and len(got["jet"]) == len(got["propeller"]) == 240
    for kind in ("jet", "propeller"):
        assert got[kind][170] / got[kind][40] == pytest.approx(0.25, rel=0.15)
        assert got[kind][-1] is None


def test_a_passing_jet_does_not_hide_itself(tmp_path):
    p, x = quiet_with_jet(np.random.default_rng(27), level_db=15.0)
    got = AudioSession(write_wav(tmp_path / "a.wav", x, FULL)).audible()["jet"]
    assert got[int(p.tca / 5)] > 0.6 * got[3]


def test_loading_at_the_higher_rate_keeps_low_tones_in_time(tmp_path):
    x = coloured_noise(FULL * 420, FULL, np.random.default_rng(26))
    s = AudioSession(write_wav(tmp_path / "a.wav", x, FULL))
    assert s.recording.rate == FULL and len(s._low) == len(s.recording.samples) // 3
    from scipy.signal import resample_poly

    whole = resample_poly(s.recording.samples, 1, 3)
    np.testing.assert_allclose(s._low[: len(whole)], whole, atol=1e-3 * np.abs(whole).max())  # no seam at 300 s


def whine(rng, p, width=0.012, level_db=30.0):
    """A jet's broad engine tone, its pitch jittering by a percent or so, in level noise."""
    n = FULL * 200
    x = coloured_noise(n, FULL, rng, slope=0.5)
    t = np.arange(n) / FULL
    jitter = np.interp(t, np.arange(0, 201, 0.02), rng.normal(size=10050))
    f = p.frequency(t) * (1 + width * jitter)
    amp = np.sqrt(2 * noise_density(x, FULL, p.f0) * 10 ** (level_db / 10)) / np.hypot(1, (t - p.tca) * p.v / p.d)
    return (x + amp * np.sin(2 * np.pi * np.cumsum(f) / FULL)).astype(np.float32)


def test_a_jets_engine_tone_gives_speed_and_distance(tmp_path):
    p = Pass(1300, 120, 1400, 100)
    s = AudioSession(write_wav(tmp_path / "a.wav", whine(np.random.default_rng(31), p), FULL))
    found = [f for f in s.find_flyovers() if f["confidence"] == "likely"]
    assert [f["kind"] for f in found] == ["jet"]
    traced = s.trace(found[0]["box"])
    points = Curve(True, None, [], *(np.array([q[k] for q in traced["points"]]) for k in ("t_s", "f_hz", "sigma_hz")))
    e = curve_to_event(points, "jet")
    assert not isinstance(e, Ripple)
    assert e.v == pytest.approx(p.v, rel=0.12) and e.d == pytest.approx(p.d, rel=0.25)
    assert abs(e.tca - p.tca - p.d / p.c) < 2


def many_tones(rng, p, pitches, level_db):
    """A propeller plane's tones, none of them clear alone."""
    n = FULL * 200
    x = coloured_noise(n, FULL, rng, slope=0.5)
    t = np.arange(n) / FULL
    fade = 1 / np.hypot(1, (t - p.tca) * p.v / p.d)
    jitter = np.interp(t, np.arange(0, 201, 0.1), rng.normal(size=2010))
    phase = 2 * np.pi * np.cumsum(p.frequency(t) / p.f0 * (1 + 0.004 * jitter)) / FULL
    y = x.copy()
    for f in pitches:
        amp = np.sqrt(2 * noise_density(x, FULL, f) * 10 ** (level_db / 10))
        y += (amp * fade * np.sin(f * phase + f)).astype(np.float32)
    return y


def test_tones_too_faint_alone_are_found_together(tmp_path):
    p = Pass(100, 75, 900, 100)
    pitches = [100, 150, 200, 300, 400, 500, 600, 800]
    assert find_together(many_tones(np.random.default_rng(33), p, pitches[:1], 9.0), FULL) == []
    s = AudioSession(write_wav(tmp_path / "a.wav", many_tones(np.random.default_rng(33), p, pitches, 9.0), FULL))
    found = s.find_flyovers()
    assert [f["kind"] for f in found] == ["propeller"]
    traced = s.trace(found[0]["box"])
    points = Curve(True, None, [], *(np.array([q[k] for q in traced["points"]]) for k in ("t_s", "f_hz", "sigma_hz")))
    e = curve_to_event(points)
    assert e.v == pytest.approx(p.v, rel=0.15) and e.d / e.v == pytest.approx(p.d / p.v, rel=0.25)
    assert abs(e.tca - p.tca - p.d / p.c) < 2


def test_tones_that_rise_are_not_a_plane():
    x = many_tones(np.random.default_rng(34), Pass(100, 75, 900, 100), [100, 200, 300, 400, 500, 600], 18.0)
    assert len(find_together(x, FULL)) == 1
    assert find_together(x[::-1].copy(), FULL) == []


def test_level_and_sliding_whines_are_not_jets():
    rng = np.random.default_rng(32)
    n = FULL * 200
    t = np.arange(n) / FULL
    for f in (1500 + 0 * t, 1500 + 3 * t, 2500 - 4 * t):  # a machine, one speeding up, one slowing down
        x = coloured_noise(n, FULL, rng, slope=0.5)
        amp = np.sqrt(2 * noise_density(x, FULL, 1500) * 10**3.0)
        y = (x + amp * np.sin(2 * np.pi * np.cumsum(f) / FULL)).astype(np.float32)
        assert find_whines(y, FULL) == [] and find_together(y, FULL) == []


def test_a_measured_plane_becomes_what_the_search_takes():
    pytest.importorskip("flyover.everywhere")
    t = np.linspace(0, 60, 60)
    fall = Curve(True, None, [], t, Pass(1300, 120, 1400, 30).frequency(t), np.full(60, 1.0))
    e = curve_to_event(fall, "jet")
    jet, propeller = to_pass(e, "jet", "likely"), to_pass(e, "propeller", "likely")
    assert np.exp(jet.ln_v) == pytest.approx(e.v) and np.exp(jet.ln_tau) == pytest.approx(e.d / e.v)
    assert jet.ln_tau_sd >= 0.17 and jet.confidence == propeller.confidence
    assert min(np.linalg.eigvalsh(p.cov).min() for p in (jet, propeller)) > 0
    ripple = to_pass(Ripple(30.0, 12.0, 5.0), "jet", None)
    clean = find_together(whine(np.random.default_rng(31), Pass(1300, 120, 1400, 100)), FULL)[0]
    drawn = to_pass(curve_to_event(clean.curve, "jet"), "jet", "likely")
    assert np.exp(drawn.ln_v) == pytest.approx(clean.speed, rel=1e-3) and drawn.ln_tau_sd == pytest.approx(0.22)
    assert np.exp(drawn.ln_tau) == pytest.approx(clean.tau, rel=1e-3)
    assert ripple.ln_v is None and ripple.confidence < jet.confidence
