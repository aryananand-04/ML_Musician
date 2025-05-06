"""Shared sample clock, edits, temporal features and onset baseline."""

from math import gcd

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import resample_poly


RATE = 16_000
HOP = 160
FPS = RATE // HOP
FFT = 1024
BANDS = 48
TARGETS = ("bass", "guitar")
MAX_MS = 180
FADE_S = 0.16
MIN_CLIP_S = 3
MAX_CLIP_S = 180


def mono(audio, sample_rate):
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if not np.isfinite(audio).all():
        raise ValueError("Audio contains invalid samples.")
    if sample_rate != RATE:
        divisor = gcd(sample_rate, RATE)
        audio = resample_poly(audio, RATE // divisor, sample_rate // divisor)
    return audio.astype(np.float32, copy=False)


def edit_stem(stem, start, end, offset_ms, kind):
    """Apply a signed sample displacement with shoulders outside the label."""
    if kind == "control":
        return stem.copy()
    if kind not in {"constant", "drift", "sham"} or not 0 < abs(offset_ms) <= MAX_MS:
        raise ValueError("Expected a constant, drift, or sham edit within the offset range.")
    lo, hi = round(start * RATE), round(end * RATE)
    edge = round(FADE_S * RATE)
    samples = np.arange(lo - edge, hi + edge)
    distance = offset_ms * RATE / 1000
    if lo >= hi or samples[0] < 0 or samples[-1] >= len(stem):
        raise ValueError("The edit and both shoulders must fit inside the clip.")
    if kind == "drift":
        distance = distance * np.clip((samples - lo) / (hi - lo), 0, 1)
    positions = samples - distance
    if positions[0] < 0 or positions[-1] >= len(stem):
        raise ValueError("The shifted edit needs more source audio around the region.")
    shifted = np.interp(positions, np.arange(len(stem)), stem)
    ramp = np.sin(np.linspace(0, np.pi / 2, edge, endpoint=False)) ** 2
    middle = np.ones(hi - lo) if kind != "sham" else np.zeros(hi - lo)
    if kind == "sham":
        ramp = np.sin(np.linspace(0, np.pi, edge, endpoint=False)) ** 2
    blend = np.concatenate((ramp, middle, ramp[::-1]))
    result = stem.copy()
    result[samples] += blend * (shifted - stem[samples])
    return result


def spectrum(audio):
    audio = np.asarray(audio, dtype=np.float32)
    padded = np.pad(audio, (FFT // 2, FFT // 2), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT)[::HOP]
    magnitudes = np.abs(np.fft.rfft(frames * WINDOW)).astype(np.float32)
    return magnitudes[:max(1, (len(audio) + HOP - 1) // HOP)]


def make_filterbank():
    hz = np.fft.rfftfreq(FFT, 1 / RATE)
    mel_hz = 2595 * np.log10(1 + hz / 700)
    edges = np.linspace(2595 * np.log10(1 + 35 / 700), 2595 * np.log10(1 + 7800 / 700), BANDS + 2)
    left, middle, right = edges[:-2], edges[1:-1], edges[2:]
    filters = np.maximum(0, np.minimum((mel_hz[:, None] - left) / (middle - left),
                                      (right - mel_hz[:, None]) / (right - middle)))
    return (filters / np.maximum(filters.sum(axis=0), 1e-8)).astype(np.float32)


WINDOW = np.hanning(FFT).astype(np.float32)
FILTERS = make_filterbank()
FREQUENCIES = np.fft.rfftfreq(FFT, 1 / RATE)


def novelty(magnitudes, low, high):
    band = (FREQUENCIES >= low) & (FREQUENCIES <= high)
    energy = np.log1p(magnitudes[:, band] * 12)
    return np.maximum(np.diff(energy, axis=0, prepend=energy[:1]), 0).mean(axis=1)


def approximate_beat_grid(audio):
    """Estimate an optional regular grid from percussive peaks."""
    magnitudes = spectrum(audio)
    envelope = novelty(magnitudes, 100, 6400)
    if len(envelope) < 4 * FPS or envelope.max() < 0.02:
        return None
    envelope = uniform_filter1d(envelope, 3)
    envelope -= envelope.mean()
    eligible = np.arange(round(60 * FPS / 190), round(60 * FPS / 65) + 1)
    scores = []
    for lag in eligible:
        left, right = envelope[:-lag], envelope[lag:]
        cosine = np.dot(left, right) / max(float(np.linalg.norm(left) * np.linalg.norm(right)), 1e-8)
        scores.append(float(cosine))
    best = int(np.argmax(scores))
    if scores[best] < 0.24:
        return None
    interval = int(eligible[best])
    phases = np.arange(len(envelope)) % interval
    strongest = int(np.argmax(np.bincount(phases, weights=envelope)))
    return {
        "bpm": round(60 * FPS / interval, 1),
        "times": np.around(np.arange(strongest, len(envelope), interval) / FPS, 3).tolist(),
    }


def envelope_pair(audio, target, stem_audio=None, drum_audio=None, magnitudes=None):
    if magnitudes is None:
        magnitudes = spectrum(audio)
    target_spec = magnitudes if stem_audio is None else spectrum(stem_audio)
    drum_spec = magnitudes if drum_audio is None else spectrum(drum_audio)
    band = (42, 230) if target == "bass" else (320, 1800)
    return novelty(target_spec, *band), novelty(drum_spec, 1700, 6700)


def evidence_from_stems(target, drums, mix, kind="bass"):
    """Training-only evidence target from activity and level of known stems."""
    count = (len(mix) + HOP - 1) // HOP
    def levels(audio):
        frames = np.pad(audio, (0, count * HOP - len(audio))).reshape(-1, HOP)
        return uniform_filter1d(np.mean(frames ** 2, axis=1), size=46, mode="nearest")
    target_power, drum_power, mix_power = map(levels, (target, drums, mix))
    note, beat = envelope_pair(mix, kind, target, drums)
    note, beat = (maximum_filter1d(item, size=81) for item in (note, beat))
    return ((target_power > np.maximum(2e-6, mix_power * 0.015))
            & (drum_power > np.maximum(2e-6, mix_power * 0.012))
            & (note > 0.015) & (beat > 0.015))


def baseline_curves(note, beat):
    """Compare normalized onset correlations to the clip's edge context."""
    lags = np.arange(-MAX_MS // 10, MAX_MS // 10 + 1)
    padded = np.pad(beat, int(max(lags)))
    references = np.asarray([padded[max(lags) - lag:max(lags) - lag + len(beat)] for lag in lags])
    center = lambda values: uniform_filter1d(values, size=181, axis=-1, mode="nearest")
    note_mean, ref_mean = center(note), center(references)
    variances = np.maximum(center(note ** 2) - note_mean ** 2, 0)
    ref_variances = np.maximum(center(references ** 2) - ref_mean ** 2, 0)
    corr = (center(note * references) - note_mean * ref_mean) / np.sqrt(variances * ref_variances + 1e-7)
    n_edge = max(1, len(note) // 6)
    anchor = np.mean(np.concatenate((corr[:, :n_edge], corr[:, -n_edge:]), axis=1), axis=1)
    grid_lag = lags[np.argmax(anchor)]
    index = np.argmax(corr, axis=0)
    best = corr[index, np.arange(len(index))]
    offset = uniform_filter1d(np.clip((lags[index] - grid_lag) * 10, -MAX_MS, MAX_MS).astype(float), 51)
    evidence = np.clip(best * 1.7, 0, 1) * (variances > 1e-5)
    return offset.astype(np.float32), evidence.astype(np.float32)


def features(audio, target):
    magnitudes = spectrum(audio)
    spec = np.log1p(magnitudes @ FILTERS * 25)
    time_centered = spec - np.median(spec, axis=0)
    onset = np.maximum(np.diff(spec, axis=0, prepend=spec[:1]), 0)
    onset = np.stack([values.mean(axis=1) for values in np.array_split(onset, 8, axis=1)], axis=1)
    offset, evidence = baseline_curves(*envelope_pair(audio, target, magnitudes=magnitudes))
    target_code = np.full((len(spec), 1), float(TARGETS.index(target)), dtype=np.float32)
    return np.column_stack((time_centered, onset, offset / MAX_MS, evidence, target_code)).astype(np.float32)


CHANNELS = BANDS + 8 + 3
