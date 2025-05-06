"""Estimate timing changes from sustained agreement between acoustic onsets."""

import numpy as np
from scipy.ndimage import binary_closing, median_filter, uniform_filter1d

from studio.signal import FREQUENCIES, FPS, MAX_MS, novelty, spectrum


LAGS = np.arange(-MAX_MS // 10, MAX_MS // 10 + 1)
DEFAULT_GATE = {"threshold": 0.25, "evidence_threshold": 0.18, "gap": 0.48, "duration": 0.68, "view": "hybrid"}


def correlation(note, drums, width):
    padded = np.pad(drums, int(LAGS[-1]))
    anchor = np.stack([padded[LAGS[-1] - lag:LAGS[-1] - lag + len(note)] for lag in LAGS])
    moment = lambda signal: uniform_filter1d(signal, width, axis=-1, mode="nearest")
    note_mean, reference = moment(note), moment(anchor)
    covariance = moment(note * anchor) - note_mean * reference
    variance = np.maximum(moment(note ** 2) - note_mean ** 2, 0)
    drum_variance = np.maximum(moment(anchor ** 2) - reference ** 2, 0)
    return covariance / np.sqrt(variance * drum_variance + 1e-8)


def trace_from_profile(note, drums, width):
    lags = correlation(note, drums, width)
    edge = max(1, min(len(note) // 5, 2 * FPS))
    context = np.r_[np.arange(edge), np.arange(len(note) - edge, len(note))]
    prior = np.mean(lags[:, context], axis=1)
    ref = int(np.argmax(prior - np.abs(LAGS) * .0015))
    salience = np.maximum(np.max(lags, axis=0), 0)
    # Compare each candidate against the same anchor lag and the edge context.
    # This penalizes a displaced peak that was already present throughout.
    change = lags - lags[ref] - .24 * (prior - prior[ref])[:, None]
    displacement = LAGS - LAGS[ref]
    objective = change - np.abs(displacement[:, None]) * .0016
    plausible = np.abs(displacement) <= 15
    objective[~plausible] = -2
    chosen = np.argmax(objective, axis=0)
    samples = np.arange(len(note))
    offset = displacement[chosen] * 10
    advantage = objective[chosen, samples]
    strength = np.clip(salience * 2.5, 0, 1)
    evidence = strength * (np.std(note) > 0.006) * (np.std(drums) > 0.006)
    support = np.clip(advantage * 3.4, 0, 1) * evidence * np.clip(np.abs(offset) / 45, 0, 1)
    return support, offset, evidence


def rhythm(audio, target, view="hybrid"):
    magnitudes = spectrum(audio)
    lo, hi = (45, 242) if target == "bass" else (285, 1830)
    note = novelty(magnitudes, lo, hi)
    drums = novelty(magnitudes, 1700, 6700)
    raw = trace_from_profile(note, drums, 131)
    if view == "plain":
        return np.column_stack(raw).astype(np.float32)

    # The harmonic view reduces broadband kick/snare leakage before looking
    # for a pitched attack. The plain view retains short, percussive attacks.
    selected = (FREQUENCIES >= lo) & (FREQUENCIES <= hi)
    pitched = magnitudes[:, selected]
    smooth = median_filter(pitched, size=(5, 1), mode="nearest")
    wide = median_filter(pitched, size=(1, 7), mode="nearest")
    harmonic = pitched * smooth / (smooth + wide * .8 + .003)
    energy = np.log1p(harmonic * 12)
    harmonic_onsets = np.maximum(np.diff(energy, axis=0, prepend=energy[:1]), 0).mean(axis=1)
    tonal = trace_from_profile(harmonic_onsets, drums, 161)
    if view == "harmonic":
        return np.column_stack(tonal).astype(np.float32)
    raw_score, raw_offset, raw_evidence = raw
    tonal_score, tonal_offset, tonal_evidence = tonal
    agree = (raw_offset * tonal_offset > 0) & (np.abs(raw_offset - tonal_offset) <= 65)
    favor_raw = raw_score >= tonal_score
    strongest = np.where(favor_raw, raw_offset, tonal_offset)
    offset = np.where(agree, (raw_offset * raw_score + tonal_offset * tonal_score)
                      / np.maximum(raw_score + tonal_score, 1e-6), strongest)
    score = np.maximum(raw_score, tonal_score) * np.where(agree, 1, .66)
    return np.column_stack((score, offset, np.maximum(raw_evidence, tonal_evidence))).astype(np.float32)


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def stable_events(curves, gate=DEFAULT_GATE, duration=None):
    duration = len(curves) / FPS if duration is None else duration
    score, offset, evidence = uniform_filter1d(curves, 15, axis=0, mode="nearest").T
    audible = evidence >= gate["evidence_threshold"]
    detections = []
    for sign in (-1, 1):
        raw = audible & (score >= gate["threshold"]) & (sign * offset >= 19)
        closed = binary_closing(raw, structure=np.ones(max(1, round(gate["gap"] * FPS))),
                                border_value=0)
        for left, right in runs(closed):
            valid = raw[left:right]
            if valid.mean() < 0.38 or right - left < gate["duration"] * FPS:
                continue
            selected = offset[left:right][valid]
            count = max(1, len(selected) // 3)
            first, last = np.median(selected[:count]), np.median(selected[-count:])
            drift = abs(last) > abs(first) * 1.35 and abs(last) - abs(first) > 20
            result = float(last if drift else np.median(selected))
            detections.append({
                "start": round(max(0, left / FPS - .12), 3),
                "end": round(min(duration, right / FPS + .12), 3),
                "offset_ms": round(result, 1), "direction": "early" if sign < 0 else "late",
                "trend": "drift" if drift else "shift",
                "evidence": round(float(np.mean(evidence[left:right][valid])), 3),
                "score": round(float(np.mean(score[left:right][valid])), 3),
            })
    insufficient = [[round(left / FPS, 3), round(min(duration, right / FPS), 3)]
                    for left, right in runs(~audible) if right - left >= FPS // 2]
    return sorted(detections, key=lambda item: item["start"]), insufficient
