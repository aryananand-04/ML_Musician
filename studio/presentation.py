"""Serialize audio and frame predictions for the local listening interface."""

import numpy as np
from scipy.ndimage import uniform_filter1d

from studio.model import events
from studio.rhythm import stable_events
from studio.signal import FPS, RATE, approximate_beat_grid


def waveform(audio, bins=720):
    edges = np.linspace(0, len(audio), min(bins, len(audio)) + 1, dtype=int)[:-1]
    on_scale = max(float(np.max(np.abs(audio))), 0.015)
    lows = np.minimum.reduceat(audio, edges) / on_scale
    highs = np.maximum.reduceat(audio, edges) / on_scale
    return np.around(np.column_stack((lows, highs)).astype(float), 4).tolist()


def analyze_payload(audio, curves, calibration, target, method):
    duration = len(audio) / RATE
    if method == "rhythm":
        detected, insufficient = stable_events(curves, calibration, duration)
    else:
        detected, insufficient = events(curves, calibration["threshold"], calibration["evidence_threshold"], duration)
    trace = uniform_filter1d(curves, size=23, mode="nearest", axis=0)[::8]
    return {
        "duration": round(duration, 5), "target": target, "method": method,
        "events": detected, "insufficient": insufficient,
        "waveform": waveform(audio), "trace_step": 8 / FPS,
        "beat_grid": approximate_beat_grid(audio),
        "trace": np.around(trace.astype(float), 3).tolist(),
        "thresholds": {key: calibration[key] for key in ("threshold", "evidence_threshold")},
    }
