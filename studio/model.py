"""A temporal CNN trained from scratch on mixed audio."""

from pathlib import Path

import numpy as np
from scipy.ndimage import binary_closing, uniform_filter1d
import torch
from torch import nn

from studio.signal import CHANNELS, FPS, MAX_MS, envelope_pair, baseline_curves, features


SCHEMA = 1
CHECKPOINT = Path("models/timing.pt")


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.process = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=2 * dilation, dilation=dilation, groups=width),
            nn.BatchNorm1d(width), nn.GELU(), nn.Conv1d(width, width, 1),
        )

    def forward(self, values):
        return values + self.process(values)


class TimingCNN(nn.Module):
    def __init__(self, width=40):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(CHANNELS, width, 7, padding=3), nn.BatchNorm1d(width), nn.GELU())
        self.blocks = nn.Sequential(*(TemporalBlock(width, dilation) for dilation in (1, 2, 4, 8, 16, 32)))
        self.head = nn.Conv1d(2 * width, 3, 1)

    def forward(self, values):
        local = self.blocks(self.stem(values.transpose(1, 2)))
        context = local.mean(dim=2, keepdim=True).expand_as(local)
        return self.head(torch.cat((local, context), dim=1)).transpose(1, 2)


def decode(raw):
    """Return event score, signed milliseconds and evidence on a common clock."""
    return torch.stack((raw[..., 0].sigmoid(), raw[..., 1].tanh() * MAX_MS,
                        raw[..., 2].sigmoid()), dim=-1)


def load_model(path=CHECKPOINT):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["schema"] != SCHEMA:
        raise ValueError("This checkpoint uses a different feature version. Re-run training.")
    model = TimingCNN(state["width"])
    model.load_state_dict(state["weights"])
    return model.eval(), state


def predict(model, audio, target):
    with torch.inference_mode():
        return decode(model(torch.from_numpy(features(audio, target)[None])))[0].numpy()


def baseline(audio, target, isolated=None, drums=None):
    offsets, support = baseline_curves(*envelope_pair(audio, target, isolated, drums))
    score = np.clip(np.abs(offsets) / 80, 0, 1) * support
    return np.column_stack((score, offsets, support))


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def events(curves, threshold, minimum_evidence, duration=None):
    duration = duration if duration is not None else len(curves) / FPS
    score, offset, support = uniform_filter1d(curves, size=23, axis=0, mode="nearest").T
    audible = support >= minimum_evidence
    mask = binary_closing((score >= threshold) & audible, structure=np.ones(25), border_value=0)
    result = []
    for left, right in runs(mask):
        if right - left < 55 or audible[left:right].mean() < 0.7:
            continue
        widths = offset[left:right]
        measured = float(np.median(widths))
        edge = max(1, len(widths) // 4)
        first, last = np.median(widths[:edge]), np.median(widths[-edge:])
        trend = abs(last) - abs(first)
        drifting = bool(trend > 18 and abs(last) > 1.45 * abs(first) and first * last >= 0)
        if drifting:
            measured = float(last)
        result.append({
            "start": round(float(left / FPS), 3),
            "end": round(float(min(right / FPS, duration)), 3),
            "offset_ms": round(measured, 1),
            "direction": "late" if measured >= 0 else "early",
            "trend": "drift" if drifting else "shift",
            "evidence": round(float(np.mean(support[left:right])), 3),
            "score": round(float(np.mean(score[left:right])), 3),
        })
    insufficient = [
        [round(float(left / FPS), 3), round(float(min(right / FPS, duration)), 3)]
        for left, right in runs(~audible) if right - left >= FPS // 2
    ]
    return result, insufficient
