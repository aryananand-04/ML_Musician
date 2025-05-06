"""Combine the trained model's timing window with the acoustic timing cues."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
import torch

from studio.benchmark import comparison, metrics
from studio.calibrate_rhythm import gate_for
from studio.model import CHECKPOINT, events, load_model, predict
from studio.originals import variants
from studio.rhythm import rhythm


FUSION_PATH = Path("models/fusion.json")
FALLBACK = {"threshold": 0.46, "evidence_threshold": 0.28, "acoustic_weight": 0.5}


def load_gate(path=FUSION_PATH):
    return json.loads(path.read_text())["gate"] if path.is_file() else FALLBACK


def fuse(neural, timing, acoustic_weight):
    confidence, lag, evidence = timing.T
    coherence = uniform_filter1d(confidence, size=85, mode="nearest")
    physical_lag = uniform_filter1d(confidence * lag, size=85, mode="nearest") / np.maximum(coherence, 1e-6)
    physical = np.clip(coherence / .23, 0, 1)
    influence = np.clip((coherence - .035) / .16, 0, 1)
    lag = physical_lag * influence + neural[:, 1] * (1 - influence)
    score = neural[:, 0] * (1 - acoustic_weight + acoustic_weight * physical)
    support = np.maximum(neural[:, 2] * .77, evidence * influence)
    return np.column_stack((score, lag, support)).astype(np.float32)


def calibrate(model, path):
    torch.set_num_threads(4)
    network, _ = load_model(model)
    acoustic_gate = gate_for()
    sample = [(row, predict(network, audio, row["target"]), rhythm(audio, row["target"], acoustic_gate["view"]))
              for row, audio, *_ in variants("validation")]
    best, measure = None, -float("inf")
    for weight in (.15, .35, .55, .7):
        fused = [(row, fuse(neural, acoustic, weight)) for row, neural, acoustic in sample]
        for threshold, evidence in product((.34, .40, .46, .52, .58, .64, .70), (.25, .38)):
            scores = metrics([comparison(row, events(curve, threshold, evidence)[0]) for row, curve in fused])
            wrong = scores["wrong_direction"] / max(1, scores["matched"])
            objective = scores["f1"] - .035 * scores["control_false_alarms_per_min"] - .23 * wrong
            if objective > measure:
                measure = objective
                best = {"gate": {"threshold": threshold, "evidence_threshold": evidence,
                                 "acoustic_weight": weight}, "validation": scores, "source": "original-validation"}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(best, indent=2) + "\n")
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=CHECKPOINT)
    parser.add_argument("--out", type=Path, default=FUSION_PATH)
    args = parser.parse_args()
    calibrate(args.model, args.out)
