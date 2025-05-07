"""Does pretrained separation help guitar timing the way it helps bass?

Open-Unmix has no guitar source, so its "other" estimate (guitar plus keys)
stands in for the guitar stem. Thresholds are fitted on validation guitar
clips only, then every detector is scored on the same held-out guitar clips.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import torch

from studio.benchmark import comparison, json_file, metrics
from studio.calibrate_rhythm import gate_for
from studio.fusion import fuse, load_gate
from studio.model import CHECKPOINT, baseline, events, load_model, predict
from studio.originals import variants
from studio.rhythm import rhythm, stable_events
from studio.separation import load_separator
from studio.train import fit_threshold

LABELS = {"rhythm": "Rhythm detector", "fusion": "Hybrid detector", "cnn": "Timing CNN",
          "separator": "Pretrained separation (other) / guitar"}


def run(out, modes):
    torch.set_num_threads(4)
    cnn, state = load_model(CHECKPOINT)
    gate, fusion_gate = gate_for(), load_gate()
    separate = load_separator(("other", "drums"))

    rows, curves = [], []
    for row, mix, *_ in variants("validation", modes):
        if row["target"] == "guitar":
            rows.append(row)
            curves.append(baseline(mix, "guitar", *separate(mix)))
    calibration = fit_threshold(rows, curves, baseline=True)

    results, seconds = defaultdict(list), defaultdict(float)
    for row, mix, *_ in variants("test", modes):
        if row["target"] != "guitar":
            continue
        started = time.perf_counter()
        tracked = rhythm(mix, "guitar", gate["view"])
        results["rhythm"].append(comparison(row, stable_events(tracked, gate)[0]))
        seconds["rhythm"] += time.perf_counter() - started

        started = time.perf_counter()
        learned = predict(cnn, mix, "guitar")
        seconds["cnn"] += time.perf_counter() - started
        for name, curve, setting in (("cnn", learned, state["calibration"]),
                                     ("fusion", fuse(learned, tracked, fusion_gate["acoustic_weight"]), fusion_gate)):
            results[name].append(comparison(row, events(curve, setting["threshold"], setting["evidence_threshold"])[0]))

        started = time.perf_counter()
        curve = baseline(mix, "guitar", *separate(mix))
        results["separator"].append(comparison(row, events(curve, calibration["threshold"], calibration["evidence_threshold"])[0]))
        seconds["separator"] += time.perf_counter() - started

    report = {"modes": list(modes), "separator_calibration": calibration,
              "methods": [{"method": name, "label": LABELS[name], **metrics(data),
                           "seconds_per_clip": round(seconds[name] / len(data), 3) if seconds[name] else None}
                          for name, data in results.items()]}
    out.mkdir(parents=True, exist_ok=True)
    json_file(out / "guitar_separation.json", report)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/separation"))
    parser.add_argument("--modes", nargs="+", default=["midi", "stem"], choices=["midi", "stem"])
    args = parser.parse_args()
    run(args.out, tuple(args.modes))
