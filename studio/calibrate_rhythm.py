"""Choose the acoustic detector's operating point on original validation music."""

import argparse
from itertools import product
import json
from pathlib import Path

from studio.benchmark import comparison, metrics
from studio.originals import variants
from studio.rhythm import DEFAULT_GATE, rhythm, stable_events


GATE_PATH = Path("models/rhythm.json")


def gate_for(path=GATE_PATH):
    return json.loads(path.read_text())["gate"] if path.is_file() else DEFAULT_GATE


def calibrate(destination=GATE_PATH):
    views = ("plain", "hybrid")
    samples = {view: [] for view in views}
    for row, audio, *_ in variants("validation"):
        for view in views:
            samples[view].append((row, rhythm(audio, row["target"], view)))
    best_key = (-float("inf"), 0)
    result = None
    for view, threshold, gap, duration in product(views, (.16, .20, .24, .28, .33, .38),
                                                  (.38, .58, .78), (.6, .85, 1.15)):
        gate = dict(DEFAULT_GATE, view=view, threshold=threshold, gap=gap, duration=duration)
        results = [comparison(row, stable_events(curve, gate)[0]) for row, curve in samples[view]]
        summary = metrics(results)
        wrong = summary["wrong_direction"] / max(1, summary["matched"])
        quality = summary["f1"] - .035 * summary["control_false_alarms_per_min"] - .24 * wrong
        key = quality, summary["f1"]
        if key > best_key:
            best_key = key
            result = {"gate": gate, "validation": summary, "source": "original-validation"}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=GATE_PATH)
    calibrate(parser.parse_args().out)
