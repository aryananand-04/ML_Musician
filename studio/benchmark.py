"""Shared scoring, breakdowns, and listening case selection."""

from collections import defaultdict
import json

import numpy as np

from studio.files import write_file
from pathlib import Path
from studio.train import iou


OUTPUT = Path("benchmark")
def comparison(row, predictions):
    trues = row["region"] is not None
    best = max(predictions, key=lambda event: iou(event, row["region"]), default=None)
    matched = best is not None and iou(best, row["region"]) >= 0.3
    error = best["offset_ms"] - row["offset_ms"] if matched else None
    wrong = bool(matched and (best["offset_ms"] >= 0) != (row["offset_ms"] >= 0))
    if wrong:
        tag = "wrong-direction"
    elif matched:
        tag = "matched"
    elif trues:
        tag = "missed"
    elif predictions:
        tag = "false-alarm"
    else:
        tag = "clean"
    return {
        "tp": int(matched), "fp": len(predictions) - int(matched), "fn": int(trues and not matched),
        "control": row["duration"] if not trues else 0, "error": error, "wrong": wrong, "outcome": tag,
    }


def metrics(results):
    tp, fp, fn, control = (sum(item[key] for item in results) for key in ("tp", "fp", "fn", "control"))
    errors = [item["error"] for item in results if item["error"] is not None]
    return {
        "clips": len(results), "matched": tp, "misses": fn, "extra_intervals": fp,
        "f1": round(2 * tp / max(2 * tp + fp + fn, 1), 3),
        "precision": round(tp / max(tp + fp, 1), 3), "recall": round(tp / max(tp + fn, 1), 3),
        "control_false_alarms_per_min": round(sum(r["fp"] for r in results if r["control"]) * 60 / control, 2)
        if control else None,
        "offset_mae_ms": round(float(np.mean(np.abs(errors))), 1) if errors else None,
        "offset_bias_ms": round(float(np.mean(errors)), 1) if errors else None,
        "wrong_direction": sum(r["wrong"] for r in results),
    }


def breakdown(rows, results):
    groups = defaultdict(list)
    for row, result in zip(rows, results, strict=True):
        bpm = row["bpm"]
        tempo = "Unknown" if bpm is None else "Below 100 BPM" if bpm < 100 else "100–139 BPM" if bpm < 140 else "140+ BPM"
        mix = row["target_to_drums_db"]
        level = "Below −6 dB" if mix < -6 else "−6 to +6 dB" if mix <= 6 else "Above +6 dB"
        offset = f"{abs(row['offset_ms'])} ms" if row["offset_ms"] else "Controls"
        for category, value in (
            ("target", row["target"].title()), ("offset", offset), ("tempo", tempo),
            ("instrument", row["instruments"][row["target"]]), ("level", level), ("edit", row["kind"].title()),
        ):
            groups[category, value].append(result)
    return {
        category: [{"label": value, **metrics(items)}
                   for (axis, value), items in sorted(groups.items()) if axis == category]
        for category in ("target", "offset", "tempo", "instrument", "level", "edit")
    }


def select_cases(rows, results, limit):
    groups = defaultdict(list)
    for row, result in zip(rows, results, strict=True):
        groups[result["outcome"]].append((row, result))
    chosen = {}
    for index in range(limit):
        for category in ("matched", "missed", "false-alarm", "wrong-direction", "clean"):
            if len(chosen) >= limit:
                return chosen
            queue = groups[category]
            if index < len(queue):
                row, result = queue[index]
                chosen[row["id"]] = result
    return chosen


def json_file(destination, content):
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_file(destination, (json.dumps(content, indent=2, ensure_ascii=False) + "\n").encode())
