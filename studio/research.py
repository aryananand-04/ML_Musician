"""Compare waveform edits and independent MIDI renders on held-out compositions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import soundfile as sf
import torch

from studio.benchmark import breakdown, comparison, json_file, metrics, select_cases
from studio.calibrate_rhythm import gate_for
from studio.data import variants as local_variants
from studio.fusion import fuse, load_gate
from studio.model import CHECKPOINT, baseline, events, load_model, predict
from studio.originals import variants
from studio.presentation import analyze_payload, waveform
from studio.rhythm import rhythm, stable_events
from studio.signal import RATE
from studio.train import fit_threshold


def benchmark(model_path, out, local_data=None, separation=False, cases=24):
    torch.set_num_threads(4)
    cnn, state = load_model(model_path)
    gate = gate_for()
    validation, baseline_curves, stem_curves = [], [], []
    for row, mix, _control, isolated, drums in variants("validation"):
        validation.append(row)
        baseline_curves.append(baseline(mix, row["target"]))
        stem_curves.append(baseline(mix, row["target"], isolated, drums))
    calibration = {"rhythm": gate, "cnn": state["calibration"], "fusion": load_gate(),
                   "onset": fit_threshold(validation, baseline_curves, baseline=True),
                   "stems": fit_threshold(validation, stem_curves, baseline=True)}
    separator = None
    if separation:
        from studio.separation import load_separator
        separator = load_separator()
        rows, curves = [], []
        for row, mix, *_ in variants("validation", ("midi",)):
            if row["target"] == "bass":
                rows.append(row)
                curves.append(baseline(mix, "bass", *separator(mix)))
        calibration["separator"] = fit_threshold(rows, curves, baseline=True)
    catalog, output = [], {}
    fitted = set(state["train_song_ids"]) | set(state["validation_song_ids"])

    def recorded_items():
        for row, audio, control, target, drum, _ in local_variants(local_data, ("real",), 1):
            yield row, audio, control, target, drum

    groups = [
        ("controlled", lambda: variants("test", ("stem",))),
        ("midi", lambda: variants("test", ("midi",))),
    ]
    if local_data is not None:
        groups.append(("recorded", recorded_items))
    for cohort, produce in groups:
        observations, results, plots = [], defaultdict(list), {}
        for row, mix, _control, isolated, drums in produce():
            if row["uuid"] in fitted:
                raise ValueError(f"Training/test overlap: {row['track']}")
            target = row["target"]
            tracked = rhythm(mix, target, gate["view"])
            results["rhythm"].append(comparison(row, stable_events(tracked, gate)[0]))
            learned = predict(cnn, mix, target)
            methods = {"fusion": fuse(learned, tracked, calibration["fusion"]["acoustic_weight"]),
                       "cnn": learned, "onset": baseline(mix, target),
                       "stems": baseline(mix, target, isolated, drums)}
            if separator is not None and cohort == "midi" and target == "bass":
                methods["separator"] = baseline(mix, target, *separator(mix))
            plots[row["id"]] = {"rhythm": tracked, "fusion": methods["fusion"], "cnn": learned}
            for method, curves in methods.items():
                setting = calibration[method]
                predictions, _ = events(curves, setting["threshold"], setting["evidence_threshold"])
                results[method].append(comparison(row, predictions))
            observations.append(row)
        if not observations:
            continue
        labels = {"rhythm": "Rhythm detector", "fusion": "Hybrid detector", "cnn": "Timing CNN", "onset": "Mix onset correlation",
                  "stems": "Isolated-stem diagnostic", "separator": "Pretrained separation / bass only"}
        output[cohort] = {
            "split": cohort, "songs": len({row["uuid"] for row in observations}), "clips": len(observations),
            "methods": [{"method": method, "label": labels[method], **metrics(data)}
                        for method, data in results.items()],
            "breakdown": breakdown(observations, results["rhythm"]),
        }
        chosen = select_cases(observations, results["rhythm"], cases)
        review = [(key, "rhythm", result) for key, result in chosen.items()]
        # If the conservative detector has zero control false alarms, replay a
        # few from the higher-recall detectors so the filter still teaches the tradeoff.
        if not any(result["outcome"] == "false-alarm" for result in chosen.values()):
            for method in ("fusion", "cnn"):
                examples = [(row["id"], method, result) for row, result in
                            zip(observations, results[method], strict=True) if result["outcome"] == "false-alarm"]
                review.extend(examples[:2])
        by_case = defaultdict(list)
        for key, method, result in review:
            by_case[key].append((method, result))
        for row, mix, control, *_ in produce():
            key = row["id"]
            for method, result in by_case.get(key, ()):
                case_id = key if method == "rhythm" else f"{key}-{method}"
                destination = out / "cases" / case_id
                destination.mkdir(parents=True, exist_ok=True)
                sf.write(destination / "mix.wav", mix, RATE, "PCM_16")
                sf.write(destination / "control.wav", control, RATE, "PCM_16")
                detail = {**row, "id": case_id, "outcome": result["outcome"],
                          "prediction": analyze_payload(mix, plots[key][method], calibration[method],
                                                        row["target"], method),
                          "control_waveform": waveform(control)}
                detail.setdefault("evidence_fraction", None)
                json_file(destination / "detail.json", detail)
                catalog.append({field: detail[field] for field in
                                ("id", "track", "target", "duration", "bpm", "origin", "outcome")})
        print(cohort, json.dumps(output[cohort]["methods"]), flush=True)
    report = {
        "dataset": "Original timing studies", "author": "Aryan Anand",
        "selected_epoch": state["best_epoch"], "seed": state["seed"],
        "train_songs": len(state["train_songs"]), "validation_songs": len(state["validation_songs"]),
        "calibration": calibration, "controlled": output.get("controlled"), "midi": output.get("midi"),
        "recorded": output.get("recorded"), "case_count": len(catalog), "cases": catalog,
        "interval_iou": 0.3, "history": state["history"],
    }
    json_file(out / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=CHECKPOINT)
    parser.add_argument("--out", type=Path, default=Path("benchmark"))
    parser.add_argument("--recordings", type=Path, help="Optional data directory with your own aligned recordings.")
    parser.add_argument("--cases", type=int, default=18, choices=range(1, 51), metavar="N")
    parser.add_argument("--separation", action="store_true")
    args = parser.parse_args()
    benchmark(args.model, args.out, args.recordings, args.separation, args.cases)
