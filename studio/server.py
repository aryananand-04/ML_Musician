"""Run the listening and benchmark interface on a local port."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import re

from flask import Flask, Response, abort, jsonify, render_template, request, send_from_directory
import numpy as np
import soundfile as sf
import torch
from werkzeug.exceptions import RequestEntityTooLarge

from studio.benchmark import OUTPUT
from studio.calibrate_rhythm import GATE_PATH, gate_for
from studio.fusion import FUSION_PATH, fuse, load_gate
from studio.markers import FORMATS, serialize_markers
from studio.model import CHECKPOINT, baseline, load_model, predict
from studio.presentation import analyze_payload, waveform
from studio.rhythm import rhythm
from studio import separation
from studio.signal import MAX_CLIP_S, MIN_CLIP_S, TARGETS, mono


ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "reference"
DEMO_ID = "verified-pair"
FALLBACK = {"threshold": 0.25, "evidence_threshold": 0.16}
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,100}")


def create_app(model_path=ROOT / CHECKPOINT, benchmark_path=ROOT / OUTPUT):
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=100 * 1024 ** 2)
    model_path, benchmark_path = Path(model_path).resolve(), Path(benchmark_path).resolve()
    torch.set_num_threads(4)

    @lru_cache(maxsize=1)
    def model_version(_mtime):
        return load_model(model_path)

    @lru_cache(maxsize=1)
    def separator():
        return separation.load_separator(cache=False)

    def report():
        path = benchmark_path / "report.json"
        return json.loads(path.read_text()) if path.is_file() else None

    def case_list():
        data = report()
        seed_demo = {"id": DEMO_ID, "track": "Reference study", "target": "bass",
                     "duration": 13, "bpm": 120, "origin": "midi", "outcome": "reference"}
        return [seed_demo] + (data["cases"] if data else [])

    def case_path(case_id):
        if not SAFE_ID.fullmatch(case_id) or case_id not in {item["id"] for item in case_list()}:
            abort(404)
        return EXAMPLE if case_id == DEMO_ID else benchmark_path / "cases" / case_id

    def run_analysis(audio, target, method):
        if method in {"cnn", "fusion"}:
            if not model_path.is_file():
                raise ValueError("The model checkpoint is missing. Choose Onset baseline or train a checkpoint.")
            model, state = model_version(model_path.stat().st_mtime_ns)
            curves, gate = predict(model, audio, target), state["calibration"]
            if method == "fusion":
                acoustic_gate = gate_for(ROOT / GATE_PATH)
                gate = load_gate(ROOT / FUSION_PATH)
                curves = fuse(curves, rhythm(audio, target, acoustic_gate["view"]), gate["acoustic_weight"])
        elif method == "separation":
            # Guitar has no separated stem: the "other" estimate also carries keys,
            # and it reversed early/late in about half of the matched guitar edits.
            if target != "bass":
                raise ValueError("Separation is available for bass only. Use Hybrid detector for guitar.")
            if not separation.available():
                raise ValueError("Install requirements-separation.txt to use the separation detector.")
            gate = json.loads((ROOT / separation.GATE_PATH).read_text())
            curves = baseline(audio, target, *separator()(audio))
        elif method == "rhythm":
            gate = gate_for(ROOT / GATE_PATH)
            curves = rhythm(audio, target, gate["view"])
        else:
            data = report()
            gate = data["calibration"]["onset"] if data else FALLBACK
            curves = baseline(audio, target)
        # A quiet or nearly silent file cannot support an acoustic timing decision.
        if np.sqrt(np.mean(audio ** 2)) < 0.0002:
            curves[:] = 0
        return analyze_payload(audio, curves, gate, target, method)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/status")
    def status():
        data = report()
        return jsonify(model=model_path.is_file(), separation=separation.available(), cases=case_list(),
                       benchmark={key: data.get(key) for key in (
                           "dataset", "controlled", "midi", "recorded", "train_songs", "validation_songs",
                           "case_count", "selected_epoch", "interval_iou", "history",
                       )} if data else None)

    @app.get("/api/case/<case_id>")
    def get_case(case_id):
        folder = case_path(case_id)
        if case_id == DEMO_ID:
            control, rate = sf.read(folder / "control.wav", dtype="float32")
            edited, rate = sf.read(folder / "shifted.wav", dtype="float32")
            prediction = run_analysis(mono(edited, rate), "bass", "rhythm")
            answer = {"prediction": prediction, "control_waveform": waveform(mono(control, rate))}
        else:
            detail = json.loads((folder / "detail.json").read_text())
            answer = {key: detail[key] for key in ("prediction", "control_waveform")}
        return jsonify(**answer,
                       mix=f"/media/{case_id}/mix.wav", control=f"/media/{case_id}/control.wav")

    @app.get("/api/case/<case_id>/truth")
    def reveal(case_id):
        folder = case_path(case_id)
        if case_id == DEMO_ID:
            detail = json.loads((folder / "report.json").read_text())
            return jsonify(region=detail["plateau_in_clip_s"], offset_ms=detail["applied_offset_ms"],
                           kind="constant", target="bass", transition=detail["transition_in_clip_s"])
        row = json.loads((folder / "detail.json").read_text())
        return jsonify(**{key: row[key] for key in (
            "region", "offset_ms", "kind", "target", "evidence_fraction", "target_to_drums_db",
        )})

    @app.get("/media/<case_id>/<filename>")
    def media(case_id, filename):
        if filename not in {"mix.wav", "control.wav"}:
            abort(404)
        folder = case_path(case_id)
        source = "shifted.wav" if case_id == DEMO_ID and filename == "mix.wav" else filename
        return send_from_directory(folder, source, mimetype="audio/wav", conditional=True)

    @app.post("/api/analyze")
    def analyze():
        target = request.form.get("target", "bass")
        method = request.form.get("method", "rhythm")
        clip = request.files.get("audio")
        if clip is None or target not in TARGETS or method not in {"rhythm", "fusion", "cnn", "onset", "separation"}:
            return jsonify(error="Choose a WAV or FLAC file, target instrument, and analysis method."), 400
        try:
            with sf.SoundFile(clip.stream) as audio:
                if audio.format not in {"WAV", "WAVEX", "FLAC", "RF64"}:
                    raise ValueError("Choose a WAV or FLAC file.")
                duration = audio.frames / audio.samplerate
                if not MIN_CLIP_S <= duration <= MAX_CLIP_S:
                    raise ValueError(f"Use a clip between {MIN_CLIP_S} and {MAX_CLIP_S} seconds.")
                if audio.channels > 2 or not 8_000 <= audio.samplerate <= 192_000:
                    raise ValueError("Use mono or stereo audio between 8 kHz and 192 kHz.")
                samples = mono(audio.read(dtype="float32", always_2d=True), audio.samplerate)
            return jsonify(run_analysis(samples, target, method))
        except sf.LibsndfileError:
            return jsonify(error="This audio file could not be decoded. Try exporting it as WAV."), 400
        except ValueError as error:
            return jsonify(error=str(error)), 400

    @app.errorhandler(RequestEntityTooLarge)
    def size_limit(_error):
        return jsonify(error="This file exceeds 100 MB. Export a shorter excerpt."), 413

    @app.post("/api/markers/<format_name>")
    def markers(format_name):
        details = request.get_json(silent=True)
        if not isinstance(details, dict):
            return jsonify(error="Choose passages to export."), 400
        try:
            content = serialize_markers(format_name, details.get("target"), details.get("events"))
        except ValueError as error:
            return jsonify(error=str(error)), 400
        filename, media_type = FORMATS[format_name]
        return Response(content, mimetype=media_type,
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model", type=Path, default=ROOT / CHECKPOINT)
    parser.add_argument("--benchmark", type=Path, default=ROOT / OUTPUT)
    args = parser.parse_args()
    create_app(args.model, args.benchmark).run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
