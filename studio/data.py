"""Import your own aligned recordings and generate labeled timing variants."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
import soundfile as sf

from studio.files import write_file
from studio.signal import FADE_S, FPS, HOP, RATE, TARGETS, edit_stem, evidence_from_stems, mono


SOURCE_TAKE_S = 66
CLIP_S = 10
SEED = 1927
DEFAULT_DATA = Path("data/benchmark")


def read_excerpt(data):
    with sf.SoundFile(BytesIO(data) if isinstance(data, bytes) else data) as source:
        audio = source.read(SOURCE_TAKE_S * source.samplerate, dtype="float32", always_2d=True)
        return mono(audio, source.samplerate)


def save_track(path, metadata, signals):
    frames = min(map(len, signals.values()))
    if frames < CLIP_S * RATE:
        raise ValueError("Track needs at least ten seconds of aligned audio.")
    out = BytesIO()
    np.savez_compressed(out, info=json.dumps(metadata), **{k: v[:frames] for k, v in signals.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    write_file(path, out.getvalue())


def prepare_local(root, name, bass, drums, guitar=None, mix=None, tempo=None, source=None):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", name):
        raise ValueError("Use an anonymous recording ID containing only letters, digits, hyphens or underscores.")
    signals = {"bass": read_excerpt(bass), "drums": read_excerpt(drums)}
    if guitar:
        signals["guitar"] = read_excerpt(guitar)
    if mix:
        signals["mix"] = read_excerpt(mix)
    if max(map(len, signals.values())) - min(map(len, signals.values())) > HOP:
        raise ValueError("Export the stems from the same start with matching lengths.")
    frames = min(map(len, signals.values()))
    if mix is None:
        signals["mix"] = sum(audio[:frames] for audio in signals.values())
    metadata = {
        "track": name, "uuid": f"recording:{name}", "origin": "recorded", "split": "real",
        "bpm": tempo, "instruments": {"bass": "Recorded bass", "guitar": "Recorded guitar"},
        "source": source,
    }
    save_track(root / "real" / f"{name}.npz", metadata, signals)


def render_dataset(root, out, split, count, seed):
    out.mkdir(parents=True, exist_ok=False)
    manifest = []
    for row, mix, control, _isolated, _drums, evidence in variants(root, (split,), count, seed):
        prefix = row["id"]
        mix_name, control_name = f"{prefix}-mix.wav", f"{prefix}-control.wav"
        sf.write(out / mix_name, mix, RATE, "PCM_16")
        sf.write(out / control_name, control, RATE, "PCM_16")
        manifest.append({
            **row, "mix": mix_name, "control": control_name,
            "sample_rate": RATE, "frame_hop": HOP, "fade_s": FADE_S,
            "evidence_mask": "".join(evidence.astype(int).astype(str)),
        })
    write_file(out / "manifest.jsonl", "".join(json.dumps(row) + "\n" for row in manifest).encode())
    print(f"Rendered {len(manifest)} pairs from {split} into {out}")


def variants(root, splits, clips_per_song=3, seed=SEED):
    """Yield identically scaled reference/edited pairs with song-level provenance."""
    track_ids = {}
    for split in ("train", "validation", "test", "real"):
        for path in sorted((root / split).glob("*.npz")):
            with np.load(path) as pack:
                info = json.loads(str(pack["info"]))
            if track_ids.setdefault(info["uuid"], split) != split:
                raise ValueError(f"Song identity crosses splits: {info['track']}")
    for split in splits:
        for path in sorted((root / split).glob("*.npz")):
            with np.load(path) as pack:
                info = json.loads(str(pack["info"]))
                audio = {key: pack[key] for key in pack.files if key != "info"}
            for target in TARGETS:
                if target in audio:
                    yield from track_variants(info, audio, target, clips_per_song, seed)


def track_variants(info, audio, target, clips_per_song, seed):
    rng = np.random.default_rng([seed, sum(info["track"].encode()), TARGETS.index(target)])
    frames = CLIP_S * RATE
    final_start = len(audio["mix"]) - frames
    candidates = np.unique(np.r_[np.arange(0, final_start + 1, 2 * RATE), final_start])
    activities = []
    for start in candidates:
        take = slice(start, start + frames)
        activity = evidence_from_stems(audio[target][take], audio["drums"][take], audio["mix"][take], target)
        activities.append(activity.mean())
    # Keep active examples and some sparse passages for the evidence head.
    ranked = np.argsort(-(np.asarray(activities) + rng.uniform(0, 0.15, len(candidates))))
    selected = ranked[:clips_per_song]
    if clips_per_song >= 3 and len(ranked) > clips_per_song and activities[ranked[-1]] < 0.35:
        selected[-1] = ranked[-1]
    for clip_number, index in enumerate(selected):
        first = int(candidates[index])
        take = slice(first, first + frames)
        target_audio, drums, original = (audio[key][take] for key in (target, "drums", "mix"))
        level_db = float(rng.choice([-6, -3, 0, 3, 6]))
        level = 10 ** (level_db / 20)
        backing = original - target_audio
        target_audio = target_audio * level
        control = backing + target_audio
        mix_bound = np.max(np.abs(backing)) + np.max(np.abs(target_audio))
        gain = min(1.0, 0.89 / max(float(mix_bound), 1e-8))
        evidence = evidence_from_stems(target_audio, drums, control, target)
        start = float(rng.uniform(1.5, 3.6))
        end = min(8.4, start + float(rng.uniform(2.6, 4.6)))
        drift = float(rng.choice([-120, -100, 100, 120]))
        recipes = [("control", 0), ("sham", drift)]
        recipes.extend(("constant", ms * sign) for ms in (25, 50, 75, 100) for sign in (-1, 1))
        recipes.extend((("drift", drift), ("drift", -drift)))
        with np.errstate(divide="ignore"):
            ratio = 10 * np.log10((np.mean(target_audio ** 2) + 1e-10) / (np.mean(drums ** 2) + 1e-10))
        base = {
            **info, "target": target, "clip_start": first / RATE, "target_to_drums_db": round(float(ratio), 1),
            "gain_db": level_db, "seed": seed, "duration": CLIP_S,
        }
        for n, (kind, offset) in enumerate(recipes):
            changed = edit_stem(target_audio, start, end, offset, kind)
            shifted = backing + changed
            changed_region = kind in {"constant", "drift"}
            row = {
                **base, "id": f"{info['track']}-{target}-{clip_number}-{n}", "kind": kind,
                "offset_ms": offset if changed_region else 0, "edit_offset_ms": offset,
                "region": [round(start, 5), round(end, 5)] if changed_region else None,
                "edit_region": [round(start, 5), round(end, 5)] if kind != "control" else None,
                "evidence_fraction": round(float(evidence.mean()), 3),
            }
            yield row, shifted * gain, control * gain, changed * gain, drums * gain, evidence


def frame_labels(row, evidence):
    timeline = np.arange(len(evidence)) / FPS
    valid = np.ones(len(evidence), dtype=bool)
    offset = np.zeros(len(evidence), dtype=np.float32)
    event = np.zeros(len(evidence), dtype=np.float32)
    if row["edit_region"] is not None:
        start, end = row["edit_region"]
        active = (start <= timeline) & (timeline < end)
        if row["kind"] != "sham":
            if row.get("origin") != "midi":
                valid &= ~(((start - FADE_S <= timeline) & (timeline < start))
                           | ((end <= timeline) & (timeline <= end + FADE_S)))
            event[active] = 1
            offset[active] = row["offset_ms"]
            if row["kind"] == "drift":
                offset[active] = row.get("requested_offset_ms", row["offset_ms"])
                offset[active] *= (timeline[active] - start) / (end - start)
    return np.column_stack((event, offset, evidence, valid)).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    commands = parser.add_subparsers(dest="command", required=True)
    render = commands.add_parser("render", help="Write mixed WAV pairs and a labeled JSONL manifest")
    render.add_argument("--out", type=Path, required=True)
    render.add_argument("--split", choices=("train", "validation", "test", "real"), default="train")
    render.add_argument("--clips", type=int, default=3, choices=range(1, 11), metavar="N")
    render.add_argument("--seed", type=int, default=SEED)
    local = commands.add_parser("recording", help="Import aligned real stems for a separate evaluation")
    local.add_argument("id")
    for name in ("bass", "drums", "guitar", "mix"):
        local.add_argument(f"--{name}", type=Path, required=name in {"bass", "drums"})
    local.add_argument("--bpm", type=float)
    args = parser.parse_args()
    if args.command == "render":
        render_dataset(args.data, args.out, args.split, args.clips, args.seed)
    else:
        prepare_local(args.data, args.id, args.bass, args.drums, args.guitar, args.mix, args.bpm)


if __name__ == "__main__":
    main()
