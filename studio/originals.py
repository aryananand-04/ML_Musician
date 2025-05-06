"""Compose original MIDI fixtures and synthesize them without external samples."""

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
from io import BytesIO
import json
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
from scipy.signal import lfilter

from studio.signal import RATE, TARGETS, edit_stem


PPQ = 960
SECONDS = 12
CHANNELS = {"bass": 0, "guitar": 1, "keys": 2, "drums": 9}
SEEDS = {"train": tuple(range(10, 26)), "validation": tuple(range(60, 66)),
         "test": tuple(range(100, 110))}


@dataclass(frozen=True)
class Note:
    voice: str
    pitch: int
    tick: int
    length: int
    velocity: int


def score(seed, bpm=None, duration=SECONDS):
    rng = np.random.default_rng(seed)
    bpm = int(bpm or rng.choice([82, 92, 100, 108, 120, 126, 138, 152]))
    tempo = mido.bpm2tempo(bpm)
    beats = int(duration * bpm / 60)
    root = int(rng.choice([35, 36, 38, 40, 41, 43, 45]))
    changes = rng.choice(np.array([0, -5, -2, 3, 5, 7]), 4, replace=False)
    offsets = {voice: int(rng.integers(-22, 24)) for voice in TARGETS}
    notes = []

    def add(voice, pitch, beat, length, velocity):
        jitter = int(rng.integers(-10, 11)) + offsets.get(voice, 0)
        onset = max(0, round(PPQ * beat) + jitter)
        velocity = int(np.clip(velocity + rng.integers(-11, 12), 25, 115))
        notes.append(Note(voice, int(pitch), onset, round(length * PPQ), velocity))

    for beat in range(beats):
        step = beat % 4
        pitch = root + changes[(beat // 4) % len(changes)]
        # Variably accented two-beat patterns with secondary pickup notes.
        add("drums", 36 if step in (0, 2) else 38, beat, .17, 105)
        add("drums", 42, beat, .06, 60)
        add("drums", 42, beat + .5, .06, 53)
        if step == 2 and seed % 3:
            add("drums", 36, beat + .5, .12, 76)
        add("bass", pitch if step in (0, 2) else pitch + (seed % 3) * 2, beat,
            .38 if step % 2 else .52, 94)
        if (beat + seed) % 4 in (1, 3):
            add("bass", pitch + (7 if step % 2 else 12), beat + .5, .25, 81)
        if step != 2 or seed % 2:
            for string, interval in enumerate((12, 19, 24)):
                add("guitar", pitch + interval, beat + (.5 if seed % 3 else 0) + string * .012,
                    .22 + .035 * string, 75 - 8 * string)
        if step == 0:
            for interval in (24, 28 if seed % 2 else 27, 31):
                add("keys", pitch + interval, beat, 1.5, 50)
    return tempo, notes


def to_midi(tempo, notes):
    midi = mido.MidiFile(type=1, ticks_per_beat=PPQ)
    midi.add_track().append(mido.MetaMessage("set_tempo", tempo=tempo))
    for voice, channel in CHANNELS.items():
        track = midi.add_track()
        edges = []
        for note in notes:
            if note.voice == voice:
                edges.extend(((note.tick, 1, note.pitch, note.velocity),
                              (note.tick + note.length, 0, note.pitch, 0)))
        previous = 0
        for tick, on, pitch, velocity in sorted(edges):
            track.append(mido.Message("note_on" if on else "note_off", note=pitch, channel=channel,
                                      velocity=velocity, time=tick - previous))
            previous = tick
    output = BytesIO()
    midi.save(file=output)
    return output.getvalue()


def edit_score(notes, tempo, target, region, offset, kind):
    if kind == "control":
        return list(notes), []
    start, end = region
    changed = []
    result = []
    for note in notes:
        time = mido.tick2second(note.tick, PPQ, tempo)
        if note.voice != target or not start <= time < end:
            result.append(note)
            continue
        amount = offset / 1000
        if kind == "drift":
            amount *= (time - start) / (end - start)
        shift = round(mido.second2tick(amount, PPQ, tempo))
        result.append(replace(note, tick=note.tick + shift))
        changed.append(round(1000 * mido.tick2second(shift, PPQ, tempo), 5))
    return result, changed


def read_midi(payload):
    midi = mido.MidiFile(file=BytesIO(payload))
    names = {value: key for key, value in CHANNELS.items()}
    active = defaultdict(list)
    tick = tempo_tick = 0
    tempo = 500000
    tempo_time = 0.0
    for message in mido.merge_tracks(midi.tracks):
        tick += message.time
        elapsed = tempo_time + mido.tick2second(tick - tempo_tick, midi.ticks_per_beat, tempo)
        if message.type == "set_tempo":
            tempo, tempo_tick, tempo_time = message.tempo, tick, elapsed
            continue
        if message.type not in {"note_on", "note_off"} or message.channel not in names:
            continue
        voice = names[message.channel]
        queue = active[voice, message.note]
        if message.type == "note_on" and message.velocity:
            queue.append((elapsed, message.velocity))
        elif queue:
            start, velocity = queue.pop(0)
            yield voice, message.note, start, elapsed - start, velocity


def note_sound(voice, pitch, length, velocity, patch, position):
    t = np.arange(max(1, round(length * RATE) + round(.075 * RATE))) / RATE
    level = (velocity / 100) ** 1.4
    if voice == "drums":
        noise = np.random.default_rng([patch, pitch, position]).normal(0, 1, len(t))
        if pitch == 36:
            thump = np.sin(2 * np.pi * (53 * t + 2.3 * (1 - np.exp(-25 * t))))
            return .65 * level * thump * np.exp(-26 * t) * np.minimum(t / .003, 1)
        bright = lfilter([1, -1], [1, -.2], noise)
        if pitch == 38:
            body = np.sin(2 * np.pi * 168 * t) * np.exp(-35 * t)
            return .31 * level * (body + .48 * bright * np.exp(-30 * t))
        return .072 * level * bright * np.exp(-51 * t)
    hz = 440 * 2 ** ((pitch - 69) / 12)
    phase = 2 * np.pi * hz * t
    attack = .003 + (patch % 5) * .0015 if voice == "bass" else .011 if voice == "guitar" else .041
    envelope = np.minimum(t / attack, 1) * np.exp(-np.maximum(t - length, 0) / .022)
    if voice == "bass":
        parts = np.sin(phase) + (.29 + .11 * (patch % 4)) * np.sin(2 * phase) * np.exp(-5 * t)
        parts += .24 * np.sin(3 * phase) * np.exp(-13 * t) + .11 * np.sin(5 * phase) * np.exp(-16 * t)
        return .37 * level * parts * envelope * np.exp(-2.5 * t)
    if voice == "guitar":
        partials = sum(np.cos((i + .0021 * i * i) * phase) * np.exp(-i * t * 2.6) / i
                       for i in range(1, 8 + patch % 4))
        return .105 * level * partials * envelope * np.exp(-3 * t)
    return .045 * level * (np.sin(phase) + .2 * np.sin(2 * phase)) * envelope


def synthesize(payload, seed, duration=SECONDS):
    audio = {voice: np.zeros(round(duration * RATE), np.float32) for voice in CHANNELS}
    counter = defaultdict(int)
    for voice, pitch, start, length, velocity in read_midi(payload):
        index = round(RATE * start)
        count = counter[voice, pitch]
        counter[voice, pitch] += 1
        if index < len(audio[voice]):
            chunk = note_sound(voice, pitch, length, velocity, seed, count)[:len(audio[voice]) - index]
            audio[voice][index:index + len(chunk)] += chunk
    return audio


def variants(split, modes=("stem", "midi")):
    for seed in SEEDS[split]:
        tempo, notes = score(seed)
        original = synthesize(to_midi(tempo, notes), seed)
        rng = np.random.default_rng(seed + 10000)
        region = (float(rng.uniform(2.25, 4.15)), float(rng.uniform(7.65, 9.70)))
        for target in TARGETS:
            target_audio = original[target] * float(rng.choice([.52, .73, 1, 1.35, 1.65]))
            multiplier = np.max(np.abs(target_audio)) / max(np.max(np.abs(original[target])), 1e-9)
            backing = sum(samples for voice, samples in original.items() if voice != target)
            control = backing + target_audio
            gain = .88 / max(.88, float(np.max(np.abs(backing)) + np.max(np.abs(target_audio))))
            for mode in modes:
                recipes = [("control", 0), ("constant", -100), ("constant", -75), ("constant", -40),
                           ("constant", 40), ("constant", 75), ("constant", 100), ("drift", -110), ("drift", 110)]
                for index, (kind, offset) in enumerate(recipes):
                    applied = offset
                    if kind == "control":
                        edited = target_audio
                    elif mode == "midi":
                        edited_notes, shifts = edit_score(notes, tempo, target, region, offset, kind)
                        if not shifts:
                            raise ValueError("Fixture unexpectedly lacks edited MIDI notes")
                        edited = synthesize(to_midi(tempo, edited_notes), seed)[target] * multiplier
                        applied = shifts[-1] if kind == "drift" else float(np.median(shifts))
                    else:
                        edited = edit_stem(target_audio, *region, offset, kind)
                    metadata = {
                        "id": f"study-{seed:03d}-{target}-{mode}-{index}",
                        "track": f"Study {seed:03d}", "uuid": f"original-{seed:03d}", "origin": mode,
                        "split": split, "target": target, "kind": kind, "duration": SECONDS,
                        "offset_ms": applied, "requested_offset_ms": offset,
                        "midi_note_offsets_ms": shifts if mode == "midi" and kind != "control" else [],
                        "region": list(region) if kind != "control" else None,
                        "edit_region": list(region) if kind != "control" else None,
                        "bpm": round(mido.tempo2bpm(tempo), 2), "instruments": {target: target.title()},
                        "target_to_drums_db": round(float(20 * np.log10(np.linalg.norm(target_audio)
                                                                      / np.linalg.norm(original["drums"]))), 1),
                        "seed": seed, "clip_start": 0,
                    }
                    yield metadata, (backing + edited) * gain, control * gain, edited * gain, original["drums"] * gain


def reference(out):
    seed, duration = 501, 13
    tempo, notes = score(seed, bpm=120, duration=duration)
    region, delay = (3.4, 9.3), 75
    changed, amounts = edit_score(notes, tempo, "bass", region, delay, "constant")
    encoded = [to_midi(tempo, variant) for variant in (notes, changed)]
    a, b = (synthesize(payload, seed, duration) for payload in encoded)
    for instrument in ("drums", "guitar", "keys"):
        np.testing.assert_array_equal(a[instrument], b[instrument])
    control, shifted = (sum(item.values()) * .52 for item in (a, b))
    out.mkdir(parents=True, exist_ok=True)
    for filename, payload in zip(("control.mid", "shifted.mid"), encoded, strict=True):
        (out / filename).write_bytes(payload)
    for filename, wave in zip(("control.wav", "shifted.wav"), (control, shifted), strict=True):
        sf.write(out / filename, wave, RATE, "PCM_24")
    report = {
        "author": "Aryan Anand", "track": "Reference study", "format": "original-midi",
        "seed": seed, "sample_rate_hz": RATE, "notes_edited": len(amounts),
        "plateau_in_clip_s": list(region), "requested_offset_ms": delay,
        "applied_offset_ms": float(np.median(amounts)), "transition_in_clip_s": [],
        "fixed_instruments": ["drums", "guitar", "keys"],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def export_pairs(out, split, method):
    out.mkdir(parents=True, exist_ok=False)
    labels = []
    for row, mix, control, *_ in variants(split, (method,)):
        edited_name, control_name = f"{row['id']}-B.wav", f"{row['id']}-A.wav"
        sf.write(out / edited_name, mix, RATE, "PCM_16")
        sf.write(out / control_name, control, RATE, "PCM_16")
        labels.append(json.dumps(dict(row, mix=edited_name, control=control_name)))
    (out / "manifest.jsonl").write_text("\n".join(labels) + "\n")
    print(f"Rendered {len(labels)} pairs from {split}/{method} into {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("examples/reference"))
    parser.add_argument("--split", choices=SEEDS)
    parser.add_argument("--method", choices=("midi", "stem"), default="midi")
    args = parser.parse_args()
    if args.split:
        export_pairs(args.out, args.split, args.method)
    else:
        print(json.dumps(reference(args.out), indent=2))
