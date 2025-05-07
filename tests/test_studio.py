import io
from pathlib import Path
import unittest

import numpy as np
import soundfile as sf

from studio.benchmark import comparison, metrics
from studio.data import frame_labels
from studio.markers import serialize_markers
from studio.originals import edit_score, score, synthesize, to_midi
from studio.server import create_app
from studio.signal import FPS, RATE, edit_stem


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.stem = np.random.default_rng(4).normal(0, 0.05, 10 * RATE).astype(np.float32)

    def test_constant_preserves_the_backing_and_recovers_both_directions(self):
        first, last = 2 * RATE, 6 * RATE
        for offset in (-75, 75):
            delay = round(offset * RATE / 1000)
            modified = edit_stem(self.stem, 2, 6, offset, "constant")
            np.testing.assert_allclose(modified[first:last], self.stem[first-delay:last-delay], atol=2e-8)
            np.testing.assert_array_equal(modified[:RATE], self.stem[:RATE])
            np.testing.assert_array_equal(modified[7*RATE:], self.stem[7*RATE:])

    def test_sham_changes_only_shoulders(self):
        modified = edit_stem(self.stem, 2, 6, 75, "sham")
        np.testing.assert_array_equal(modified[2*RATE:6*RATE], self.stem[2*RATE:6*RATE])
        self.assertGreater(float(np.max(abs(modified - self.stem))), 0.01)

    def test_drift_curve_and_masks(self):
        row = {"edit_region": [2, 6], "kind": "drift", "offset_ms": 100}
        labels = frame_labels(row, np.ones(10 * FPS, dtype=bool))
        self.assertEqual(labels[4 * FPS, 1], 50)
        self.assertEqual(labels[195, 3], 0)
        self.assertEqual(labels[4 * FPS, 3], 1)
        edited = edit_stem(self.stem, 2, 6, 100, "drift")
        self.assertAlmostEqual(float(edited[4 * RATE]), float(self.stem[4 * RATE - 800]), places=6)

    def test_metrics_include_misses_and_direction(self):
        truth = {"region": [2, 5], "duration": 10, "offset_ms": 70}
        matched = comparison(truth, [{"start": 2, "end": 5, "offset_ms": -30}])
        report = metrics([matched, comparison(truth, [])])
        self.assertEqual(report["matched"], 1)
        self.assertEqual(report["misses"], 1)
        self.assertEqual(report["wrong_direction"], 1)
        self.assertEqual(report["offset_mae_ms"], 100)

    def test_rendered_midi_moves_only_target_notes(self):
        tempo, notes = score(501, bpm=120, duration=13)
        changed, offsets = edit_score(notes, tempo, "bass", (3.4, 9.3), 75, "constant")
        self.assertEqual(offsets, [75.0] * 18)
        original = synthesize(to_midi(tempo, notes), 501, 13)
        edited = synthesize(to_midi(tempo, changed), 501, 13)
        for instrument in ("drums", "guitar", "keys"):
            np.testing.assert_array_equal(original[instrument], edited[instrument])
        self.assertFalse(np.array_equal(original["bass"], edited["bass"]))

    def test_open_marker_formats_keep_signed_offset_and_positions(self):
        event = {"start": 1.25, "end": 4.61, "offset_ms": -72.4, "trend": "drift", "evidence": .9}
        labels = serialize_markers("labels", "bass", [event])
        self.assertEqual(labels.strip().split("\t"), ["1.250", "4.610", "Bass early drift (-72.4 ms)"])
        self.assertIn("START=1250\nEND=4610", serialize_markers("ffmetadata", "bass", [event]))
        self.assertIn("bass,early,drift", serialize_markers("csv", "bass", [event]))


class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = create_app().test_client()

    def test_reference_has_media_and_delays_truth_reveal(self):
        case = self.client.get("/api/case/verified-pair").json
        self.assertNotIn("region", case)
        truth = self.client.get("/api/case/verified-pair/truth").json
        self.assertEqual(truth["offset_ms"], 75.0)
        clip = self.client.get(case["control"], headers={"Range": "bytes=0-63"})
        self.assertEqual(clip.status_code, 206)
        self.assertEqual(clip.data[:4], b"RIFF")
        clip.close()
        detection = case["prediction"]["events"]
        self.assertTrue(any(e["direction"] == "late" and abs(e["offset_ms"] - 75) <= 15
                            and e["start"] < 5 and e["end"] > 8 for e in detection))
        healthy, rate = sf.read(Path(__file__).resolve().parent.parent / "examples/reference/control.wav")
        stream = io.BytesIO()
        sf.write(stream, healthy, rate, format="WAV")
        stream.seek(0)
        response = self.client.post("/api/analyze", data={"audio": (stream, "control.wav"), "target": "bass"})
        self.assertEqual(response.json["events"], [])

    def test_marker_route_exports_validates_and_preserves_order(self):
        body = {"target": "bass", "events": [{"start": 4, "end": 8.91, "offset_ms": 83.4,
                                               "trend": "shift", "evidence": 1}]}
        for format_name in ("labels", "ffmetadata", "csv"):
            response = self.client.post(f"/api/markers/{format_name}", json=body)
            self.assertEqual(response.status_code, 200)
            self.assertIn("attachment", response.headers["Content-Disposition"])
        body["events"][0]["end"] = 2
        self.assertEqual(self.client.post("/api/markers/csv", json=body).status_code, 400)

    def test_mixed_audio_inference_abstains_on_silence(self):
        data = io.BytesIO()
        sf.write(data, np.zeros(4 * RATE), RATE, format="WAV")
        data.seek(0)
        config = self.client.get("/api/status").json
        response = self.client.post("/api/analyze", data={
            "audio": (data, "silent.wav"), "target": "guitar", "method": "cnn" if config["model"] else "onset",
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["events"], [])
        self.assertEqual(response.json["insufficient"], [[0, 4]])

    def test_separation_is_bass_only(self):
        data = io.BytesIO()
        sf.write(data, np.zeros(4 * RATE), RATE, format="WAV")
        data.seek(0)
        response = self.client.post("/api/analyze", data={
            "audio": (data, "silent.wav"), "target": "guitar", "method": "separation",
        })
        self.assertEqual(response.status_code, 400)
        self.assertIn("bass only", response.json["error"])

    def test_invalid_audio_and_unknown_media(self):
        self.assertEqual(self.client.post("/api/analyze", data={
            "audio": (io.BytesIO(b"not audio"), "audio.wav"),
        }).status_code, 400)
        self.assertEqual(self.client.get("/media/verified-pair/detail.json").status_code, 404)


if __name__ == "__main__":
    unittest.main()
