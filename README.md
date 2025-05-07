<div align="center">

# Bass Timing Studio

**Aryan Anand**

**Find the moment a bass or guitar part moves ahead of the drums or falls behind.**

[Hear the reference edit](examples/reference/shifted.wav) · [Hear the original mix](examples/reference/control.wav) · [Explore the benchmark](benchmark/report.json)

</div>

![Bass Timing Studio showing the measured late bass passage and the revealed MIDI edit on the same waveform](docs/reference-studio.png)

## Start with your ears

Run the studio from this folder, then open [localhost:8765](http://127.0.0.1:8765).

~~~sh
./start.sh
~~~

The first clip is an original 13-second study. **A** is the control. **B** moves 18 bass notes **75.0 ms late** between **3.40 and 9.30 s**. Drums, guitar, and keys render identically in both versions. The rhythm detector finds **4.00–8.91 s** and estimates **+83.4 ms**. Click the highlighted passage to loop it. Then switch to A and hear the same moment before revealing the edit.

The two WAVs, both MIDI files, and the exact injection report live in [examples/reference](examples/reference/). You can hear the edit, inspect the notes, and reproduce the pair from the same score.

## Work on a mix

1. Open a mono or stereo **WAV or FLAC** between 3 seconds and 3 minutes.
2. Choose **Bass** or **Guitar**. The waveform highlights sustained timing changes. A minus sign means early and a plus sign means late.
3. Click a passage to audition it on loop. Trace brightness shows rhythmic evidence. Turn on the beat grid when a regular pulse is available.
4. Export the passages you want to review as labels, chapters, or CSV.

| Mode | When to use it |
| --- | --- |
| **Separation detector** | Default for bass. Separate bass and drums with a pretrained model, then compare their onsets. Bass only. |
| **Rhythm detector** | A short list of passages with sustained acoustic evidence. No extra install. |
| **Hybrid detector** | Default for guitar. Combine a model trained on original music with an acoustic estimate of the offset. |
| **Timing CNN** | Run the learned timing and evidence model directly. |
| **Onset baseline** | Compare against simple band-limited onset correlation. |

Timing here means **a change in the detected relationship between the instrument and the drums**. A consistently laid-back player can be perfectly steady. The studio flags passages for a listening decision.

## Take the markers into an editor

| Export | How to use it |
| --- | --- |
| **Audacity labels** | Open the audio in Audacity. Use **File → Import → Labels** and choose the downloaded text file. The region times use seconds from the start of the clip. [Audacity label format](https://manual.audacityteam.org/man/importing_and_exporting_labels.html) |
| **FFmpeg chapters** | Attach the exported chapter file to a lossless audio container. The example below preserves the audio stream. |
| **CSV** | Use start and end seconds, signed milliseconds, instrument, shift type, and evidence in another editor or your own scripts. |

~~~sh
ffmpeg -i shifted.wav -f ffmetadata -i timing-chapters.ffmeta \
  -map 0:a -map_metadata 1 -map_chapters 1 -c:a copy marked.mka
ffprobe -v error -show_chapters marked.mka
~~~

The reference export was round-tripped through FFmpeg. Its chapter came back as **4.000–8.910 s**, titled **Bass late shift (+83.4 ms)**. The decoded audio hashes matched before and after. The Audacity text and CSV outputs were checked for the same timestamps and signed label.

## The two-edit experiment

~~~mermaid
flowchart LR
    S["Original MIDI score"] --> A["Render control"]
    S --> B["Shift target MIDI notes, then render"]
    A --> C["Shift the rendered target stem, then remix"]
    B --> D["Analyze mixed audio"]
    C --> D
    D --> E["Compare passages, direction, and offset"]
~~~

Each held-out composition is evaluated twice. **MIDI renders** change note times before synthesis. **Stem edits** shift the rendered instrument while the backing stays fixed. Both methods use the same composition and a known timing edit.

The original library uses deterministic scores and a local synthesizer. The training, validation, and test compositions have disjoint IDs. Thresholds are selected on validation only. Test results are broken down by target, offset, tempo, mix level, and constant shift versus gradual drift.

## Explore the benchmark

The benchmark covers **360 clips from 10 held-out original compositions**. It compares MIDI renders and stem edits across instruments, tempos, offset sizes, and mix levels.

Open **Benchmark → Listening cases** to audition **44 examples**, switch between their original and edited audio, and reveal the timing change alongside the detector output. Use **Your recordings** to evaluate sessions you supply.

## Rebuild the experiment

The shipped checkpoint and listening library work offline. For a fresh environment and a full rerun:

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m studio.originals
python -m studio.train --original --width 24 --epochs 6 --batch 24
python -m studio.calibrate_rhythm
python -m studio.fusion
python -m studio.research
python -m unittest discover -s tests -v
~~~

Export a standalone set of WAV pairs and their exact labels with `python -m studio.originals --split test --method midi --out runs/midi-pairs`. Use `--method stem` for the crossfaded version. `runs/` is ignored by default.

To run another performance through the same evaluation, provide audio stems with identical starts and lengths. The optional mix includes the rest of the backing. Imported recordings are scored in the separate recordings view.

~~~sh
python -m studio.data recording Session-01 --bass bass.wav --drums drums.wav \
  --guitar guitar.wav --mix mix.wav --bpm 112
python -m studio.research --recordings data/benchmark
~~~

The separation detector needs `requirements-separation.txt`. Without it, bass falls back to the rhythm detector. Add `--separation` to the research command to benchmark it. Run `python -m experiments.guitar_separation` to repeat the guitar test that kept separation bass-only. [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) records both experiments.

## Inside the detector

- **Clock resolution** — 16 kHz mono with a 10 ms analysis hop. The underlying spectrogram uses 64 ms windows for low-frequency detail.
- **Acoustic timing** — compare local onset correlation with the clip's edge context. Cross-check the drum-heavy band against both raw and harmonic target views. Merge sustained changes with consistent direction.
- **Learned timing** — a temporal CNN predicts event score, signed displacement, and evidence. Model selection uses a separate batch of original validation compositions.
- **Hybrid timing** — use the learned event score to find candidates and sustained acoustic evidence to refine their size and direction.
- **Privacy** — the server listens only on loopback. The bundled music consists of original studies. Your uploaded audio is analyzed locally.

<p align="center"><strong>Aryan Anand</strong></p>
