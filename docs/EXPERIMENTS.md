# Experiments

## Separation for bass, then for guitar

### 1. Bass: separate first, then measure timing

**Idea.** Onset correlation on the full mix is weak because guitar, keys and drums all add onsets. A pretrained separator (Open-Unmix `umxhq`) can estimate the bass and drum stems first, so the correlation only compares the two instruments that matter.

**Test.** `python -m studio.research --separation --out runs/separation`. The threshold was fitted on validation bass clips only (threshold 0.18, evidence 0.08, validation F1 0.894, no control false alarms). Then 90 held-out bass clips were scored. These are original MIDI renders of 10 test compositions.

| Bass, MIDI renders | F1 | Precision | Recall | Control false alarms / min | Offset MAE |
| --- | --- | --- | --- | --- | --- |
| **Separation** | **0.899** | 0.91 | 0.887 | **0.0** | 11.7 ms |
| Rhythm detector (bass rows) | 0.818 | 0.98 | 0.70 | 0.0 | 8.3 ms |

On the reference pair, the edit is +75 ms between 3.40 and 9.30 s. Separation reports **3.06–9.56 s, +80 ms late**. The rhythm detector reported 4.00–8.91 s, +83.4 ms. The unedited control returns no passages.

**Result.** Separation finds more edits than the rhythm detector without adding false alarms.

### 2. Guitar: the same idea fails

**Idea.** If separation helps bass this much, it should help guitar too.

**Problem.** Open-Unmix has no guitar source. The closest estimate is `other`, which carries guitar *and* keys.

**Test.** `python -m experiments.guitar_separation`. The threshold was fitted on validation guitar clips. Then all four detectors were scored on the same 180 held-out guitar clips, covering MIDI renders and stem edits.

| Guitar, 180 clips | F1 | Control false alarms / min | Offset MAE | Wrong direction | Time / clip |
| --- | --- | --- | --- | --- | --- |
| Separation (`other`) | 0.679 | 0.0 | **119.7 ms** | **54** | 0.28 s |
| Hybrid detector | 0.575 | 0.5 | 49.4 ms | 7 | — |
| Timing CNN | 0.739 | 8.0 | 45.1 ms | 8 | 0.01 s |
| Rhythm detector | 0.138 | 0.0 | 89.9 ms | 4 | 0.02 s |

**Why it failed.** Separation still *found* passages. But it called the direction wrong in 54 of roughly 112 matched edits, which is close to a coin flip. Its mean offset error of 120 ms is larger than the 40–110 ms edits it was meant to measure. The likely cause is the keys. They are never shifted, so inside the `other` estimate they keep pulling the measured onsets back toward the drums. The studio's main output is the sign of the offset, early or late, so a detector that gets that wrong half the time cannot ship. A high F1 alone is not enough.

### 3. Decision

- **Bass:** separation is the default. It falls back to the rhythm detector when `requirements-separation.txt` is not installed.
- **Guitar:** separation is turned off. The hybrid detector is the default. It is the best balance between finding edits (recall 0.78) and keeping direction and size trustworthy. The CNN has more recall, but it adds 8 false alarms per minute on unedited clips.
- A guitar-specific separator, or a separator that splits guitar from keys, is the condition for revisiting this.
