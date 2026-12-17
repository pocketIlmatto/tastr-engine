# Analysis engine report

Every accuracy change to Tastr's analysis engine so far, grouped by what the track card shows. Each one
lists the dataset that exposed the problem, the dataset used to check the fix, the scores before and after,
and what is still open. Written 2026-10-31; the numbers are copied from
the detailed write-ups ([bench.md](bench.md), [rhythm.md](rhythm.md), [drums.md](drums.md),
[vibes.md](vibes.md)), which have the methods, commands and everything that was tried and dropped.

"Held out" means the tracks were not used to pick the change. Higher is better on every score here except
the Brier score.

## Highlights

| Area | Score | Before | Now | Dataset |
|---|---|---|---|---|
| Key | exact key, held out | 47.6% | 60.4% | GiantSteps Key, 599 EDM previews |
| Key | exact key, held out | 46.7% | 51.5% | Beatport EDM Key, 1,122 previews |
| Tempo | BPM within 4% | 0.488 | 0.767 | GiantSteps Tempo, 43 tracks |
| Tempo | BPM within 4% | 0.829 | 0.971 | hjdb (jungle / hardcore), 35 held-out tracks |
| Bar 1 | right phase | 0.43 | 0.64 | GTZAN, 933 songs in 4/4 |
| DJ grid | beats within 20 ms | 0.352 | 0.503 | Ballroom, 698 excerpts (library API only) |
| 3/4 time | waltzes found | none | 0.86 | GTZAN, 49 songs in 3/4 |
| Drums | tom onset F | 0.013 | 0.369 | MDB Drums, real mixes (optional model) |
| Sections | boundary F within 3 s | 0.477 | 0.577 | Harmonix Set, 912 songs |
| Danceability | AUC vs listeners' "danceable" | 0.702 | 0.815 | MTG-Jamendo, 510 tracks |
| Chords | right major/minor chord, by time | 0.554 | 0.760 | GuitarSet, 40 comping takes (per beat; 0.676 per bar) |

## Key

Two steps. First, per-frame normalized chroma plus a small bonus for minor keys fixed most "minor heard as
major" errors. Then a learned 24-key model replaced the Krumhansl-Kessler template. It is trained at all 12
transpositions, so it learns how a key sounds relative to its tonic rather than which keys a dataset holds.

- **Found with:** the synthetic suite showed relative-key swaps; the first GiantSteps Key run showed the real
  top error was parallel mode, then fifths. Beatport EDM Key (no overlap with GiantSteps) scored much lower
  (MIREX 0.537), so the method was partly fitted to GiantSteps.
- **Checked on:** alternating held-out halves of GiantSteps Key and Beatport's confidence-2 labels. The
  learned model wins on all four halves, by 0.025 to 0.054 MIREX.

| Score | Before | Now |
|---|---|---|
| GiantSteps, MIREX weighted (chroma + minor prior) | 0.570 | 0.650 |
| GiantSteps, MIREX weighted (learned model, held out) | 0.650 | 0.682 |
| Beatport, MIREX weighted (learned model, held out) | 0.562 | 0.606 |

**Drum-only clips (2026-12-17):** audio that is at least 85% percussive energy gets no key (the card's
extras say `core.key_skipped: "drums only"`). Whatever chroma a drum kit leaves always picked a key before, and
often a confident one, so key confidence can't tell drums from music: on 76 drum-only recordings (60
IDMT-SMT-Drums mixes, 16 MDB Drums stems) the median key confidence was 0.12 but the 90th percentile 0.43 and the
top 0.88, against GiantSteps' median 0.23. Percussiveness splits them: 100 GiantSteps tracks run from 0.06 to
0.74 (median 0.21, 2 at 0.7 or more), the drum recordings from 0.25 to 1.0 (median 0.92). At 0.85, 55 of the 76
drum recordings lose their key and no GiantSteps track does; the gap above GiantSteps' 0.74 is margin for
drum-heavy music GiantSteps lacks (breaks, percussion-led tracks). The drum recordings it misses are mostly
synth kits with tuned toms and long kicks (IDMT WaveDrum02 and TechnoDrum, 0.25 to 0.72).

**Still open:** keys a fifth off (67 of 599 GiantSteps tracks) did not move with any profile or decision
tweak. The learned model also reads some root-heavy major progressions as their IV key (6 of 48 synthetic
tracks; 30 of 48 since the major bonus, the rest minor tracks read as their relative major). Bass-line
and chord-progression inputs were tried in November 2026 and dropped: in the fifth-off tracks the bass sits on
the predicted key's tonic, not the labeled one, so the bass agrees with the error; phrase-start chords fixed most
synthetic misses but cost 0.016 to 0.02 on the real sets. Details:
[bench.md, Key detection notes](bench.md#key-detection-notes).

## Tempo

Fast breakbeat music was usually read at 2/3 tempo (117 for 174), because the beat tracker prefers tempos
near 120. Core now re-tracks at 1.5x when the tempogram is nearly as strong there, and skips that switch when
the faster beats group in threes, which stopped 4/4 songs jumping to 1.5x.

- **Found with:** the 43 GiantSteps Tempo tracks with audio, where 1 of 16 tracks at 165 BPM or faster was
  right. GTZAN later showed the 1.5x switch firing wrongly on 101 of 999 tracks.
- **Checked on:** hjdb (235 jungle / hardcore tracks from the Beat This! release, train / val split),
  Beatport's listed BPMs (774), GiantSteps Tempo and GTZAN. The meter gate was picked on GTZAN only, so the
  other sets are held out for it.

| Set | Tracks | Before | Now |
|---|---|---|---|
| GiantSteps Tempo | 43 | 0.488 | 0.744 |
| hjdb val | 35 | 0.829 | 0.971 |
| hjdb train | 200 | 0.755 | 0.915 |
| Beatport listed BPM | 774 | 0.872 | 0.897 |
| GTZAN | 999 | 0.585 | 0.673 |

BPM within 4% (Acc1).

**Drum & bass at full tempo (2026-11-08):** drum & bass read at half tempo (86 for 174) is doubled when the
snare and clap hit evenly on every beat of the slow grid; a real 85-90 BPM backbeat hits every other beat.
Beatport drum & bass read at 160-180 went from 21 to 31 of 40, fast GiantSteps tracks from 10 to 12 of 16;
GTZAN Acc1 0.673 -> 0.676, hjdb train 0.915 -> 0.925, and Beatport's 85-92 BPM tracks that aren't drum & bass
lost 2 of 25. All 774 Beatport tracks: Acc1 0.897 -> 0.885, all from drum & bass listed at 85-89 and those two
tracks. Details: [bench.md, Tempo notes](bench.md#tempo-notes).

**Precise BPM (2026-11-12 and 2026-11-17):** the BPM is the slope of a line through the beats rather than the
median gap, which snapped to whole frames (117.45 or 123.05 for a track at 118.8), and is then checked against
the whole track's pulse: the period within 2.5% whose beat and half-beat Fourier components over the whole onset
envelope are strongest. That fixes tracks where the beat tracker dropped beats in quiet parts and the line fit
read up to 1.4 BPM low. On Modal subsets no track's Acc1 changed; on tracks already right, Beatport's mean
error went from 0.27 to 0.03 BPM (none off by more than 1 BPM, from 4) and GiantSteps' median from -0.58 to
-0.02. Most of GiantSteps' remaining "low" readings were its corrected labels, which are 1-2 BPM
off on about half of the tracks checked (121 for a 120.0 track, 127 for 126.0). Details:
[bench.md, Tempo notes](bench.md#tempo-notes).

**Still open:** drum & bass whose snare is half-time too (beat 3 of the fast bar) still reads at 87, and
2/3-tempo locks (116 for 174) are unchanged.

**Loops (2026-12-17):** a clip whose length is a power-of-two number of bars (1 to 32) at a tempo within 0.1
beat, over the whole clip, of the detected one, and whose tracked beats all sit within 0.1 beat of an even grid
(so live playing or a tempo change keeps its own beats), takes that tempo exactly, on an even beat grid; when the tracked beats
also sit within 0.15 beat of the start, bar 1 is its first sample (a clip that only has a loop's length keeps
its own beat phase). A tightly cut loop's length gives its tempo to the sample, where the detector rounds: on nine
synthetic loops (drums, hats, a tuned 808, chords, full loops; 1 to 8 bars) every tempo came out exact, where
before a one-bar loop at 124 read 121.85, a two-bar break at 92 read 184 (its few beats kept it out of the
octave fold) and bar 1 sat on beat 3 of three drum loops. The 0.1-beat test allows 2.5% on one bar but only
0.16% on 16, so a longer clip that happens to be close to whole bars (a 30 s preview, a moment) moves by less
than the detector's own error and no benchmark's 4% window changes. Drum and bass read at half tempo stays at
half tempo (87 for 174): the length can't tell the octave.

## Confidence

The card used to show raw evidence scores ("94% conf") that could be high on a wrong answer. It now shows
"N% likely right": each raw score maps to the share of benchmark tracks with that score that were right.

- **Checked on:** BPM from 1,052 tracks (Beatport listed BPM, GiantSteps Tempo, hjdb); key from 1,721
  out-of-fold rows (GiantSteps Key, Beatport EDM Key).

| Held-out Brier (lower is better) | Raw score | One flat rate | Calibrated |
|---|---|---|---|
| BPM | 0.284 | 0.109 | 0.095 |
| Key | 0.280 | 0.249 | 0.224 |

**Still open:** the raw BPM score bunches between 0.41 and 0.47, so it mostly separates the bottom fifth
(about 60% right) from the rest (about 94%). Details: [bench.md, Confidence calibration](bench.md#confidence-calibration).

## Bar 1 (downbeats)

On four-on-the-floor music every beat has the same kick, so the old picker often put bar 1 half a bar late
and shifted the groove by 8 steps. Bar 1 is now picked from five equally weighted cues: kick, backbeat,
timbre / chord change, bass change and bar-to-bar change, with near-silence masked out.

- **Checked on:** GTZAN (933 songs in 4/4) from the Beat This! release, using the labeled beats so only the
  bar-1 choice is scored. A weight grid search overfit (0.66 on its tuning tracks, 0.57 on the next 300), so
  equal weights shipped.

| GTZAN | Before | Now |
|---|---|---|
| Bar 1 right | 0.43 | 0.64 |
| Half a bar off | 0.30 | 0.17 |
| Disco, bar 1 right | 0.28 | 0.65 |

**Still open:** loops whose bars are identical carry no bar-level information. GTZAN clips are 30 s, so
nothing measures full tracks from their start. Details: [rhythm.md](rhythm.md).

## DJ beat grid

The library API (`dj.rs`, for other programs such as DJ tools) adds a beat grid: tempo and first beat to a
fraction of a millisecond, and an anchor where the tempo really changes. The tracker's beats ran 18-22 ms
early (its onset windows peak before the attack); the grid moves each beat onto its attack and fits a line.

Since core 0.8.0 a steady track keeps one beat phase: the tracker could drift onto the off-beat for minutes of
a studio track and back, and the grid followed with extra anchors. Core now lays one even grid when nearly
every beat sits on one phase or half a beat from it, and the grid keeps one line over it. This changes cards'
beats too. `GridMode::Constant` forces one tempo and phase for any track (like a DJ program's normal mode).

- **Found with:** the synthetic suite and Ballroom at 20 and 10 ms windows (new bench columns).
- **Checked on:** all 698 Ballroom excerpts on Modal; synthetic click tracks in five formats for decoder
  offsets; five full-length tracks against an independent constant grid for the phase.

| Score | Tracker | Grid (core 0.7.0) | Grid (core 0.8.0) |
|---|---|---|---|
| Synthetic, beats within 10 ms | 0.005 | 0.929 | 0.992 |
| Ballroom (698), beats within 20 ms | 0.352 | 0.481 | 0.503 |
| Ballroom (698), beats within 10 ms | 0.141 | 0.349 | 0.366 |
| Ballroom (698), mean offset | -17.5 ms | -1.3 ms | -1.1 ms |
| Ballroom (698), one anchor | | 633 | 678 |
| Studio tracks, half-beat flips | | 3 of 3 | 0 of 3 |

**Still open:** half/double tempo reads give a grid at that tempo; music with the bass on the off-beat (rumba)
can get its grid put there; no full-length tracks with beat labels yet.
Details: [bench.md, DJ beat grid](bench.md#dj-beat-grid).

## 3/4 time

Core guesses whether the beats group in 3s or 4s from six cues (timbre and bass repeating every 3 vs 4
beats, kick and snare patterns, change cues). A 3/4 track gets 3-beat bars, a 12-step groove, and 3/4 MIDI
and Strudel. It can be overruled per track.

- **Checked on:** meter labels in the Beat This! annotations for GTZAN (49 in 3/4, 925 in 4/4). The cues
  were tuned on GTZAN, so these are not held-out numbers.

| GTZAN | Labeled beats | Core's own beats |
|---|---|---|
| 3/4 songs found | 0.86 | 0.67 |
| 4/4 songs called 3/4 | 2% | 3.7% (12% before the tempo fix above) |

**Still open:** no held-out check yet; 6/8 and songs that change meter are out of scope. Details:
[rhythm.md, Meter](rhythm.md#meter-34-or-44-2026-10-30).

## Drum lanes

The original three-band split became a semi-adaptive NMF with leak removal and per-hit sorting into seven
lanes (kick, snare, clap, hat, open hat, tom, perc). Real-kit benchmarks then showed real toms were almost
never found, so an optional pretrained model ([ADTOF](https://github.com/MZehren/ADTOF)) can supply the
kick, snare, hat and tom lanes and add a cymbal lane, and its hi-hats are split into closed and open by the built-in
ringing test (open hat F 0.21 -> 0.41 on MDB mixes, better on every suite with open-hat labels; see
[drums.md, Open hats](drums.md#pretrained-drum-model-adtof)). Clap and perc stay built in. ADTOF's weights
are non-commercial (CC BY-NC-SA 4.0), so they download on first use and are not in this repo.

- **Found with:** IDMT-SMT-Drums for snare / hat bleed; MDB Drums (real mixes) and grooves built from
  StemGMD single hits for toms and perc.
- **Checked on:** StemGMD kits split 5 to tune and 5 to test, MDB held out, IDMT as a guardrail. None of these
  sets is in ADTOF's training data.

| Onset F | Before | Now |
|---|---|---|
| IDMT snare (built-in rewrite) | 0.48 | 0.94 |
| IDMT kick (built-in rewrite, then model) | 0.74 | 0.977 |
| MDB mixes, tom (model, weak toms dropped) | 0.013 | 0.527 |
| MDB mixes, snare (model, confidence rule) | 0.506 | 0.682 |
| StemGMD test kits, snare (same) | 0.463 | 0.893 |
| StemGMD test kits, tom (same) | 0.002 | 0.865 |
| MDB mixes, either hat (model) | 0.649 | 0.848 |
| MDB mixes, open hat (model's hi-hats split) | 0.236 | 0.405 |
| MDB mixes, cymbal (model, new lane) | none | 0.832 |

**Snare source, picked 2026-11-08:** ADTOF's snare alone is much better on MDB and StemGMD (0.74, 0.83) but
worse on IDMT's sampled and techno kits (0.87 vs 0.94, false snares on hi-hats). Keeping a model snare when
its confidence is 0.7 or more, or when the built-in snare also fires within 50 ms, is what the snare lane
uses with the model. Through the shipped lanes it scores MDB mixes 0.68 (built-in 0.51), MDB stems 0.78
(0.60), StemGMD test kits 0.89 (0.46) and IDMT 0.93 (0.94).

**False toms, 2026-11-08:** the model's toms were imprecise on real kits (precision 0.25 on MDB mixes), with
most false toms on snares the model called toms. Dropping model toms under confidence 0.675 lifts MDB tom F
to 0.53 (mixes) and 0.47 (stems), keeps StemGMD at 0.87, and cuts false toms on tom-less kits (IDMT) from
0.017 to 0.004 per labeled hit. Vetoing toms near a model snare helped far less.

**Still open:** MDB has only 90 toms, so tom scores there are noisy. Clap has only a synthetic check, and real perc (tambourine, side stick) scores near zero. Details:
[drums.md](drums.md).

## Sections

Sections were too long (one per 28 s) and snapped to 4-bar phrases, but only 51% of labeled boundaries fall
on a 4-bar phrase. The stage now asks for one section per 18 s and snaps to 2 bars.

- **Found with:** the Harmonix annotations alone: sections are 20.5 s at the median, and 28 s caps the best
  possible F at 0.79.
- **Checked on:** all 912 Harmonix songs, from its mel spectrograms, split at random into tune and check
  halves. Scores are the check half.

| Harmonix, check half | Before | Now |
|---|---|---|
| Boundary F within 3 s | 0.477 | 0.577 |
| Boundary F within 0.5 s | 0.302 | 0.381 |
| Sections per song vs labels | 3.1 too few | 0.09 too many |

**Still open:** only 4 of 912 songs now score 0 (an earlier count of 55 most likely came from the old setting). Most are slow songs where a
boundary lands about one bar off, outside the 3 s window. Harmonix is mostly pop, and no public dance-music set with drop labels and audio turned up. Details:
[bench.md, Sections](bench.md#sections).

## Cue points

New in engine 0.6.0: up to 16 suggested DJ cue points per track, each on a downbeat: the start (bar 1 after any
silence), every section start, the drop (biggest energy rise after a low stretch), the mix-out point (where
the energy falls into the outro) and phrase starts where the energy changes. They are in the DJ API and the
card's extras; the app doesn't show them yet.

| Within one bar | Share |
|---|---|
| Harmonix section starts with a cue (60 tracks) | 0.501 |
| Cues near a Harmonix section start | 0.500 |
| Rekordbox cues with a suggested cue (28 tracks from the owner's library) | 0.523 |

**Still open:** the cues can only be as good as the sections (boundary F 0.55 to 0.58 at 3 s) and the
downbeats (bar 1 right on about two thirds of songs); there is no trusted set of hand-placed DJ cues yet.
Details: [bench.md, Cue points](bench.md#cue-points).

## Danceability, energy and vibe tags

These were hand-picked weights. Danceability was refit to 0.75 percussiveness plus 0.25 tempo fit (a bell
around 135 BPM), dropping pulse clarity. Energy was checked and its hand-picked weights kept, because refits
on the two datasets pulled in opposite directions.

- **Checked on:** MTG-Jamendo listener labels (fit on 70% of 2,466 tracks, confirmed on 3,069 including
  about 600 the fit never saw) and DEAM listener arousal / valence (1,802 clips). AUC: 0.5 is chance.

| Score | Before | Now |
|---|---|---|
| Danceability vs "danceable", AUC | 0.702 | 0.815 |
| Danceability vs "party", AUC | 0.679 | 0.802 |
| "danceable" tag vs "danceable", AUC | 0.508 | 0.741 |
| Energy vs "aggressive", AUC | 0.848 | kept |
| Energy vs DEAM arousal, Spearman | 0.665 | kept |

**Still open:** "driving" and "hypnotic" are at chance, and "atmospheric" shows on most tracks (its cut-off
is too low). Descriptive tags (bass-heavy, percussive, swung) have no public labels. Details: [vibes.md](vibes.md).

## Frequency bands and sound character

Core 0.9.0 adds eleven descriptive scores to the card's features, each 0 to 1: five frequency bands (`band_sub`,
`band_bass`, `band_lowmid`, `band_mid`, `band_high`), `tonality`, `noise`, `complexity`, `attack`,
`pitch_stability` and `temporal_centroid`. The formulas are in
[audio-terms.md](audio-terms.md#5-frequency-scales-that-match-hearing). They reuse the core stage's signals, so a
card takes about 1% longer.

- **Checked on:** synthetic signals in the unit tests (sine, chord, white noise, click train, kicks under a
  held chord, swells, glide, vibrato, fade-in, fast-changing chords), which land where the definitions say:
  white noise has noise 0.92 and tonality 0, a sine the reverse; clicks have attack 1, kicks under a chord 0.77,
  swells and fades 0; a held note has pitch stability 1, vibrato 0.18 and a glide 0.07; a linear fade-in has
  temporal centroid 0.75.
- **Rescaled after a first look at real music** (about 60 tracks, mostly dance music, some sung folk songs).
  The first scales piled up:
  - the bands were the band's share of the power in dB over 40 dB, so every band that carries much of the
    power sat near 1 (the middle half of tracks within about 0.1). They now compare the band's power with the
    rest of the spectrum against a fixed reference level per band, with 15 dB either side spanning 0 to 1. The
    references sit a few dB under this set's medians in the sub and bass bands and the top octaves and a little
    over in the mids, to suit mixed genres rather than dance music.
  - complexity was divided by 0.08, but real music sits at 0.001-0.009, so it all read under 0.11. It is now
    divided by 0.0068, putting this set's median near 0.3 and its 95th percentile near 0.9.
  - noise put most music around 0.6-0.8. Squaring the same 60 dB scale moves the median to about 0.45 and
    keeps white noise near 1 and a sine near 0.
  - attack read 0 on several loud dance tracks with plain kick drums, because the whole mix rose by under 2 dB
    at each onset. It now measures the rise on the percussive part and averages per-onset scores instead of
    taking the median rise time.
- **No listener labels yet.** The constants (band references, the 20 dB peak test, the 60 dB flatness span,
  0.0068 for complexity, 1 and 12 hops for attack, 10 cents for pitch) are chosen, not fitted.

**Still open:** re-measure the spread on the same tracks and on a mixed-genre catalogue (GTZAN or
MTG-Jamendo). A guitar strum is as sharp in the percussive part as a drum hit, so attack may read high on
strummed acoustic music. Pitch stability follows the strongest peak, so in a full mix it also drops when the
loudest instrument changes, not only when a note bends.

## Mix: reference tilt

The mix stage reads each region's level (`balance_db`) against a straight reference line through the third-octave
spectrum, and notes a region 2 dB or more off it. The line's slope was a provisional -1.5 dB per octave. Mix 0.2.1
sets it to **-1.7**, the median measured tilt (`tilt_db_per_octave`, the same fit from 63 Hz to 10 kHz) of a
library of finished masters, rounded to 0.1 because the spread is wide.

- **Measured on:** 430 tracks from one person's library of released singles (FLAC, AAC, a few MP3s), every file
  in it; all 430 gave a card. Mostly dance and electronic (house, melodic techno, afro house, drum & bass,
  garage), some pop, indie and hip hop, and some artists appear many times, so this is a reference for
  dance-leaning commercial masters rather than for all music. No audio or file names leave the machine; only the
  numbers below.

| Tilt, dB per octave | n | p10 | 25% | median | 75% | p90 |
|---|---|---|---|---|---|---|
| All tracks | 430 | -2.71 | -2.14 | -1.72 | -1.33 | -0.98 |

By genre tag the medians run from about -0.9 (tagged electronic beat tape, 9 tracks) and -1.4 (dance, grime) to
-2.1 (house), -2.4 (indie pop) and -2.8 (indie, 11 tracks): darker for band and singer-songwriter mixes,
brighter for club and bass music.

**Regions against the reference** (`balance_db`, dB; and how many tracks get a "heavy" or "light" note at 2 dB):

| Region | reference | p10 | 25% | median | 75% | p90 | heavy | light |
|---|---|---|---|---|---|---|---|---|
| low | -1.5 | -4.52 | -3.04 | -1.38 | 0.39 | 1.70 | 7% | 40% |
| low | **-1.7** | -5.25 | -3.77 | -2.11 | -0.34 | 0.97 | 5% | 52% |
| low_mid | -1.5 | -1.22 | -0.38 | 0.49 | 1.44 | 2.60 | 17% | 4% |
| low_mid | **-1.7** | -1.38 | -0.55 | 0.32 | 1.27 | 2.44 | 14% | 5% |
| high_mid | -1.5 | -3.61 | -2.12 | -0.94 | 0.25 | 1.24 | 5% | 27% |
| high_mid | **-1.7** | -3.24 | -1.75 | -0.57 | 0.61 | 1.61 | 8% | 23% |
| high | -1.5 | -7.64 | -4.72 | -2.29 | -0.66 | 0.94 | 5% | 55% |
| high | **-1.7** | -6.91 | -3.99 | -1.56 | 0.08 | 1.67 | 7% | 45% |

With either reference, 86-87% of the tracks get at least one balance note.

- **Thresholds unchanged.** The low and high regions spread about twice as wide as the mids (middle half 3.4 and
  4.1 dB against 1.8 and 2.4), but their medians sit below zero, so a wider threshold per region would only hide
  notes on one side. The skew comes from the regions, not the slope: `low` also averages the bands under 63 Hz
  and `high` the bands over 10 kHz, which most masters roll off and which the tilt fit leaves out. Counting only
  the bands inside the fit range, the region medians are -0.0 (low), 0.3 (low_mid), -0.6 (high_mid) and 0.3
  (high).

**Still open:** "Light in the bass" (52%) and "Dark top" (45%) fire on about half of finished masters. Either
the end regions should be measured inside the fit range, or each region should be read against this library's
median instead of the straight line; then the threshold per region can be set from the spread (for example, the
outer 10% on each side). Re-measure on a mixed-genre catalogue too.

## Chords

Suggestions 0.6.0 replaces the per-bar chord templates (mean chroma of the bar against 24 major and minor triads)
with ChordMini's chord model (MIT, 2.3 M parameters), decoded onto half beats of the card's beat grid with Viterbi
and a cost of 5 (summed log probability) per change. The per-bar chords, the progression and the Roman numerals
are the model's chords reduced to a major, minor or diminished triad per bar; the full chords, with 7ths and
sus, are the new `beat_chords`.

| Chords (duration-weighted, mir_eval) | major/minor | with 7ths | segmentation |
|---|---|---|---|
| templates, one per bar (0.5.0) | 0.554 | 0.447 | 0.679 |
| model, one per bar (0.6.0 `bar_chords`) | 0.676 | 0.483 | 0.659 |
| model, per half beat (0.6.0 `beat_chords`) | 0.760 | 0.695 | 0.823 |

- **Dataset:** 40 of GuitarSet's 180 comping takes (every 4th by name, so all players and the five styles; solo
  acoustic guitar, CC BY 4.0), scored against the chords the players actually played. GuitarSet is not in the
  model's training data as its authors describe it. The model has never seen Tastr's own tracks either: dance
  music with few chord changes may score differently, and no dance-music set with chord labels and audio exists.
- **Resolution alone doesn't help templates.** The same template matcher run per beat scored 0.582 against 0.628
  per bar (our Python copy of it, on the same takes): one beat of chroma is too little to tell a chord from its
  neighbours. It took the model to make per-beat chords better than per-bar ones.
- **Decoding:** per half beat with a change cost of 5 scored best of cells per beat or half beat and costs 0, 1,
  3 and 5 (0.70 to 0.74 major/minor in that sweep); smoothing the raw frames instead of decoding on the grid did
  about as well, but the beat grid is what the card needs. Averaging half-overlapping windows instead of
  side-by-side ones adds 1.6 points and doubles the model's time.
- **Synthetic check:** on 30 made-up tracks with chords per bar, per half bar or per beat (7ths, sus, dim), per-bar
  chords score 0.72 because most tracks change faster than once a bar; the per-beat chords score 0.96.
- **Speed and size:** about 0.6 s per minute of audio natively (a 3.9-minute track went from 5.6 s to 8.0 s), 10.1
  to 13.0 s in WebAssembly under Node; the WebAssembly file grows from 2.6 MB to 7.3 MB. Half-float weights give
  the same chords as full floats; the Rust forward pass matches the reference PyTorch model within 0.0007 in
  every frame's probabilities, with the same top chord in every frame tested.

**Still open:** a chord bench in the app, on Modal, so later changes are scored the same way; chords
labelled in Tastr's own library as a second test set; key detection could use the chord track (the template chords didn't help
in November, [bench.md](bench.md)).

## Catalog lookups

Not an engine change, but a second opinion on it: with lookups turned on, the card shows the BPM and key
that FreqBlog, GetSongBPM or AcousticBrainz list for a track, marked as matching, half or double tempo, a
related key, or different. They never replace Tastr's own numbers. AcousticBrainz uses a local index of its
2022 public-domain dump (7.56 million recordings), whose coverage of recent electronic releases is thin.
Details: lookup.md (in the Tastr app's docs).

## Datasets

None of these are in the repo. Non-commercial sets contribute only fitted numbers and scores.

| Dataset | Used for | Tracks | License |
|---|---|---|---|
| [GiantSteps Key](https://github.com/GiantSteps/giantsteps-key-dataset) (+ GiantSteps+ audio) | key: discovery, training, held-out halves | 599 | CC BY-SA |
| [GiantSteps Tempo](https://github.com/GiantSteps/giantsteps-tempo-dataset) | tempo (only 43 have audio) | 43 | CC BY-SA |
| [Beatport EDM Key](https://zenodo.org/records/1101082) | key held-out check, then training; listed BPMs for tempo | 1,275 / 774 | CC BY-SA 4.0 |
| [Beat This!](https://zenodo.org/records/13922116) GTZAN | bar 1, 3/4 meter, tempo meter gate | 933 to 999 | CC BY 4.0 |
| [Beat This!](https://zenodo.org/records/13922116) hjdb | fast breakbeat tempo, BPM calibration | 235 | CC BY 4.0 |
| [Harmonix Set](https://github.com/urinieto/harmonixset) (mel spectrograms) | section length and phrase snap | 912 | MIT (annotations) |
| [IDMT-SMT-Drums](https://zenodo.org/records/7544164) | kick, snare, hat; guardrail for drum changes | 95 loops | CC BY-NC-ND |
| [MDB Drums](https://github.com/CarlSouthall/MDBDrums) | toms, perc, open hats on real mixes | 23 songs | CC BY-NC-SA |
| [StemGMD](https://zenodo.org/records/7882857) single hits | grooves on 10 acoustic kits, tom tuning | 100 grooves | CC BY 4.0 |
| [MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset) moods + yes/no labels | danceability refit, energy and tag checks | 3,069 | CC BY-NC-SA |
| [DEAM](https://cvml.unige.ch/databases/DEAM/) | energy vs arousal, tags vs valence | 1,802 | CC BY-NC |
| AcousticBrainz dump | catalog lookup index | 7.56 M | CC0 |
| Synthetic suite (`tastr bench synth`) | smoke tests; key model training profiles | 12 + 48 | this repo |

Most benchmarks are two-minute EDM previews or 30 to 60 s clips, so full-length tracks are not measured
directly.

