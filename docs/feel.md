# Feel words

The tags stage (0.3.0) writes a second set of words to `extras["tags.feel"]`, next to the vibe tags in
`card.tags` and `extras["tags.vibe_scores"]` ([vibes.md](vibes.md)). They say how a track moves, how fast it
feels, how much energy it has and whether that energy holds steady. The code is `src/stages/feel.rs`. The words are
rules over numbers the core and sections stages already measured, so they cost nothing to compute and have no
fitted constants; the edges below are first picks that a listening check adjusts.

```json
"tags.feel": {
  "movement": {"driving": 0.74, "groovy": 0.41, "robotic": 0.22},
  "perceived_tempo": {"tag": "slow", "score": 0.83, "felt_bpm": 70.0, "half_time": true, "half_time_ratio": 2.4},
  "energy_level": {"tag": "high", "score": 0.7},
  "energy_shape": {"tag": "steady", "score": 0.8, "swing": 0.2},
  "measured": {"loud_spread_db": 6.1, "beat_accents": [0.9, 1.1, 0.8, 1.2], "snare_accents": [0.9, 1.1, 0.8, 1.2]}
}
```

The key is absent when the card has no tempo. `movement` lists every word scoring above 0, high to low; show the
ones from 0.20 up (`MIN_MOVEMENT`), like the vibe tags. The other three each give one word and a score from 0.5
(on the edge between two words) to 1.0.

## What each reads

All parts are straight ramps (0 at one value, 1 at another). A word's score is the mean of its parts times the
square root of the weakest, so a word needs every one of its signs and a part at 0 rules it out.

| Word | Parts |
| --- | --- |
| driving | pulse clarity 0.6-0.9, tempo stability 0.8-0.95, energy 0.45-0.75, BPM 105-135; cut by swing |
| stomping | low end 0.3-0.55, pulse clarity 0.6-0.9, percussiveness 0.3-0.6, little between the beats, felt tempo (half the BPM in half time) 50-125; 15% more in half time |
| bouncy | strong off-beats or a swung beat, danceability 0.5-0.8, energy 0.35-0.65, BPM 75-130 |
| groovy | pulse clarity 0.5-0.8, tempo stability 0.8-0.93, off-beat play or swing, low end 0.2-0.4 |
| robotic | tempo stability 0.93-0.99, pulse clarity 0.8-0.97, swing within half a point of 50%, confident swing read, little spread in loudness over the track (under 2-6 dB) |
| flowing | low percussiveness, no clear pulse, soft attacks, fewer than 2-5 onsets a second, tonal sound |

**Accents.** The strength of the onset envelope within two frames of each beat of the grid, averaged by position in
the bar (counted from the first beat found; the grid's downbeat is not used, since it often sits on the snare), tells
how hard each beat hits. "Between the beats" and "off-beats" are the same measure taken halfway between beats,
against the beats.

**Perceived tempo.** The BPM, halved when the track is in half time. Half time is read only in 4/4 at 110 BPM or
more, from the same accent measure over the snare band (the percussive part from 150 Hz to 4 kHz, as the rise in
dB from frame to frame): the strongest beat of the bar hits at least 1.17 times as hard as the beat opposite it and
the two between. With a backbeat on two and four the snare falls on two opposite beats, so the ratio stays near 1;
with the snare on three alone it is high, whichever beat the grid calls one. Under 90 felt BPM reads slow, from 125
fast, in between medium. A 140 BPM trap or dubstep track reads slow; the same BPM with a backbeat reads fast.

**Energy level.** The card's `energy`: under 0.40 low, from 0.62 high, medium between.

**Energy shape.** `swing` is a ramp over how far the loudness of the track's 2-second stretches spreads (10th to
90th percentile): 0 at 5 dB, 1 at 10 dB. From 0.5 the word is `swinging`, under it `steady`. It is about loudness
over the track, not rhythmic swing (that is `swung` in the vibe tags and the swing features). The section contrast
isn't used: the sections' energies are scaled to the track, so their spread is about the same for every track.

Everything is plain arithmetic over values the card already holds, in a fixed order, so the native and
WebAssembly builds give the same bytes.

## Checking it

The words are checked by ear: a page lists a track's words and its listener marks each right or wrong. Results and
the edges they moved go below.
