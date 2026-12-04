//! Chord recognition with ChordMini's ChordNet model (the "2E1D" checkpoint: two encoders, one decoder), MIT
//! licensed, from github.com/ptnghia-j/ChordMini (NOTICE). The weights are stored as half floats in
//! `models/chordmini.bin`; the forward pass is written here from the model's description, in plain f32
//! arithmetic with a fixed order of operations, so the native and WebAssembly builds give the same chords.
//!
//! The model reads log-magnitude CQT frames (22,050 Hz, hop 2048, 144 bins at 24 per octave from C1) in windows
//! of 108 frames and gives one of 170 classes per frame: 12 roots times 14 qualities, plus "unknown" (X) and
//! "no chord" (N). [`frame_probs`] runs it over a track with half-overlapping windows; [`decode`] turns the frame
//! probabilities into chords on a grid of cells (beats or half beats) with Viterbi and a cost per chord change.

use std::sync::OnceLock;

use crate::cqt;
use crate::features::Matrix;

static BLOB: &[u8] = include_bytes!("models/chordmini.bin");

/// The model's sample rate, hop and window (frames).
pub const SR: f64 = 22050.0;
pub const HOP: usize = 2048;
const BINS: usize = 144;
const BPO: usize = 24;
const SEQ: usize = 108;
pub const CLASSES: usize = 170;
/// Class 168 is "unknown chord" (X), 169 is "no chord" (N).
pub const UNKNOWN: usize = 168;
pub const NO_CHORD: usize = 169;
/// The 14 qualities in the model's class order (class = root * 14 + quality).
pub const QUALITIES: [&str; 14] =
    ["min", "maj", "dim", "aug", "min6", "maj6", "min7", "minmaj7", "maj7", "7", "dim7", "hdim7", "sus2", "sus4"];
/// How each quality is written after the root in a chord name.
const SUFFIX: [&str; 14] =
    ["m", "", "dim", "aug", "m6", "6", "m7", "m(maj7)", "maj7", "7", "dim7", "m7b5", "sus2", "sus4"];

/// Seconds per model frame.
pub fn frame_seconds() -> f64 {
    HOP as f64 / SR
}

/// The root (0 = C) and quality index of a chord class, or None for X and N.
pub fn class_parts(class: usize) -> Option<(i64, usize)> {
    if class >= UNKNOWN {
        return None;
    }
    Some(((class / 14) as i64, class % 14))
}

/// The chord's name with our note spelling ("Am7", "F#sus4", "C"), or None for X and N.
pub fn class_name(class: usize) -> Option<String> {
    class_parts(class).map(|(root, q)| format!("{}{}", crate::music::note_name(root), SUFFIX[q]))
}

/// The triad family of a quality: "maj", "min" or "dim", for the per-bar chords and Roman numerals.
pub fn family(quality: usize) -> &'static str {
    match QUALITIES[quality] {
        "min" | "min6" | "min7" | "minmaj7" => "min",
        "dim" | "dim7" | "hdim7" => "dim",
        _ => "maj",
    }
}

// ------------------------------------------------------------------------------------------------ weights

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // subnormal: normalise
            let mut e = 127 - 15 + 1;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((f & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

struct Blob {
    tensors: Vec<(String, Vec<usize>, Vec<f32>)>,
}

impl Blob {
    fn parse(b: &[u8]) -> Blob {
        assert!(&b[..4] == b"CMN1", "chordmini.bin: bad header");
        let mut at = 4;
        let mut u = |n: usize| {
            let s = &b[at..at + n];
            at += n;
            s
        };
        let count = u32::from_le_bytes(u(4).try_into().unwrap()) as usize;
        let mut tensors = Vec::with_capacity(count);
        for _ in 0..count {
            let len = u16::from_le_bytes(u(2).try_into().unwrap()) as usize;
            let name = String::from_utf8(u(len).to_vec()).unwrap();
            let ndim = u(1)[0] as usize;
            let shape: Vec<usize> = (0..ndim).map(|_| u32::from_le_bytes(u(4).try_into().unwrap()) as usize).collect();
            let n: usize = shape.iter().product();
            let data = u(2 * n).as_chunks::<2>().0.iter().map(|c| f16_to_f32(u16::from_le_bytes(*c))).collect();
            tensors.push((name, shape, data));
        }
        Blob { tensors }
    }

    fn get(&self, name: &str) -> &[f32] {
        &self.tensors.iter().find(|t| t.0 == name).unwrap_or_else(|| panic!("chordmini.bin: no {name}")).2
    }

    fn scalar(&self, name: &str) -> f32 {
        self.get(name)[0]
    }

    fn linear(&self, prefix: &str) -> Linear {
        let (_, shape, w) = self.tensors.iter().find(|t| t.0 == format!("{prefix}.weight")).unwrap();
        Linear { w: w.clone(), b: self.get(&format!("{prefix}.bias")).to_vec(), n_in: shape[1], n_out: shape[0] }
    }

    fn norm(&self, prefix: &str) -> Norm {
        Norm { g: self.get(&format!("{prefix}.weight")).to_vec(), b: self.get(&format!("{prefix}.bias")).to_vec() }
    }

    fn attn(&self, prefix: &str, heads: usize) -> Attn {
        let w = self.get(&format!("{prefix}.in_proj_weight"));
        let b = self.get(&format!("{prefix}.in_proj_bias"));
        let d = b.len() / 3;
        let part = |i: usize| Linear {
            w: w[i * d * d..(i + 1) * d * d].to_vec(),
            b: b[i * d..(i + 1) * d].to_vec(),
            n_in: d,
            n_out: d,
        };
        Attn { q: part(0), k: part(1), v: part(2), out: self.linear(&format!("{prefix}.out_proj")), heads }
    }

    fn ff(&self, prefix: &str) -> FeedForward {
        FeedForward {
            l1: self.linear(&format!("{prefix}.linear1")),
            n1: self.norm(&format!("{prefix}.norm")),
            l2: self.linear(&format!("{prefix}.linear2")),
            alpha: self.scalar(&format!("{prefix}.alpha")),
            n2: self.norm(&format!("{prefix}.norm_layer")),
        }
    }
}

// ------------------------------------------------------------------------------------------------ layers

/// A dot product with eight running sums combined in a fixed order: fast, and the same on every target.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0.0f32; 8];
    let chunks = a.len() / 8;
    for c in 0..chunks {
        let (x, y) = (&a[c * 8..c * 8 + 8], &b[c * 8..c * 8 + 8]);
        for i in 0..8 {
            s[i] += x[i] * y[i];
        }
    }
    let mut tail = 0.0f32;
    for i in chunks * 8..a.len() {
        tail += a[i] * b[i];
    }
    ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7])) + tail
}

struct Linear {
    w: Vec<f32>, // n_out x n_in
    b: Vec<f32>,
    n_in: usize,
    n_out: usize,
}

impl Linear {
    /// x: rows x n_in -> rows x n_out.
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let rows = x.len() / self.n_in;
        let mut out = Vec::with_capacity(rows * self.n_out);
        for r in 0..rows {
            let xr = &x[r * self.n_in..(r + 1) * self.n_in];
            for o in 0..self.n_out {
                out.push(dot(xr, &self.w[o * self.n_in..(o + 1) * self.n_in]) + self.b[o]);
            }
        }
        out
    }
}

/// torch.nn.LayerNorm (eps 1e-5) over the last axis.
struct Norm {
    g: Vec<f32>,
    b: Vec<f32>,
}

impl Norm {
    fn apply(&self, x: &mut [f32]) {
        let d = self.g.len();
        for row in x.chunks_exact_mut(d) {
            let mean = row.iter().sum::<f32>() / d as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let inv = 1.0 / libm::sqrtf(var + 1e-5);
            for (i, v) in row.iter_mut().enumerate() {
                *v = (*v - mean) * inv * self.g[i] + self.b[i];
            }
        }
    }
}

/// torch.nn.MultiheadAttention (batch first, no mask).
struct Attn {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    heads: usize,
}

impl Attn {
    /// Queries from `xq`, keys and values from `xkv`, both cut into `seqs` sequences of `lq` and `lk` rows.
    fn apply(&self, xq: &[f32], xkv: &[f32], seqs: usize, lq: usize, lk: usize) -> Vec<f32> {
        let d = self.q.n_out;
        let dh = d / self.heads;
        let scale = 1.0 / libm::sqrtf(dh as f32);
        let q = self.q.apply(xq);
        let k = self.k.apply(xkv);
        let v = self.v.apply(xkv);
        let mut ctx = vec![0.0f32; seqs * lq * d];
        let mut w = vec![0.0f32; lk];
        for s in 0..seqs {
            for h in 0..self.heads {
                for i in 0..lq {
                    let qi = &q[(s * lq + i) * d + h * dh..(s * lq + i) * d + (h + 1) * dh];
                    let mut max = f32::NEG_INFINITY;
                    for (j, wj) in w.iter_mut().enumerate() {
                        let kj = &k[(s * lk + j) * d + h * dh..(s * lk + j) * d + (h + 1) * dh];
                        *wj = dot(qi, kj) * scale;
                        max = max.max(*wj);
                    }
                    let mut sum = 0.0f32;
                    for wj in w.iter_mut() {
                        *wj = libm::expf(*wj - max);
                        sum += *wj;
                    }
                    let c = &mut ctx[(s * lq + i) * d + h * dh..(s * lq + i) * d + (h + 1) * dh];
                    for (j, wj) in w.iter().enumerate() {
                        let p = wj / sum;
                        let vj = &v[(s * lk + j) * d + h * dh..(s * lk + j) * d + (h + 1) * dh];
                        for (cv, vv) in c.iter_mut().zip(vj) {
                            *cv += p * vv;
                        }
                    }
                }
            }
        }
        self.out.apply(&ctx)
    }
}

/// Linear, layer norm, ReLU, linear; added back with a learned scale (ReZero), then layer norm.
struct FeedForward {
    l1: Linear,
    n1: Norm,
    l2: Linear,
    alpha: f32,
    n2: Norm,
}

impl FeedForward {
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut h = self.l1.apply(x);
        self.n1.apply(&mut h);
        for v in h.iter_mut() {
            *v = v.max(0.0);
        }
        let y = self.l2.apply(&h);
        let mut out: Vec<f32> = x.iter().zip(&y).map(|(a, b)| a + self.alpha * b).collect();
        self.n2.apply(&mut out);
        out
    }
}

/// The model's sinusoidal position code: angle p / 10000^(2i/n) for every column i, sine on even columns and
/// cosine on odd ones, times `scale`.
fn position_code(n_pos: usize, n: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(n_pos * n);
    for p in 0..n_pos {
        for i in 0..n {
            let a = p as f64 / libm::pow(10000.0, 2.0 * i as f64 / n as f64);
            let v = if i % 2 == 0 { libm::sin(a) } else { libm::cos(a) };
            out.push(v as f32 * scale);
        }
    }
    out
}

struct Encoder {
    attn: Vec<Attn>,
    ff: Vec<FeedForward>,
    alphas: Vec<f32>,
    fc: Linear,
    norm: Norm,
}

impl Encoder {
    fn load(b: &Blob, prefix: &str, layers: usize, heads: usize) -> Encoder {
        Encoder {
            attn: (0..layers).map(|i| b.attn(&format!("{prefix}.attn_layer.{i}"), heads)).collect(),
            ff: (0..layers).map(|i| b.ff(&format!("{prefix}.ff_layer.{i}"))).collect(),
            alphas: (0..layers).map(|i| b.scalar(&format!("{prefix}.attn_alphas.{i}"))).collect(),
            fc: b.linear(&format!("{prefix}.fc")),
            norm: b.norm(&format!("{prefix}.norm_layer")),
        }
    }

    /// Self-attention layers over `seqs` sequences of `len` tokens, then the output linear and layer norm.
    fn apply(&self, mut x: Vec<f32>, seqs: usize, len: usize) -> Vec<f32> {
        for ((attn, ff), a) in self.attn.iter().zip(&self.ff).zip(&self.alphas) {
            let o = attn.apply(&x, &x, seqs, len, len);
            let sum: Vec<f32> = x.iter().zip(&o).map(|(x, o)| x + a * o).collect();
            x = ff.apply(&sum);
        }
        let mut y = self.fc.apply(&x);
        self.norm.apply(&mut y);
        y
    }
}

struct Decoder {
    attn1: Vec<Attn>,
    attn2: Vec<Attn>,
    a1: Vec<f32>,
    a2: Vec<f32>,
    ff: Vec<FeedForward>,
    norm: Norm,
}

pub struct Model {
    enc_f: Encoder,
    enc_t: Encoder,
    dec: Decoder,
    fc: Linear,
    mean: f32,
    std: f32,
    pe_f: Vec<f32>,
    pe_t: Vec<f32>,
    pe_d: Vec<f32>,
}

/// Groups the frequency encoder cuts each frame into (144 bins as 2 tokens of 72).
const GROUPS: usize = 2;

impl Model {
    fn load() -> Model {
        let b = Blob::parse(BLOB);
        let t = "transformer";
        let n_dec = 3;
        let dec = Decoder {
            attn1: (0..n_dec).map(|i| b.attn(&format!("{t}.decoder.attn_layer1.{i}"), 4)).collect(),
            attn2: (0..n_dec).map(|i| b.attn(&format!("{t}.decoder.attn_layer2.{i}"), 4)).collect(),
            a1: (0..n_dec).map(|i| b.scalar(&format!("{t}.decoder.attn1_alphas.{i}"))).collect(),
            a2: (0..n_dec).map(|i| b.scalar(&format!("{t}.decoder.attn2_alphas.{i}"))).collect(),
            ff: (0..n_dec).map(|i| b.ff(&format!("{t}.decoder.ff_layer.{i}"))).collect(),
            norm: b.norm(&format!("{t}.decoder.norm_layer")),
        };
        Model {
            enc_f: Encoder::load(&b, &format!("{t}.encoder_f.0"), 3, 2),
            enc_t: Encoder::load(&b, &format!("{t}.encoder_t.0"), 4, 4),
            dec,
            fc: b.linear("fc"),
            mean: b.scalar("norm.mean"),
            std: b.scalar("norm.std"),
            pe_f: position_code(GROUPS, BINS / GROUPS, 0.01),
            pe_t: position_code(SEQ, BINS, 0.02),
            pe_d: position_code(SEQ, BINS, 0.01),
        }
    }

    /// Logits (SEQ x CLASSES) for one window of normalised features (SEQ x BINS).
    pub fn window_logits(&self, x: &[f32]) -> Vec<f32> {
        // Frequency encoder: each frame is a sequence of GROUPS tokens.
        let xf: Vec<f32> =
            x.as_chunks::<BINS>().0.iter().flat_map(|f| f.iter().zip(self.pe_f.iter()).map(|(a, p)| a + p)).collect();
        let y1 = self.enc_f.apply(xf, SEQ, GROUPS);
        // Time encoder: the window is one sequence of SEQ frames.
        let xt: Vec<f32> = x.iter().zip(&self.pe_t).map(|(a, p)| a + p).collect();
        let y2 = self.enc_t.apply(xt, 1, SEQ);
        // Decoder: self-attention, then attention over the time encoder's output.
        let mut y: Vec<f32> = y1.iter().zip(&y2).zip(&self.pe_d).map(|((a, b), p)| a + b + p).collect();
        let d = &self.dec;
        for i in 0..d.attn1.len() {
            let o = d.attn1[i].apply(&y, &y, 1, SEQ, SEQ);
            y = y.iter().zip(&o).map(|(y, o)| y + d.a1[i] * o).collect();
            d.norm.apply(&mut y);
            let o = d.attn2[i].apply(&y, &y2, 1, SEQ, SEQ);
            y = y.iter().zip(&o).map(|(y, o)| y + d.a2[i] * o).collect();
            d.norm.apply(&mut y);
            y = d.ff[i].apply(&y);
        }
        self.fc.apply(&y)
    }
}

/// The model, loaded once.
pub fn model() -> &'static Model {
    static M: OnceLock<Model> = OnceLock::new();
    M.get_or_init(Model::load)
}

/// The model's input: log(|CQT| + 1e-6), frames x 144, by frame. `y` must be at 22,050 Hz.
pub fn features(y: &[f32]) -> Vec<f32> {
    let c: Matrix = cqt::cqt(y, SR, HOP, cqt::c1(), BINS, BPO);
    let mut out = vec![0.0f32; c.cols * BINS];
    for r in 0..BINS {
        for (f, &v) in c.row(r).iter().enumerate() {
            out[f * BINS + r] = libm::logf(v + 1e-6);
        }
    }
    out
}

/// Class probabilities per frame (frames x CLASSES), the softmax of each window's logits averaged over the
/// half-overlapping windows that cover the frame. The last window is padded with zero features.
pub fn frame_probs(feat: &[f32]) -> Vec<f32> {
    let n = feat.len() / BINS;
    if n == 0 {
        return Vec::new();
    }
    let m = model();
    let padded = n.div_ceil(SEQ) * SEQ;
    let stride = SEQ / 2;
    let starts: Vec<usize> = (0..=(padded - SEQ) / stride).map(|i| i * stride).collect();
    let mut acc = vec![0.0f32; n * CLASSES];
    let mut count = vec![0u32; n];
    let mut x = vec![0.0f32; SEQ * BINS];
    for &s in &starts {
        for (i, v) in x.iter_mut().enumerate() {
            let raw = feat.get(s * BINS + i).copied().unwrap_or(0.0);
            *v = (raw - m.mean) / (m.std + 1e-8);
        }
        let logits = m.window_logits(&x);
        for f in 0..SEQ.min(n.saturating_sub(s)) {
            let row = &logits[f * CLASSES..(f + 1) * CLASSES];
            let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = row.iter().map(|v| libm::expf(v - max)).collect();
            let sum: f32 = e.iter().sum();
            let a = &mut acc[(s + f) * CLASSES..(s + f + 1) * CLASSES];
            for (av, ev) in a.iter_mut().zip(&e) {
                *av += ev / sum;
            }
            count[s + f] += 1;
        }
    }
    for (f, c) in count.iter().enumerate() {
        let c = (*c).max(1) as f32;
        for v in &mut acc[f * CLASSES..(f + 1) * CLASSES] {
            *v /= c;
        }
    }
    acc
}

/// One decoded chord: the cells it covers and its class.
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub first: usize,
    pub cells: usize,
    pub class: usize,
}

/// Chords on a grid of cells (start, end seconds): the log probabilities of the frames centred in each cell are
/// summed (a cell with none takes its nearest frame), then Viterbi picks the path with a cost of `switch` per
/// chord change. Neighbouring cells with the same chord are merged.
pub fn decode(probs: &[f32], cells: &[(f64, f64)], switch: f32) -> Vec<Span> {
    let n = probs.len() / CLASSES;
    if n == 0 || cells.is_empty() {
        return Vec::new();
    }
    let fs = frame_seconds();
    let rows: Vec<Vec<f32>> = cells
        .iter()
        .map(|&(s, e)| {
            let lo = (libm::ceil(s / fs) as usize).min(n);
            let hi = (libm::ceil(e / fs) as usize).min(n);
            let frames: Vec<usize> = if lo < hi {
                (lo..hi).collect()
            } else {
                vec![((libm::round((s + e) / 2.0 / fs)) as usize).min(n - 1)]
            };
            let mut r = vec![0.0f32; CLASSES];
            for f in frames {
                for (c, v) in r.iter_mut().enumerate() {
                    *v += libm::logf(probs[f * CLASSES + c] + 1e-9);
                }
            }
            r
        })
        .collect();
    let mut score = rows[0].clone();
    let mut back = vec![vec![0usize; CLASSES]; rows.len()];
    for i in 1..rows.len() {
        let best = argmax(&score);
        let leave = score[best] - switch;
        let mut next = vec![0.0f32; CLASSES];
        for c in 0..CLASSES {
            if score[c] >= leave {
                back[i][c] = c;
                next[c] = score[c] + rows[i][c];
            } else {
                back[i][c] = best;
                next[c] = leave + rows[i][c];
            }
        }
        score = next;
    }
    let mut path = vec![argmax(&score)];
    for i in (1..rows.len()).rev() {
        path.push(back[i][*path.last().unwrap()]);
    }
    path.reverse();
    let mut out: Vec<Span> = Vec::new();
    for (i, c) in path.into_iter().enumerate() {
        match out.last_mut() {
            Some(s) if s.class == c => s.cells += 1,
            _ => out.push(Span { first: i, cells: 1, class: c }),
        }
    }
    out
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// Each beat cut into `sub` equal cells, the last beat as long as the one before it, cut off at `duration`.
pub fn beat_cells(beats: &[f64], duration: f64, sub: usize) -> Vec<(f64, f64)> {
    if beats.is_empty() {
        return Vec::new();
    }
    let last = if beats.len() > 1 { beats[beats.len() - 1] - beats[beats.len() - 2] } else { 0.5 };
    let mut out = Vec::new();
    for (i, &a) in beats.iter().enumerate() {
        let b = beats.get(i + 1).copied().unwrap_or(a + last);
        for k in 0..sub {
            let s = a + (b - a) * k as f64 / sub as f64;
            let e = a + (b - a) * (k + 1) as f64 / sub as f64;
            if s < duration {
                out.push((s, e.min(duration)));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8); // smallest subnormal
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
    }

    #[test]
    fn names() {
        assert_eq!(class_name(1).as_deref(), Some("C"));
        assert_eq!(class_name(9 * 14).as_deref(), Some("Am"));
        assert_eq!(class_name(7 * 14 + 9).as_deref(), Some("G7"));
        assert_eq!(class_name(UNKNOWN), None);
        assert_eq!(class_name(NO_CHORD), None);
        assert_eq!(family(11), "dim");
        assert_eq!(family(8), "maj");
    }

    #[test]
    fn loads_every_tensor() {
        let m = model();
        assert!(m.std > 1.0 && m.mean < 0.0);
        let x = vec![0.0f32; SEQ * BINS];
        let l = m.window_logits(&x);
        assert_eq!(l.len(), SEQ * CLASSES);
        assert!(l.iter().all(|v| v.is_finite()));
    }

    /// Two seconds of each chord (root position, tones from G3 up, five harmonics each) and a bass root.
    fn chord_audio(chords: &[(i64, &[i64])]) -> Vec<f32> {
        let sr = SR;
        let per = (2.0 * sr) as usize;
        let mut y = vec![0.0f32; per * chords.len()];
        for (k, (root, tones)) in chords.iter().enumerate() {
            for i in 0..per {
                let t = i as f64 / sr;
                let env = (t * 40.0).min(1.0) * ((2.0 - t) * 40.0).min(1.0);
                let mut v = 0.0;
                for iv in tones.iter() {
                    let f0 = 196.0 * libm::pow(2.0, ((root + iv - 7).rem_euclid(12)) as f64 / 12.0);
                    for h in 1..6 {
                        v += 0.1 / h as f64 * libm::sin(2.0 * std::f64::consts::PI * f0 * h as f64 * t);
                    }
                }
                v += 0.3 * libm::sin(2.0 * std::f64::consts::PI * 65.41 * libm::pow(2.0, *root as f64 / 12.0) * t);
                y[k * per + i] = (0.3 * v * env) as f32;
            }
        }
        y
    }

    #[test]
    fn reads_a_progression_on_the_beat_grid() {
        // C, Am7, F, G7 at 120 BPM: four beats each.
        let y = chord_audio(&[(0, &[0, 4, 7]), (9, &[0, 3, 7, 10]), (5, &[0, 4, 7]), (7, &[0, 4, 7, 10])]);
        let beats: Vec<f64> = (0..16).map(|i| i as f64 * 0.5).collect();
        let cells = beat_cells(&beats, y.len() as f64 / SR, 2);
        let spans = decode(&frame_probs(&features(&y)), &cells, 5.0);
        let roots: Vec<Option<i64>> =
            spans.iter().filter(|s| s.cells >= 4).map(|s| class_parts(s.class).map(|p| p.0)).collect();
        assert_eq!(roots, vec![Some(0), Some(9), Some(5), Some(7)], "{spans:?}");
        let names: Vec<String> = spans.iter().filter(|s| s.cells >= 4).filter_map(|s| class_name(s.class)).collect();
        assert_eq!(names[0], "C", "{names:?}");
        assert!(names[1].starts_with("Am"), "{names:?}");
    }

    #[test]
    fn viterbi_holds_a_chord_through_one_noisy_cell() {
        // Three cells that clearly say class 1, one that weakly says class 2.
        let mut p = vec![1e-4f32; 4 * CLASSES];
        for f in 0..4 {
            p[f * CLASSES + if f == 2 { 2 } else { 1 }] = 0.6;
            p[f * CLASSES + if f == 2 { 1 } else { 2 }] = 0.3;
        }
        let fs = frame_seconds();
        let cells: Vec<(f64, f64)> = (0..4).map(|i| (i as f64 * fs - fs / 2.0, i as f64 * fs + fs / 2.0)).collect();
        assert_eq!(decode(&p, &cells, 3.0), vec![Span { first: 0, cells: 4, class: 1 }]);
        assert_eq!(decode(&p, &cells, 0.0).len(), 3);
    }
}
