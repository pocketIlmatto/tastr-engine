//! The shared signals the stages read (and the drum lanes' band envelopes), each
//! following the librosa or scipy call it replaces, and at the end the core stage's band and sound-character
//! scores. Arrays are row-major: a `rows x frames` feature stores row 0's frames first.

use crate::spectral::{self, HOP, N_FFT};

/// A rows x cols f32 array.
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Matrix {
    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }
}

// ---- frequencies ----

fn hz_to_mel(f: f64) -> f64 {
    // librosa's default Slaney scale: linear below 1 kHz, logarithmic above.
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = libm::log(6.4) / 27.0;
    if f >= min_log_hz {
        min_log_mel + libm::log(f / min_log_hz) / logstep
    } else {
        f / f_sp
    }
}

fn mel_to_hz(m: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = libm::log(6.4) / 27.0;
    if m >= min_log_mel {
        min_log_hz * libm::exp(logstep * (m - min_log_mel))
    } else {
        f_sp * m
    }
}

/// librosa.mel_frequencies(n, fmin, fmax).
pub fn mel_frequencies(n: usize, fmin: f64, fmax: f64) -> Vec<f64> {
    let (lo, hi) = (hz_to_mel(fmin), hz_to_mel(fmax));
    // np.linspace: start + i * step, with the last point exactly at the end.
    let step = if n > 1 { (hi - lo) / (n - 1) as f64 } else { 0.0 };
    (0..n).map(|i| mel_to_hz(if i + 1 == n && n > 1 { hi } else { lo + i as f64 * step })).collect()
}

pub fn fft_frequencies(sr: f64, n_fft: usize) -> Vec<f64> {
    // np.fft.rfftfreq(n_fft, 1 / sr)
    (0..=n_fft / 2).map(|k| k as f64 * sr / n_fft as f64).collect()
}

/// librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax): Slaney-normalised triangles, as float32.
pub fn mel_basis(sr: f64, n_fft: usize, n_mels: usize, fmin: f64, fmax: f64) -> Matrix {
    let fft = fft_frequencies(sr, n_fft);
    let mel_f = mel_frequencies(n_mels + 2, fmin, fmax);
    let bins = fft.len();
    let mut data = vec![0.0f32; n_mels * bins];
    for i in 0..n_mels {
        let (d0, d1) = (mel_f[i + 1] - mel_f[i], mel_f[i + 2] - mel_f[i + 1]);
        let enorm = 2.0 / (mel_f[i + 2] - mel_f[i]);
        for (k, &f) in fft.iter().enumerate() {
            let lower = -(mel_f[i] - f) / d0;
            let upper = (mel_f[i + 2] - f) / d1;
            let w = 0.0f64.max(lower.min(upper)) as f32; // stored as float32, then scaled in place
            data[i * bins + k] = (w as f64 * enorm) as f32;
        }
    }
    Matrix { rows: n_mels, cols: bins, data }
}

/// A filter bank, its frame count, and each row's nonzero bin range.
type Basis = (Matrix, usize, Vec<(usize, usize)>);

/// Mel (or any) bases applied to a power spectrogram that arrives one frame at a time.
pub struct MelBank {
    bases: Vec<Basis>,
    out: Vec<Vec<f32>>,
}

impl MelBank {
    pub fn new(bases: Vec<Matrix>, frames: usize) -> Self {
        let out = bases.iter().map(|m| vec![0.0f32; m.rows * frames]).collect();
        let bases = bases
            .into_iter()
            .map(|m| {
                // Only the bins a triangle covers; the rest are zero.
                let spans = (0..m.rows)
                    .map(|r| {
                        let w = m.row(r);
                        match (w.iter().position(|&v| v != 0.0), w.iter().rposition(|&v| v != 0.0)) {
                            (Some(a), Some(b)) => (a, b + 1),
                            _ => (0, 0),
                        }
                    })
                    .collect();
                (m, frames, spans)
            })
            .collect();
        MelBank { bases, out }
    }

    /// Frame `t`'s power row.
    pub fn push(&mut self, t: usize, power: &[f32]) {
        for ((m, frames, spans), out) in self.bases.iter().zip(self.out.iter_mut()) {
            for (r, &(a, b)) in spans.iter().enumerate() {
                let w = m.row(r);
                let mut acc = 0.0f64;
                for k in a..b {
                    acc += w[k] as f64 * power[k] as f64;
                }
                out[r * frames + t] = acc as f32;
            }
        }
    }

    pub fn finish(self) -> Vec<Matrix> {
        self.bases
            .into_iter()
            .zip(self.out)
            .map(|((m, frames, _), data)| Matrix { rows: m.rows, cols: frames, data })
            .collect()
    }
}

/// librosa.feature.melspectrogram for several filter banks at once, from a frames x bins magnitude spectrogram
/// (squared here, as power).
pub fn mels_from_magnitude(mag: &[f32], frames: usize, bases: Vec<Matrix>) -> Vec<Matrix> {
    let bins = bases[0].cols;
    let mut bank = MelBank::new(bases, frames);
    let mut power = vec![0.0f32; bins];
    for t in 0..frames {
        for (p, &m) in power.iter_mut().zip(&mag[t * bins..(t + 1) * bins]) {
            *p = m * m;
        }
        bank.push(t, &power);
    }
    bank.finish()
}

/// The same from audio, one STFT frame at a time (n_fft 2048, hop 512), never holding its spectrogram.
pub fn mels_from_audio(y: &[f32], bases: Vec<Matrix>) -> Vec<Matrix> {
    let frames = 1 + y.len() / HOP;
    let mut bank = MelBank::new(bases, frames);
    let mut power = vec![0.0f32; N_FFT / 2 + 1];
    spectral::stft_frames(y, N_FFT, HOP, |t, col| {
        for (p, c) in power.iter_mut().zip(col) {
            let m = libm::hypotf(c.re, c.im);
            *p = m * m;
        }
        bank.push(t, &power);
    });
    bank.finish()
}

// ---- level ----

/// librosa.power_to_db(x, ref, amin=1e-10, top_db), in float32.
pub fn power_to_db(x: &[f32], reference: f64, top_db: Option<f64>) -> Vec<f32> {
    let amin = 1e-10f32;
    // numpy takes the reference as a float64 scalar, so the subtraction runs in float64.
    let r = 10.0 * libm::log10(1e-10f64.max(reference.abs()));
    let mut out: Vec<f32> = x.iter().map(|&v| ((10.0f32 * libm::log10f(amin.max(v))) as f64 - r) as f32).collect();
    if let Some(top) = top_db {
        let floor = out.iter().cloned().fold(f32::NEG_INFINITY, f32::max) - top as f32;
        for v in out.iter_mut() {
            *v = v.max(floor);
        }
    }
    out
}

/// np.percentile(x, q) of a float32 array, as the float numpy returns.
pub fn percentile(x: &[f32], q: f64) -> f64 {
    crate::np::percentile_f32(x, q) as f64
}

/// librosa.feature.rms(y=y): frames of 2048 every 512, centred with zero padding.
pub fn rms(y: &[f32]) -> Vec<f32> {
    let frames = 1 + y.len() / HOP;
    let pad = (N_FFT / 2) as isize;
    (0..frames)
        .map(|f| {
            let start = (f * HOP) as isize - pad;
            let mut acc = 0.0f64;
            for k in 0..N_FFT as isize {
                let i = start + k;
                if i >= 0 && (i as usize) < y.len() {
                    let v = y[i as usize];
                    acc += (v * v) as f64;
                }
            }
            ((acc / N_FFT as f64) as f32).sqrt()
        })
        .collect()
}

/// librosa.feature.spectral_centroid(S=|D|, sr): per frame, the magnitude-weighted mean frequency.
pub fn spectral_centroid(mag: &[f32], frames: usize, bins: usize, sr: f64) -> Vec<f32> {
    let freq = fft_frequencies(sr, (bins - 1) * 2);
    (0..frames)
        .map(|t| {
            let row = &mag[t * bins..(t + 1) * bins];
            let total: f64 = row.iter().map(|&v| v as f64).sum();
            // util.normalize leaves a column alone when its sum is below the smallest normal float.
            let norm = if (total as f32) < f32::MIN_POSITIVE { 1.0 } else { total };
            row.iter().zip(&freq).map(|(&v, &f)| f * (v as f64 / norm)).sum::<f64>() as f32
        })
        .collect()
}

/// scipy.fft.dct(x, type=2, norm="ortho") down each column of a rows x cols matrix, first `keep` rows kept.
pub fn dct_ortho(x: &Matrix, keep: usize) -> Matrix {
    let n = x.rows;
    let mut data = vec![0.0f32; keep * x.cols];
    for k in 0..keep {
        let scale = if k == 0 { libm::sqrt(1.0 / (4.0 * n as f64)) } else { libm::sqrt(1.0 / (2.0 * n as f64)) };
        let cos: Vec<f64> =
            (0..n).map(|i| libm::cos(core::f64::consts::PI * k as f64 * (2 * i + 1) as f64 / (2 * n) as f64)).collect();
        for t in 0..x.cols {
            let mut acc = 0.0f64;
            for (i, c) in cos.iter().enumerate() {
                acc += x.data[i * x.cols + t] as f64 * c;
            }
            data[k * x.cols + t] = (2.0 * acc * scale) as f32;
        }
    }
    Matrix { rows: keep, cols: x.cols, data }
}

// ---- the shared signals ----

/// signals.mfcc: 13 MFCCs of the full mix, from its 128-band mel power spectrogram.
pub fn mfcc(mel: &Matrix) -> Matrix {
    let shifted: Vec<f32> = mel.data.iter().map(|v| v + 1e-10).collect();
    let db = power_to_db(&shifted, 1.0, Some(80.0));
    dct_ortho(&Matrix { rows: mel.rows, cols: mel.cols, data: db }, 13)
}

/// librosa.onset.onset_strength(y=y_perc), from its 128-band mel power spectrogram: mean positive rise in dB
/// across the bands, with two frames' framing delay plus one lag frame put back at the start.
pub fn onset_strength(mel: &Matrix) -> Vec<f32> {
    let frames = mel.cols;
    let db = power_to_db(&mel.data, 1.0, Some(80.0));
    let pad = 1 + N_FFT / (2 * HOP);
    let mut out = vec![0.0f32; frames];
    for (t, o) in out.iter_mut().enumerate().skip(pad) {
        let (a, b) = (t - pad, t - pad + 1);
        if b >= frames {
            break;
        }
        let mut acc = 0.0f64;
        for m in 0..mel.rows {
            acc += 0.0f32.max(db[m * frames + b] - db[m * frames + a]) as f64;
        }
        *o = (acc / mel.rows as f64) as f32;
    }
    out
}

/// Mean positive rise per frame of a set of dB rows (each row's first frame repeated before it).
fn mean_rise(db: &[f32], rows: usize, frames: usize) -> Vec<f32> {
    (0..frames)
        .map(|t| {
            let mut acc = 0.0f64;
            for r in 0..rows {
                let prev = db[r * frames + t.saturating_sub(1)];
                acc += 0.0f32.max(db[r * frames + t] - prev) as f64;
            }
            (acc / rows as f64) as f32
        })
        .collect()
}

fn select_rows(m: &Matrix, keep: impl Fn(usize) -> bool) -> (Vec<f32>, usize) {
    let mut out = Vec::new();
    let mut n = 0;
    for r in 0..m.rows {
        if keep(r) {
            out.extend_from_slice(m.row(r));
            n += 1;
        }
    }
    (out, n)
}

/// signals.low_band_flux: the kick band's (20-150 Hz) mean dB rise.
pub fn low_band_flux(mel: &Matrix, freqs: &[f64]) -> Vec<f32> {
    let (mut rows, n) = select_rows(mel, |r| freqs[r] >= 20.0 && freqs[r] < 150.0);
    if n == 0 {
        return vec![0.0; mel.cols];
    }
    for v in rows.iter_mut() {
        *v += 1e-10;
    }
    mean_rise(&power_to_db(&rows, 1.0, Some(80.0)), n, mel.cols)
}

/// drums._air_flux: the band above 6 kHz's mean dB rise, floored 50 dB under its loudest moments.
pub fn air_flux(mel: &Matrix, freqs: &[f64]) -> Vec<f32> {
    let (rows, n) = select_rows(mel, |r| freqs[r] >= 6000.0);
    if n == 0 {
        return vec![0.0; mel.cols];
    }
    let reference = percentile(&rows, 99.9);
    let shifted: Vec<f32> = rows.iter().map(|&v| v + 1e-10).collect();
    mean_rise(&power_to_db(&shifted, reference, Some(50.0)), n, mel.cols)
}

/// signals.log_mel: log1p(1000 * magnitude) of 128 mel bands, 30 Hz-11 kHz (from their power).
pub fn log_mel(mut mel: Matrix) -> Matrix {
    for v in mel.data.iter_mut() {
        *v = libm::log1pf(1000.0f32 * v.sqrt());
    }
    mel
}

// ---- drum band envelopes (drums._envelopes) ----

/// scipy.signal.butter(4, ..., fs=22050, output="sos") for the two bands, and sosfilt_zi of each. These depend
/// only on the sample rate, which is fixed, so they are scipy's own numbers; tests/test_rust_engine.py checks
/// they still match scipy's.
const MID_SOS: [[f64; 6]; 4] = [
    [0.004787197487092548, 0.009574394974185095, 0.004787197487092548, 1.0, -1.1623757864847162, 0.44518105760518106],
    [1.0, 2.0, 1.0, 1.0, -1.585670185413183, 0.6672250538005194],
    [1.0, -2.0, 1.0, 1.0, -1.1483853967012556, 0.7059711172957007],
    [1.0, -2.0, 1.0, 1.0, -1.8450116993133265, 0.8971008100553315],
];
const MID_ZI: [[f64; 2]; 4] = [
    [0.06292296177727806, -0.025356082824835213],
    [3.2532520642432754, -2.148119038985011],
    [-3.3209622235076464, 3.3209622235076464],
    [-0.0, 0.0],
];
const AIR_SOS: [[f64; 6]; 2] = [
    [0.07026769365421941, -0.14053538730843881, 0.07026769365421941, 1.0, 0.14461522961984596, 0.04439745846700652],
    [1.0, -2.0, 1.0, 1.0, 0.2008236659270588, 0.4503294490185849],
];
const AIR_ZI: [[f64; 2]; 2] = [[-0.07026769365421941, 0.07026769365421941], [-0.0, 0.0]];

type SosTable = (&'static str, &'static [[f64; 6]], &'static [[f64; 2]]);

pub fn sos_tables() -> [SosTable; 2] {
    [("mid", &MID_SOS, &MID_ZI), ("air", &AIR_SOS, &AIR_ZI)]
}

/// scipy.signal.sosfilt with initial state zi * x0 (transposed direct form II, section by section).
fn sosfilt(sos: &[[f64; 6]], zi: &[[f64; 2]], x0: f64, x: &mut [f64]) {
    let mut z: Vec<[f64; 2]> = zi.iter().map(|s| [s[0] * x0, s[1] * x0]).collect();
    for v in x.iter_mut() {
        let mut s = *v;
        for (c, zz) in sos.iter().zip(z.iter_mut()) {
            let xn = s;
            s = c[0] * xn + zz[0];
            zz[0] = c[1] * xn - c[4] * s + zz[1];
            zz[1] = c[2] * xn - c[5] * s;
        }
        *v = s;
    }
}

/// scipy.signal.sosfiltfilt(sos, x) with its defaults: odd extension of 3 * (2 * sections + 1) samples.
pub fn sosfiltfilt(sos: &[[f64; 6]], zi: &[[f64; 2]], x: &[f32]) -> Vec<f64> {
    let n = x.len();
    let edge = 3 * (2 * sos.len() + 1);
    if n <= edge {
        return x.iter().map(|&v| v as f64).collect(); // scipy refuses; the engine never sends audio this short
    }
    let xf = |i: usize| x[i] as f64;
    let mut ext = Vec::with_capacity(n + 2 * edge);
    for k in (1..=edge).rev() {
        ext.push(2.0 * xf(0) - xf(k));
    }
    ext.extend(x.iter().map(|&v| v as f64));
    for k in 1..=edge {
        ext.push(2.0 * xf(n - 1) - xf(n - 1 - k));
    }
    let x0 = ext[0];
    sosfilt(sos, zi, x0, &mut ext);
    ext.reverse();
    let y0 = ext[0];
    sosfilt(sos, zi, y0, &mut ext);
    ext.reverse();
    ext[edge..edge + n].to_vec()
}

/// drums._envelopes: |band-passed percussive part|, averaged over 4 ms (np.convolve "same"), in dB.
pub fn band_envelope(sos: &[[f64; 6]], zi: &[[f64; 2]], y_perc: &[f32], sr: f64) -> Vec<f32> {
    let x: Vec<f64> = sosfiltfilt(sos, zi, y_perc).into_iter().map(f64::abs).collect();
    let win = ((0.004 * sr) as usize).max(1);
    let n = x.len();
    // np.convolve(x, ones(win) / win, "same"): output i averages x[i - win/2 .. i + (win-1)/2 + ... ] as below.
    let back = win / 2; // samples before i
    let ahead = win - 1 - back; // samples after i
    let h = 1.0 / win as f64;
    (0..n)
        .map(|i| {
            let a = i.saturating_sub(back);
            let b = (i + ahead + 1).min(n);
            let mut acc = 0.0f64;
            for v in &x[a..b] {
                acc += v * h;
            }
            (20.0 * libm::log10(acc + 1e-7)) as f32
        })
        .collect()
}

/// Everything above, by the names the Python engine's signals.py used, from the audio, its default STFT magnitude and the
/// percussive part.
pub fn all(y: &[f32], mag: &[f32], frames: usize, perc: &[f32], sr: f64) -> Vec<(&'static str, Matrix)> {
    let row = |data: Vec<f32>| Matrix { rows: 1, cols: data.len(), data };
    let nyq = sr / 2.0;
    let mut mix = mels_from_magnitude(
        mag,
        frames,
        vec![mel_basis(sr, N_FFT, 128, 0.0, nyq), mel_basis(sr, N_FFT, 128, 30.0, 11000.0f64.min(nyq))],
    );
    let lmel = log_mel(mix.pop().unwrap());
    let mfccs = mfcc(&mix.pop().unwrap());
    let mut drums =
        mels_from_audio(perc, vec![mel_basis(sr, N_FFT, 128, 0.0, nyq), mel_basis(sr, N_FFT, 96, 0.0, nyq)]);
    let mel_p = drums.pop().unwrap();
    let onsets = onset_strength(&drums.pop().unwrap());
    let mel_p_freqs = mel_frequencies(96, 0.0, nyq);
    let low = low_band_flux(&mel_p, &mel_p_freqs);
    let air = air_flux(&mel_p, &mel_p_freqs);
    let mut out = vec![
        ("onset_envelope", row(onsets)),
        ("rms", row(rms(y))),
        ("mfcc", mfccs),
        ("centroid", row(spectral_centroid(mag, frames, N_FFT / 2 + 1, sr))),
        ("mel_percussive", mel_p),
        ("low_band_flux", row(low)),
        ("air_flux", row(air)),
        ("log_mel", lmel),
    ];
    for (name, sos, zi) in sos_tables() {
        let env = band_envelope(sos, zi, perc, sr);
        out.push((if name == "mid" { "envelope_mid" } else { "envelope_air" }, row(env)));
    }
    out
}

// ---- whole-track character (the core stage's band, sound-character and timing scores) ----

/// The frequency bands the core stage scores, in Hz; the top one stops at Nyquist.
pub(crate) const BANDS: [(&str, f64, f64); 5] = [
    ("band_sub", 20.0, 60.0),
    ("band_bass", 60.0, 250.0),
    ("band_lowmid", 250.0, 1000.0),
    ("band_mid", 1000.0, 4000.0),
    ("band_high", 4000.0, 20000.0),
];
/// Each band is scored by its power against the rest of the spectrum (20 Hz to Nyquist), in dB, compared with
/// the band's reference level here: the reference scores 0.5 and `BAND_SPAN_DB` either side spans 0 to 1. The
/// references are fixed levels for typical mixed-genre music, not fitted constants: a little under what dance
/// music puts in the sub and bass bands and the top octaves, a little over in the mids.
const BAND_REF_DB: [f64; 5] = [-6.0, -4.0, -8.0, -10.0, -16.0];
const BAND_SPAN_DB: f64 = 15.0;
/// A spectral peak is tonal when it stands 20 dB (this, as a natural log of the power ratio) above the geometric
/// mean power of the bins around it.
const PEAK_LOG_RATIO: f64 = 2.0 * core::f64::consts::LN_10;
/// The bins around a peak: up to this many on each side, leaving out the peak's own lobe (two on each side).
const PEAK_REACH: usize = 12;
const PEAK_LOBE: usize = 2;
/// Spectral flatness is measured over this range (Hz). For it and for the peaks, each bin's power is floored 60 dB
/// under the frame's mean power from 20 Hz to Nyquist.
const FLAT_RANGE: (f64, f64) = (20.0, 10000.0);
const FLAT_FLOOR: f64 = 1e-6;
/// Flatness (dB) over this span, squared: this many dB or less scores 0, 0 dB scores 1. Squaring keeps the ends
/// (white noise near 1, a sine near 0) and pulls typical music, at -35 to -12 dB, down to about 0.2-0.6.
const FLAT_SPAN_DB: f64 = 60.0;
/// The strongest peak for pitch stability is looked for in this range (Hz), in frames whose tonal share is at
/// least `TONAL_FRAME`; it holds when it moves at most `PITCH_TOL` cents (octaves folded) from one frame to the next.
const PITCH_RANGE: (f64, f64) = (80.0, 5000.0);
const TONAL_FRAME: f64 = 0.5;
const PITCH_TOL: f64 = 10.0;
/// Mean cosine distance between neighbouring log-mel frames at which complexity reaches 1 (music mostly sits
/// between 0.001 and 0.009).
const COMPLEXITY_FULL: f64 = 0.0068;
/// Frames at each end that hold the zero padding of the centred STFT; changes between them are left out.
const EDGE_FRAMES: usize = 2;
/// Attack: per onset, the 10%-90% rise time of the percussive part's loudness, in hops, mapped on a log scale
/// from `ATTACK_FAST` hops (1) to `ATTACK_SLOW` (0), then the mean over onsets. The rise is looked for up to
/// `ATTACK_REACH` hops either side of each onset; an onset whose percussive loudness rises by less than
/// `ATTACK_MIN_RISE` (amplitude ratio, 2 dB) scores 0.
const ATTACK_FAST: f64 = 1.0;
const ATTACK_SLOW: f64 = 12.0;
const ATTACK_REACH: usize = 16;
const ATTACK_MIN_RISE: f64 = 1.259;
/// An onset whose percussive peak is more than 30 dB under the whole mix (this amplitude ratio) also scores 0:
/// there is next to no percussive sound there.
const ATTACK_MIN_LEVEL: f64 = 0.0316;

/// Fraction of FFT bin `k` (centred on k * df, half a bin wide either side) that lies within lo..hi Hz. At 22,050
/// Hz and n_fft 2048 a bin is 10.8 Hz, so the 20-60 Hz band holds under four bins; partial bins count by this
/// fraction instead of being dropped or counted whole.
pub(crate) fn bin_weight(k: usize, df: f64, lo: f64, hi: f64) -> f64 {
    let (a, b) = ((k as f64 - 0.5) * df, (k as f64 + 0.5) * df);
    (b.min(hi) - a.max(lo)).max(0.0) / df
}

/// The raw measures behind the scores, before mapping to 0..1.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CharacterRaw {
    /// Each band's share of the power from 20 Hz to Nyquist.
    pub(crate) band_share: [f64; 5],
    /// Power-weighted mean share of a frame's power in its tonal peaks.
    pub(crate) tonal_share: f64,
    /// Power-weighted mean spectral flatness, in dB.
    pub(crate) flatness_db: f64,
    /// Power-weighted share of neighbouring tonal frames whose strongest peak holds.
    pub(crate) pitch_hold: f64,
    /// Power-weighted mean cosine distance between neighbouring log-mel frames.
    pub(crate) mel_change: f64,
    /// Mean over the onsets of each one's sharpness, 0..1, from its percussive rise time (None with no onsets).
    pub(crate) sharpness: Option<f64>,
    /// Power-weighted mean time over the duration.
    pub(crate) time_centre: f64,
}

/// One pass over the magnitude spectrogram (frames x bins): band powers, tonal share, flatness and pitch hold.
fn spectral_raw(mag: &[f32], frames: usize, bins: usize, sr: f64, raw: &mut CharacterRaw) {
    let df = sr / (2 * (bins - 1)) as f64;
    let nyq = sr / 2.0;
    let bin_of = |f: f64| ((f / df) as usize).min(bins - 1);
    // Band weights per bin; together they cover 20 Hz-Nyquist once.
    let weights: Vec<[f64; 5]> =
        (0..bins).map(|k| BANDS.map(|(_, lo, hi)| bin_weight(k, df, lo, hi.min(nyq)))).collect();
    let (t_lo, t_hi) = (bin_of(20.0).max(1), bins - 1);
    let (f_lo, f_hi) = (bin_of(FLAT_RANGE.0), bin_of(FLAT_RANGE.1.min(nyq)));
    let (p_lo, p_hi) = (bin_of(PITCH_RANGE.0).max(1), bin_of(PITCH_RANGE.1.min(nyq)).min(bins - 2));
    let mut band = [0.0f64; 5];
    let (mut tonal_num, mut tonal_den) = (0.0f64, 0.0f64);
    let (mut flat_num, mut flat_den) = (0.0f64, 0.0f64);
    let (mut hold_num, mut hold_den) = (0.0f64, 0.0f64);
    let mut p = vec![0.0f64; bins];
    let mut cum = vec![0.0f64; bins + 1];
    let mut lcum = vec![0.0f64; bins + 1];
    let mut prev_pitch: Option<f64> = None;
    for t in 0..frames {
        let row = &mag[t * bins..(t + 1) * bins];
        for (k, (pk, &m)) in p.iter_mut().zip(row).enumerate() {
            *pk = m as f64 * m as f64;
            cum[k + 1] = cum[k] + *pk;
            for (b, w) in band.iter_mut().zip(&weights[k]) {
                *b += w * *pk;
            }
        }
        // Tonal share: power in the lobes of peaks that stand well above the bins around them (their geometric
        // mean, so that other peaks nearby barely raise it).
        let total = cum[t_hi + 1] - cum[t_lo];
        let lfloor = (FLAT_FLOOR * total / (t_hi - t_lo + 1) as f64).max(1e-300);
        for k in 0..bins {
            lcum[k + 1] = lcum[k] + libm::log(p[k] + lfloor);
        }
        let mut tonal = 0.0f64;
        if total > 0.0 {
            for k in t_lo + 1..t_hi {
                if !(p[k] > p[k - 1] && p[k] >= p[k + 1]) {
                    continue;
                }
                let (a, b) = (k.saturating_sub(PEAK_REACH).max(t_lo), (k + PEAK_REACH).min(t_hi));
                let (la, lb) = (k.saturating_sub(PEAK_LOBE).max(a), (k + PEAK_LOBE).min(b));
                let n = (b - a + 1) - (lb - la + 1);
                if n == 0 {
                    continue;
                }
                let around = ((lcum[b + 1] - lcum[a]) - (lcum[lb + 1] - lcum[la])) / n as f64;
                if (lcum[k + 1] - lcum[k]) - around > PEAK_LOG_RATIO {
                    tonal += p[k - 1] + p[k] + p[k + 1];
                }
            }
            tonal = (tonal / total).min(1.0);
            tonal_num += total * tonal;
            tonal_den += total;
        }
        // Flatness: geometric over arithmetic mean of the power, each bin floored as above.
        let n_flat = (f_hi - f_lo + 1) as f64;
        let mean = (cum[f_hi + 1] - cum[f_lo]) / n_flat;
        if mean > 0.0 {
            let geo = libm::exp((lcum[f_hi + 1] - lcum[f_lo]) / n_flat);
            let db = 10.0 * libm::log10(geo / (mean + lfloor));
            flat_num += mean * n_flat * db;
            flat_den += mean * n_flat;
        }
        // Pitch hold: the strongest peak's frequency (parabolic on log power), compared with the last frame's.
        let pitch = if total > 0.0 && tonal >= TONAL_FRAME {
            let mut k = p_lo;
            for j in p_lo..=p_hi {
                if p[j] > p[k] {
                    k = j;
                }
            }
            let floor = 1e-30;
            let (a, b, c) = (libm::log(p[k - 1] + floor), libm::log(p[k] + floor), libm::log(p[k + 1] + floor));
            let den = a - 2.0 * b + c;
            let d = if den < 0.0 { (0.5 * (a - c) / den).clamp(-0.5, 0.5) } else { 0.0 };
            Some(1200.0 * libm::log2((k as f64 + d) * df / 440.0))
        } else {
            None
        };
        if let (Some(c0), Some(c1)) = (prev_pitch, pitch) {
            let d = (c1 - c0).rem_euclid(1200.0);
            let held = d.min(1200.0 - d) <= PITCH_TOL;
            hold_num += if held { total } else { 0.0 };
            hold_den += total;
        }
        prev_pitch = pitch;
    }
    let all: f64 = band.iter().sum();
    raw.band_share = band.map(|b| if all > 0.0 { b / all } else { 0.0 });
    raw.tonal_share = if tonal_den > 0.0 { tonal_num / tonal_den } else { 0.0 };
    raw.flatness_db = if flat_den > 0.0 { flat_num / flat_den } else { f64::NEG_INFINITY };
    raw.pitch_hold = if hold_den > 0.0 { hold_num / hold_den } else { 0.0 };
}

/// Power-weighted mean cosine distance between neighbouring frames of a rows x frames log-mel matrix, each pair
/// weighted by the smaller of its two frames' power (`power`, per frame).
fn mel_change(log_mel: &Matrix, power: &[f64]) -> f64 {
    let (rows, cols) = (log_mel.rows, log_mel.cols.min(power.len()));
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for t in EDGE_FRAMES + 1..cols.saturating_sub(EDGE_FRAMES) {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for r in 0..rows {
            let (a, b) = (log_mel.data[r * log_mel.cols + t - 1] as f64, log_mel.data[r * log_mel.cols + t] as f64);
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let w = power[t - 1].min(power[t]);
        if na > 0.0 && nb > 0.0 && w > 0.0 {
            num += w * (1.0 - dot / libm::sqrt(na * nb)).max(0.0);
            den += w;
        }
    }
    if den > 0.0 {
        num / den
    } else {
        0.0
    }
}

/// Mean over the onsets (frames) of each one's sharpness: the 10%-90% rise time of the loudness (`rms`, per
/// frame) from the quietest frame before the onset's peak to that peak (the last upward crossing of each level,
/// interpolated between frames), in hops, on the `ATTACK_FAST`..`ATTACK_SLOW` log scale; 0 for an onset that
/// barely rises or is barely there next to the whole mix (`mix`, its RMS per frame). None with no onsets away from the padded frames at each end.
fn onset_sharpness(rms: &[f32], mix: &[f32], onsets: &[usize]) -> Option<f64> {
    let n = rms.len().min(mix.len());
    let r = |t: usize| rms[t] as f64;
    let mut scores = Vec::new();
    for &o in onsets.iter().filter(|&&o| o < n) {
        // The frames holding the STFT's zero padding are left out: an abrupt start isn't an attack.
        if o < EDGE_FRAMES || o + EDGE_FRAMES >= n {
            continue;
        }
        let (a, b) = (o.saturating_sub(ATTACK_REACH).max(EDGE_FRAMES), (o + ATTACK_REACH).min(n - 1 - EDGE_FRAMES));
        let start = o.saturating_sub(2).max(a);
        let mut tp = start;
        for t in start..=b {
            if r(t) > r(tp) {
                tp = t;
            }
        }
        let lo = (a..=tp).map(r).fold(f64::INFINITY, f64::min);
        let peak = r(tp);
        if !(peak > 0.0 && peak >= ATTACK_MIN_RISE * lo && peak >= ATTACK_MIN_LEVEL * mix[tp] as f64) {
            scores.push(0.0);
            continue;
        }
        // The last frame before the peak still under `level`, and where the rise after it crosses the level.
        let crossing = |level: f64| {
            let j = (a..tp).rev().find(|&j| r(j) < level).unwrap_or(a);
            let step = r(j + 1) - r(j);
            j as f64 + if step > 0.0 { ((level - r(j)) / step).clamp(0.0, 1.0) } else { 0.0 }
        };
        let time = (crossing(lo + 0.9 * (peak - lo)) - crossing(lo + 0.1 * (peak - lo))).max(ATTACK_FAST);
        scores.push((libm::log(ATTACK_SLOW / time) / libm::log(ATTACK_SLOW / ATTACK_FAST)).clamp(0.0, 1.0));
    }
    if scores.is_empty() {
        None
    } else {
        Some(crate::np::mean(&scores))
    }
}

/// The raw measures for a track: its magnitude spectrogram (frames x bins), log mel, RMS per frame, onset
/// frames and length in samples.
pub(crate) fn character_raw(
    mag: &[f32],
    sr: f64,
    log_mel: &Matrix,
    rms: &[f32],
    percussive: &[f32],
    onsets: &[usize],
    n_samples: usize,
) -> CharacterRaw {
    let mut raw = CharacterRaw::default();
    let frames = mag.len() / spectral::BINS;
    if frames > 0 {
        spectral_raw(mag, frames, spectral::BINS, sr, &mut raw);
    } else {
        raw.flatness_db = f64::NEG_INFINITY;
    }
    let power: Vec<f64> = rms.iter().map(|&v| v as f64 * v as f64).collect();
    raw.mel_change = mel_change(log_mel, &power);
    raw.sharpness = onset_sharpness(&self::rms(percussive), rms, onsets);
    let duration = n_samples as f64 / sr;
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (t, &w) in power.iter().enumerate() {
        num += w * (t * HOP) as f64 / sr;
        den += w;
    }
    raw.time_centre = if den > 0.0 && duration > 0.0 { (num / den / duration).clamp(0.0, 1.0) } else { 0.0 };
    raw
}

/// The eleven scores, each 0..1, by name.
pub(crate) fn character_scores(raw: &CharacterRaw) -> Vec<(&'static str, f64)> {
    let unit = |x: f64| if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 };
    // A band's power against the rest, in dB, around its reference; no power at all is 0, all of it 1.
    let band = |p: f64, reference: f64| {
        if p <= 0.0 {
            0.0
        } else if p >= 1.0 {
            1.0
        } else {
            unit(0.5 + (10.0 * libm::log10(p / (1.0 - p)) - reference) / (2.0 * BAND_SPAN_DB))
        }
    };
    let mut out: Vec<(&'static str, f64)> = BANDS
        .iter()
        .zip(raw.band_share.iter().zip(BAND_REF_DB))
        .map(|((name, _, _), (&p, r))| (*name, band(p, r)))
        .collect();
    let flat = unit(1.0 + raw.flatness_db / FLAT_SPAN_DB);
    out.extend([
        ("tonality", unit(raw.tonal_share)),
        ("noise", flat * flat),
        ("complexity", unit(raw.mel_change / COMPLEXITY_FULL)),
        ("attack", unit(raw.sharpness.unwrap_or(0.0))),
        ("pitch_stability", unit(raw.pitch_hold)),
        ("temporal_centroid", unit(raw.time_centre)),
    ]);
    out
}
