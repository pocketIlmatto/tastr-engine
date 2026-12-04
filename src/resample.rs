//! Rational-ratio windowed-sinc resampler.
//!
//! Our own rather than a crate's, because resampling crates pick SIMD code paths at run time (AVX on a server,
//! none in a browser), and those round differently. This one is plain scalar code with a fixed summation order
//! and maths from the `libm` crate, so a native build and a WebAssembly build give the same bits.
//!
//! The filter is a linear-phase Kaiser-windowed sinc shaped like soxr's "HQ" setting, which librosa.load uses:
//! flat to 91.3% of the lower Nyquist rate, about 120 dB down by Nyquist.

const PASS: f64 = 0.913; // passband edge, share of the lower Nyquist rate
const STOP: f64 = 1.0; // stopband edge
const ATTEN_DB: f64 = 120.0;

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, q) = (1.0f64, 1.0f64, x * x / 4.0);
    for k in 1..200 {
        term *= q / ((k * k) as f64);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// The sample rates the engine takes, in Hz. Audio files run from 8 kHz to 768 kHz; outside this range a header
/// is almost surely damaged, and a huge rate would ask the resampler for a huge filter bank.
pub const MIN_RATE: u32 = 1_000;
pub const MAX_RATE: u32 = 768_000;

/// The most filter taps (f64 values) the resampler builds: 128 MB. Every common rate needs far fewer (48 kHz to
/// 22,050 Hz needs about 58,000); only an odd rate that shares almost no factor with the target gets near it.
pub const MAX_BANK: usize = 1 << 24;

/// An error unless `rate` is within MIN_RATE..=MAX_RATE.
pub fn check_rate(rate: u32) -> Result<(), String> {
    if (MIN_RATE..=MAX_RATE).contains(&rate) {
        Ok(())
    } else {
        Err(format!("unsupported sample rate {rate} Hz (expected {MIN_RATE} to {MAX_RATE})"))
    }
}

/// `resample`, but an error instead of an oversized filter bank: either rate outside MIN_RATE..=MAX_RATE, or a
/// pair of rates whose filter bank would hold more than MAX_BANK taps.
pub fn try_resample(x: &[f32], from: u32, to: u32) -> Result<Vec<f32>, String> {
    check_rate(from)?;
    check_rate(to)?;
    if from != to {
        let (up, _, _, taps_per) = design(from, to);
        if up.checked_mul(taps_per).is_none_or(|n| n > MAX_BANK) {
            return Err(format!("can't resample {from} Hz to {to} Hz: the filter would be too large"));
        }
    }
    Ok(resample(x, from, to))
}

/// The filter's shape for `from` -> `to`: (up, down, half, taps per phase).
fn design(from: u32, to: u32) -> (usize, usize, usize, usize) {
    let g = gcd(from as u64, to as u64);
    let (up, down) = ((to as u64 / g) as usize, (from as u64 / g) as usize);
    let scale = (up as f64 / down as f64).min(1.0);
    let width = (STOP - PASS) * scale;
    let taps = (ATTEN_DB - 8.0) / (2.285 * core::f64::consts::PI * width);
    let half = (taps / 2.0).ceil() as usize;
    (up, down, half, 2 * half)
}

/// `x` at `from` Hz resampled to `to` Hz. The filter bank grows with how few factors the two rates share and with
/// `from / to`; callers with rates they don't control use `try_resample`, which refuses a bank that is too large.
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    let (up, down, half, taps_per) = design(from, to);
    // Cut-off as a share of the input rate's Nyquist; scaled down when downsampling. (design() sets the
    // transition width the same way and, by Kaiser's formula, the window's length: `half` input samples each side
    // of the centre.)
    let scale = (up as f64 / down as f64).min(1.0);
    let fc = 0.5 * (PASS + STOP) * scale;
    // Kaiser's design formula for the window's shape.
    let beta = 0.1102 * (ATTEN_DB - 8.7);
    let i0_beta = bessel_i0(beta);

    // One set of taps_per = 2*half taps per output phase (up of them), for input offsets -half+1 ..= half.
    let mut bank = vec![0.0f64; up * taps_per];
    for p in 0..up {
        let frac = p as f64 / up as f64;
        for j in 0..taps_per {
            let t = (j as f64) - (half as f64 - 1.0) - frac; // input index offset minus the fractional position
            let r = t / half as f64;
            let w = if r.abs() >= 1.0 { 0.0 } else { bessel_i0(beta * libm::sqrt(1.0 - r * r)) / i0_beta };
            let a = core::f64::consts::PI * fc * t;
            let s = if t == 0.0 { 1.0 } else { libm::sin(a) / a };
            bank[p * taps_per + j] = fc * s * w;
        }
    }

    let n_out = (x.len() as u64 * up as u64).div_ceil(down as u64) as usize;
    let mut out = Vec::with_capacity(n_out);
    let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    for n in 0..n_out {
        let pos = n * down; // in units of 1/up input samples
        let (i, p) = (pos / up, pos % up);
        let taps = &bank[p * taps_per..(p + 1) * taps_per];
        let start = i as isize - (half as isize - 1);
        // Taps that fall outside the input see zeros: trim them, then sum what is left.
        let lo = (-start).max(0) as usize;
        let hi = taps_per.min((xf.len() as isize - start).max(0) as usize);
        if lo >= hi {
            out.push(0.0);
            continue;
        }
        let s0 = (start + lo as isize) as usize;
        out.push(dot(&taps[lo..hi], &xf[s0..s0 + (hi - lo)]) as f32);
    }
    out
}

/// A dot product in a fixed order: eight running sums (lane j takes every eighth term from j), added up at the
/// end. The order is spelled out, so it is the same whether or not the compiler turns the lanes into SIMD.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut lanes = [0.0f64; 8];
    let chunks = a.len() / 8;
    for c in 0..chunks {
        let (ca, cb) = (&a[c * 8..c * 8 + 8], &b[c * 8..c * 8 + 8]);
        for j in 0..8 {
            lanes[j] += ca[j] * cb[j];
        }
    }
    for k in chunks * 8..a.len() {
        lanes[k % 8] += a[k] * b[k];
    }
    ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5])) + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn try_resample_matches_resample_on_common_rates() {
        let x: Vec<f32> = (0..5000).map(|i| libm::sinf(i as f32 * 0.05)).collect();
        for from in [8_000, 11_025, 16_000, 22_050, 32_000, 44_100, 48_000, 88_200, 96_000, 192_000, 768_000] {
            let a = try_resample(&x, from, 22_050).unwrap();
            let b = resample(&x, from, 22_050);
            assert_eq!(
                a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn oversized_filters_and_rates_are_refused() {
        let x = [0.0f32; 16];
        assert!(try_resample(&x, 4_000_000_000, 22_050).is_err());
        assert!(try_resample(&x, 0, 22_050).is_err());
        assert!(try_resample(&x, 999, 22_050).is_err());
        // 767,999 Hz shares no factor with 22,050: about 138 million taps (1.1 GB).
        let e = try_resample(&x, 767_999, 22_050).unwrap_err();
        assert!(e.contains("too large"), "{e}");
    }
}
