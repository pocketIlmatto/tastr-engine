//! Audio bytes in, mono f32 at the file's own rate out (symphonia), averaged over channels like librosa.to_mono.
//! On the way, the loudness and mix meter (mix.rs) measures the audio at its own rate and channels.

use std::io::Cursor;

use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, FormatReader};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

pub struct Decoded {
    pub samples: Vec<f32>,
    pub sr: u32,
    /// The loudness and mix measurements; None if the rate or channel count changed part way through.
    pub mix: Option<crate::mix::Mix>,
}

pub fn decode(bytes: Vec<u8>) -> Result<Decoded, String> {
    // symphonia 0.5 refused a whole file whose ID3v2 tag has a compressed frame ("id3v2: compressed frames are
    // not supported"; some FMA MP3s). 0.6 skips such frames, so this is a safety net for any tag error it still
    // raises. Tags carry no audio, so then try again past them; files it reads already decode exactly as before.
    let id3 = id3v2_len(&bytes);
    let retry = (id3 > 0).then(|| bytes[id3..].to_vec());
    match decode_from(bytes) {
        Err(e) if e.contains("id3v2") && retry.is_some() => decode_from(retry.unwrap_or_default()),
        r => r,
    }
}

/// The length of the ID3v2 tags at the start of `b` (several can follow each other), 0 if none.
fn id3v2_len(b: &[u8]) -> usize {
    let mut at = 0;
    while b.len() >= at + 10 && &b[at..at + 3] == b"ID3" && b[at + 6..at + 10].iter().all(|&x| x < 0x80) {
        let size = b[at + 6..at + 10].iter().fold(0usize, |n, &x| (n << 7) | x as usize);
        let footer = if b[at + 5] & 0x10 != 0 { 10 } else { 0 };
        at += 10 + size + footer;
    }
    at.min(b.len())
}

fn decode_from(bytes: Vec<u8>) -> Result<Decoded, String> {
    let edit = mp4_edit(&bytes);
    let mss = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
    let mut format = symphonia::default::get_probe()
        .probe(&Hint::new(), mss, FormatOptions::default(), MetadataOptions::default())
        .map_err(|e| format!("unrecognised audio: {e}"))?;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.as_ref().and_then(|c| c.audio()).is_some())
        .ok_or("no audio track")?;
    let track_id = track.id;
    let params = track.codec_params.as_ref().and_then(|c| c.audio()).ok_or("no audio track")?;
    let sr = params.sample_rate.unwrap_or(0);
    if sr != 0 {
        crate::resample::check_rate(sr)?;
    }
    // Gapless trims the encoder delay and padding MP3 files declare, as libsndfile/mpg123 do. (0.6 moved the
    // switch from the format to the decoder; it is on by default, set here so it stays on.)
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(params, &AudioDecoderOptions::default().gapless(true))
        .map_err(|e| format!("unsupported codec: {e}"))?;
    let (mut samples, sr, mix) = decode_mono(format.as_mut(), decoder.as_mut(), track_id, sr)?;
    if sr == 0 || samples.is_empty() {
        return Err("no audio decoded".into());
    }
    crate::resample::check_rate(sr)?;
    if let Some(e) = edit {
        samples = e.apply(samples, sr);
    }
    Ok(Decoded { samples, sr, mix })
}

/// Every packet of the track, decoded and mixed to mono: (samples, sample rate, which starts as `sr`, the mix
/// measurements). The meter sees the packets as decoded, before the M4A edit list trims the priming.
fn decode_mono(
    format: &mut dyn FormatReader,
    decoder: &mut dyn AudioDecoder,
    track_id: u32,
    mut sr: u32,
) -> Result<(Vec<f32>, u32, Option<crate::mix::Mix>), String> {
    let mut samples = Vec::new();
    let mut buf: Vec<f32> = Vec::new();
    let mut meter: Option<crate::mix::Meter> = None;
    let mut metering = true;
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(Error::ResetRequired) => break,
            Err(e) => return Err(format!("read error: {e}")),
        };
        if packet.track_id != track_id {
            continue;
        }
        let audio = match decoder.decode(&packet) {
            Ok(a) => a,
            Err(Error::DecodeError(_)) => continue, // a damaged frame: skip it, as mpg123 does
            Err(e) => return Err(format!("decode error: {e}")),
        };
        sr = audio.spec().rate();
        let channels = audio.spec().channels().count();
        if channels == 0 || audio.frames() == 0 {
            continue;
        }
        audio.copy_to_vec_interleaved(&mut buf);
        if metering {
            match &mut meter {
                Some(m) if m.sample_rate() == sr && m.channels() == channels => m.push(&buf),
                Some(_) => {
                    meter = None;
                    metering = false;
                }
                None => {
                    meter = crate::mix::Meter::new(sr, channels);
                    match &mut meter {
                        Some(m) => m.push(&buf),
                        None => metering = false,
                    }
                }
            }
        }
        push_mono(&mut samples, &buf, channels);
    }
    Ok((samples, sr, meter.map(|m| m.finish())))
}

/// Append interleaved frames as mono: np.mean over channels in float32, a left-to-right sum, then one division.
fn push_mono(out: &mut Vec<f32>, interleaved: &[f32], channels: usize) {
    let inv = channels as f32;
    for frame in interleaved.chunks_exact(channels) {
        let mut s = 0.0f32;
        for &v in frame {
            s += v;
        }
        out.push(if channels == 1 { s } else { s / inv });
    }
}

/// The first edit of an MP4's sound track: skip `skip` units of `media_timescale`, then play `seconds`.
struct Mp4Edit {
    skip: u64,
    media_timescale: u64,
    seconds: f64,
}

impl Mp4Edit {
    /// The samples the edit plays. symphonia (0.5 and 0.6) ignores MP4 edit lists, which is where AAC files say how much
    /// priming to drop.
    fn apply(&self, samples: Vec<f32>, sr: u32) -> Vec<f32> {
        let skip = ((self.skip as f64) * sr as f64 / self.media_timescale as f64).round() as usize;
        let keep = (self.seconds * sr as f64).round() as usize;
        let end = skip.saturating_add(keep).min(samples.len());
        samples[skip.min(end)..end].to_vec()
    }
}

fn be32(b: &[u8], i: usize) -> Option<u64> {
    b.get(i..i + 4).map(|s| u32::from_be_bytes([s[0], s[1], s[2], s[3]]) as u64)
}

fn be64(b: &[u8], i: usize) -> Option<u64> {
    b.get(i..i + 8).map(|s| u64::from_be_bytes(s.try_into().unwrap()))
}

/// The boxes directly inside `b`: (type, contents).
fn boxes(b: &[u8]) -> Vec<(&[u8], &[u8])> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 8 <= b.len() {
        let (mut size, mut head) = (be32(b, i).unwrap_or(0), 8usize);
        if size == 1 {
            size = be64(b, i + 8).unwrap_or(0);
            head = 16;
        } else if size == 0 {
            size = (b.len() - i) as u64;
        }
        // A damaged or hostile 64-bit size can be anything: stop at one that runs past the end, without letting
        // `i + size` wrap (or a u64 size truncate on a 32-bit target) into a range that passes the check.
        let end = usize::try_from(size).ok().and_then(|s| i.checked_add(s));
        let Some(end) = end.filter(|&e| size >= head as u64 && e <= b.len()) else {
            break;
        };
        out.push((&b[i + 4..i + 8], &b[i + head..end]));
        i = end;
    }
    out
}

fn child<'a>(b: &'a [u8], kind: &[u8]) -> Option<&'a [u8]> {
    boxes(b).into_iter().find(|(k, _)| *k == kind).map(|(_, c)| c)
}

/// The timescale field of an mvhd or mdhd box, version 0 or 1.
fn timescale(full: &[u8]) -> Option<u64> {
    if full.first()? == &1 {
        be32(full, 20)
    } else {
        be32(full, 12)
    }
}

fn mp4_edit(bytes: &[u8]) -> Option<Mp4Edit> {
    let (moov, movie_ts) = movie(bytes)?;
    let (trak, mdia) = sound_track(moov)?;
    let media_ts = timescale(child(mdia, b"mdhd")?)?;
    let (dur, skip) = first_edit(child(child(trak, b"edts")?, b"elst")?)?;
    if movie_ts == 0 || media_ts == 0 || skip == u32::MAX as u64 || skip == u64::MAX {
        return None; // an empty edit (a gap); leave the track as it is
    }
    Some(Mp4Edit { skip, media_timescale: media_ts, seconds: dur as f64 / movie_ts as f64 })
}

/// An MP4's moov box and its movie timescale (None for anything that isn't an MP4).
fn movie(bytes: &[u8]) -> Option<(&[u8], u64)> {
    if bytes.get(4..8)? != b"ftyp" {
        return None;
    }
    let moov = child(bytes, b"moov")?;
    Some((moov, timescale(child(moov, b"mvhd")?)?))
}

/// The first sound trak in moov and its mdia box (None also when a trak before it has no mdia).
fn sound_track(moov: &[u8]) -> Option<(&[u8], &[u8])> {
    for (kind, trak) in boxes(moov) {
        if kind != b"trak" {
            continue;
        }
        let mdia = child(trak, b"mdia")?;
        if child(mdia, b"hdlr").and_then(|h| h.get(8..12)) == Some(b"soun") {
            return Some((trak, mdia));
        }
    }
    None
}

/// The first entry of an elst box: (segment duration in movie units, media time), version 0 or 1.
fn first_edit(elst: &[u8]) -> Option<(u64, u64)> {
    if be32(elst, 4)? < 1 {
        return None;
    }
    if elst.first()? == &1 {
        Some((be64(elst, 8)?, be64(elst, 16)?))
    } else {
        Some((be32(elst, 8)?, be32(elst, 12)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 16-bit mono WAV header declaring `rate` Hz, then `n` silent samples.
    fn wav(rate: u32, n: u32) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"RIFF");
        b.extend_from_slice(&(36 + 2 * n).to_le_bytes());
        b.extend_from_slice(b"WAVEfmt ");
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes()); // PCM
        b.extend_from_slice(&1u16.to_le_bytes()); // mono
        b.extend_from_slice(&rate.to_le_bytes());
        b.extend_from_slice(&rate.wrapping_mul(2).to_le_bytes());
        b.extend_from_slice(&2u16.to_le_bytes());
        b.extend_from_slice(&16u16.to_le_bytes());
        b.extend_from_slice(b"data");
        b.extend_from_slice(&(2 * n).to_le_bytes());
        b.resize(b.len() + 2 * n as usize, 0);
        b
    }

    /// 100 bytes: an ftyp box, then a box whose 64-bit size makes `offset + size` wrap past zero.
    fn wrapping_mp4() -> Vec<u8> {
        let mut b = vec![0, 0, 0, 16];
        b.extend_from_slice(b"ftypM4A \0\0\0\0");
        b.extend_from_slice(&[0, 0, 0, 1]);
        b.extend_from_slice(b"moov");
        b.extend_from_slice(&u64::MAX.to_be_bytes());
        b.resize(100, 0);
        b
    }

    #[test]
    fn a_box_size_that_wraps_stops_the_walk() {
        let b = wrapping_mp4();
        assert_eq!(boxes(&b).len(), 1);
        assert!(mp4_edit(&b).is_none());
        assert!(decode(b).is_err());
        // Any size past the end, 32- or 64-bit, ends the walk too.
        for big in [u64::MAX - 15, u64::MAX - 16, 1 << 40, 85, 101] {
            let mut b = wrapping_mp4();
            b[24..32].copy_from_slice(&big.to_be_bytes());
            assert_eq!(boxes(&b).len(), 1, "size {big}");
        }
    }

    #[test]
    fn boxes_still_read_well_formed_files() {
        let mut b = wrapping_mp4();
        b[24..32].copy_from_slice(&84u64.to_be_bytes()); // exactly to the end
        let found = boxes(&b);
        assert_eq!(found.len(), 2);
        assert_eq!(found[1].0, b"moov");
        assert_eq!(found[1].1.len(), 84 - 16);
    }

    #[test]
    fn sample_rates_outside_the_range_are_refused() {
        for rate in [4_000_000_000, 768_001, 999] {
            let e = decode(wav(rate, 4000)).err().unwrap_or_default();
            assert!(e.contains("sample rate"), "{rate}: {e}");
        }
        for rate in [8_000, 44_100, 768_000] {
            let d = decode(wav(rate, 4000)).unwrap();
            assert_eq!((d.sr, d.samples.len()), (rate, 4000));
        }
    }

    #[test]
    fn a_huge_sample_rate_is_an_error_from_load() {
        assert!(crate::load(wav(4_000_000_000, 4000)).is_err());
    }
}
