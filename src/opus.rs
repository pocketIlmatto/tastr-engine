//! Opus, which Symphonia demuxes (Ogg, WebM and Matroska) but can't decode yet: the `opus-decoder` crate (pure
//! Rust, MIT OR Apache-2.0; the engine's builds use the faster copy in vendor/opus-decoder) decodes the packets,
//! here at 48 kHz as every Opus stream is meant to be played. Its maths runs in a fixed order with no run-time SIMD
//! choice, its sines and cosines come from detmath.rs like symphonia's, and it rounds its output to 16 bits, so
//! the native and WebAssembly builds give the same bits.
//!
//! The stream's header (OpusHead, RFC 7845 section 5.1) is the track's extra data in both containers. It says how
//! many samples of encoder delay to drop from the start (pre-skip) and what output gain to apply; Symphonia leaves
//! both to the decoder.

use opus_decoder::OpusDecoder;

/// Every Opus stream decodes at 48 kHz (RFC 7845 section 4).
pub const RATE: u32 = 48_000;

/// The most samples per channel one packet can hold: 120 ms at 48 kHz.
const MAX_FRAMES: usize = 5760;

/// What the OpusHead header says.
#[derive(Debug, Clone, PartialEq)]
pub struct Head {
    pub channels: usize,
    /// Samples (per channel, at 48 kHz) of encoder delay to drop from the start of the decoded audio.
    pub pre_skip: usize,
    /// Output gain in dB, as a Q7.8 number.
    pub gain_q8: i16,
}

impl Head {
    pub fn parse(b: &[u8]) -> Result<Head, String> {
        let bad = |what: &str| format!("bad Opus header: {what}");
        if b.len() < 19 || &b[..8] != b"OpusHead" {
            return Err(bad("too short or no OpusHead"));
        }
        if b[8] >> 4 != 0 {
            return Err(bad("unsupported version"));
        }
        let channels = b[9] as usize;
        let pre_skip = u16::from_le_bytes([b[10], b[11]]) as usize;
        let gain_q8 = i16::from_le_bytes([b[16], b[17]]);
        let family = b[18];
        if channels == 0 {
            return Err(bad("no channels"));
        }
        if channels > 2 {
            // Surround: several streams. The decoder crate splits their packets without parsing Opus's
            // self-delimiting framing (RFC 6716 appendix B), so it would give wrong audio; refuse instead.
            return Err("unsupported codec: Opus with more than two channels".into());
        }
        if family != 0 {
            // Families 1 and 255 can also describe one mono or stereo stream, in the plain order.
            // Stream count, coupled stream count, then each channel's stream: 1, channels - 1, 0[, 1].
            let plain = b.get(19..21 + channels).is_some_and(|t| {
                t[0] == 1 && t[1] as usize == channels - 1 && t[2..].iter().enumerate().all(|(i, &m)| m as usize == i)
            });
            if !plain {
                return Err("unsupported codec: Opus with several streams".into());
            }
        }
        Ok(Head { channels, pre_skip, gain_q8 })
    }
}

/// An Opus track's decoder: packets in, interleaved f32 frames out, pre-skip already dropped.
pub struct Decoder {
    inner: Box<OpusDecoder>,
    pub channels: usize,
    /// Samples per channel of pre-skip still to drop.
    skip: usize,
    gain: Option<f32>,
    buf: Vec<f32>,
}

impl Decoder {
    pub fn new(head: &Head) -> Result<Decoder, String> {
        let err = |e: opus_decoder::OpusError| format!("Opus decoder: {e:?}");
        let inner = Box::new(OpusDecoder::new(RATE, head.channels).map_err(err)?);
        // libm, not std, so both builds compute the same factor.
        let gain = (head.gain_q8 != 0).then(|| libm::powf(10.0, head.gain_q8 as f32 / (20.0 * 256.0)));
        Ok(Decoder {
            inner,
            channels: head.channels,
            skip: head.pre_skip,
            gain,
            buf: vec![0.0; MAX_FRAMES * head.channels],
        })
    }

    /// Decodes one packet and returns its interleaved frames, without the pre-skip still due and without
    /// `trim_end` frames at the end (an Ogg stream's last packet carries padding past the end of the audio).
    /// A damaged packet is concealed (the decoder's packet loss concealment), as long as its table of contents
    /// says it is (silence where concealment gives less), so later audio keeps its time. A packet whose length
    /// can't be read either is concealed as long as the one before it.
    pub fn decode(&mut self, packet: &[u8], trim_end: usize) -> &[f32] {
        let ch = self.channels;
        let frames = match self.run(packet) {
            Ok(n) => n,
            Err(_) => {
                let got = self.run(&[]).unwrap_or(0);
                let want = match packet_frames(packet) {
                    0 => got,
                    n => n,
                };
                if got < want {
                    self.buf[got * ch..want * ch].fill(0.0);
                }
                want
            }
        };
        let drop = self.skip.min(frames);
        self.skip -= drop;
        let end = frames.saturating_sub(trim_end).max(drop);
        let out = &mut self.buf[drop * ch..end * ch];
        if let Some(g) = self.gain {
            out.iter_mut().for_each(|v| *v *= g);
        }
        out
    }

    fn run(&mut self, packet: &[u8]) -> Result<usize, opus_decoder::OpusError> {
        self.inner.decode_float(packet, &mut self.buf, false)
    }
}

/// Samples per channel (at 48 kHz) in one Opus packet, from its table-of-contents byte (RFC 6716 section 3.1),
/// without decoding it; 0 for a malformed packet.
pub fn packet_frames(p: &[u8]) -> usize {
    let Some(&toc) = p.first() else { return 0 };
    let config = (toc >> 3) as usize;
    let per_frame = match config {
        0..=11 => [480, 960, 1920, 2880][config % 4],
        12..=15 => [480, 960][config % 2],
        _ => [120, 240, 480, 960][config % 4],
    };
    let count = match toc & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => p.get(1).map_or(0, |&c| (c & 0x3f) as usize),
    };
    (per_frame * count).min(MAX_FRAMES)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head(channels: u8, pre_skip: u16, family: u8, extra: &[u8]) -> Vec<u8> {
        let mut b = b"OpusHead".to_vec();
        b.extend_from_slice(&[1, channels]);
        b.extend_from_slice(&pre_skip.to_le_bytes());
        b.extend_from_slice(&48_000u32.to_le_bytes());
        b.extend_from_slice(&0i16.to_le_bytes());
        b.push(family);
        b.extend_from_slice(extra);
        b
    }

    #[test]
    fn headers_are_read_and_checked() {
        let h = Head::parse(&head(2, 312, 0, &[])).unwrap();
        assert_eq!((h.channels, h.pre_skip, h.gain_q8), (2, 312, 0));
        // One stereo stream in family 1 is plain stereo.
        assert_eq!(Head::parse(&head(2, 0, 1, &[1, 1, 0, 1])).unwrap().channels, 2);
        assert!(Decoder::new(&h).is_ok());
        for bad in [
            head(0, 0, 0, &[]),
            head(3, 0, 0, &[]),
            head(3, 0, 1, &[2, 1, 0, 2, 1]), // surround: several streams
            head(2, 0, 1, &[2, 0, 0, 1]),    // two mono streams
            head(2, 0, 1, &[1, 1, 1, 0]),    // channels swapped
            head(2, 0, 1, &[1, 1, 0]),       // table cut short
            b"OpusHead\x01\x02".to_vec(),    // cut short
            b"OpusTags0000000000000".to_vec(),
        ] {
            assert!(Head::parse(&bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_packet_the_decoder_refuses_is_concealed() {
        let mut d = Decoder::new(&Head::parse(&head(2, 0, 0, &[])).unwrap()).unwrap();
        // Two 10 ms frames of equal size need an even number of bytes after the TOC byte.
        let bad = [(30 << 3) | 1, 1, 2, 3];
        assert!(d.run(&bad).is_err());
        assert_eq!(d.decode(&[(31 << 3) as u8, 0, 0], 0).len(), 960 * 2);
        assert_eq!(d.decode(&bad, 0).len(), 960 * 2);
        // A damaged 10 ms packet after 20 ms ones is concealed for 10 ms, not 20.
        let short = [(29 << 3) | 1, 1, 2, 3];
        assert!(d.run(&short).is_err());
        assert_eq!(d.decode(&short, 0).len(), 480 * 2);
        // A packet whose length can't be read at all takes the length of the last packet the decoder read.
        assert_eq!(d.decode(&[(29 << 3) | 3], 0).len(), 960 * 2);
    }

    #[test]
    fn packet_lengths_come_from_the_toc() {
        assert_eq!(packet_frames(&[(31 << 3) as u8]), 960); // CELT 20 ms, one frame
        assert_eq!(packet_frames(&[(16 << 3) as u8 | 1]), 240); // CELT 2.5 ms, two frames
        assert_eq!(packet_frames(&[(3 << 3) as u8 | 3, 2]), 5760); // SILK 60 ms, two frames
        assert_eq!(packet_frames(&[(13 << 3) as u8 | 3, 63]), 5760); // capped at 120 ms
        assert_eq!(packet_frames(&[]), 0);
        assert_eq!(packet_frames(&[3]), 0); // code 3 without its count byte
    }
}
