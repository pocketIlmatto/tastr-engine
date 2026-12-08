# opus-decoder 0.1.1, patched

A copy of [opus-decoder](https://crates.io/crates/opus-decoder) 0.1.1 (Tadeusz Wójcik,
[Rusopus](https://github.com/TadeuszWolfGang/Rusopus), MIT OR Apache-2.0, see `LICENSE-MIT` and `LICENSE-APACHE`),
which the engine uses to decode Opus. `Cargo.toml` at the top of this repository puts it in place of the crates.io
copy with `[patch.crates-io]`; a program that takes the engine from crates.io gets the unpatched crate, which
gives the same output, more slowly.

Two changes. In `src/celt/kiss_fft.rs`: `flat_fft_forward`, the DFT inside the inverse MDCT, computed a sine and a
cosine for every term of every transform, which made decoding about three times faster than real time (54 s for a
3-minute stereo song). It now computes each table once per size and thread, with the same formula, so every output
sample is bit for bit the same, and decoding is about 7.5 times faster.

Also in `src/packet.rs`: a packet over 1500 bytes (a network MTU) was refused, though Opus only limits each frame
to 1275 bytes, so a packet of several frames at a high bitrate (60 ms at 256 kbit/s is about 1920 bytes) failed to
decode. It now checks each frame against 1275 bytes, as RFC 6716 says, and allows packets of up to 48 such frames.

Not fixed here: the multistream (surround) decoder splits packets without parsing Opus's self-delimiting framing
(RFC 6716 appendix B), so the engine refuses Opus with more than one stream instead of using it.

Drop this copy once a release of the crate has these fixes.
