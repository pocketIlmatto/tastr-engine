//! `tastr-engine <audio file> [out dir]`: one file through the native build. Prints the timings and a
//! fingerprint of every output (to compare with the WebAssembly build), and with an out dir writes each output
//! there as `<name>.f32` (little-endian, row-major) plus `manifest.json` ({name: [rows, cols]}). A .f32 input is
//! raw mono audio already at 22,050 Hz and skips decoding.
//!
//! For checking single steps against librosa on the same input, a few commands take a .f32 input and
//! write their outputs the same way:
//!
//! - `tastr-engine rhythm <onset envelope.f32> [bpm] <out dir>`: tempogram mean, tempo, beats (and beats at the
//!   given bpm), onsets.
//! - `tastr-engine chroma <harmonic audio.f32> <out dir>`: tuning, chroma and the bass CQT.
//! - `tastr-engine ward <features.f32> <rows> <k> <out dir>`: Ward boundaries of the rows of a matrix.
//!
//! `tastr-engine card <audio file> <out.json> [beats per bar]` writes the whole card (TrackCard.to_dict() JSON,
//! "source" null) and prints the timings.
//!
//! `tastr-engine dj <audio file> [beats per bar] [--constant]` prints the DJ analysis (BPM, beats, downbeats,
//! meter, key, sections; see `dj.rs`) as JSON on stdout; `--constant` keeps one tempo for the whole track
//! (`GridMode::Constant`). Errors go to stderr with exit code 1.
//!
//! `tastr-engine range <audio file> <start s> <end s | end> <out.f32>` writes that stretch of the file at its own
//! rate and channels (interleaved little-endian float32) and prints `{"rate", "channels", "frames"}`;
//! `tastr-engine probe <audio file>` prints `{"rate", "channels", "seconds", "seeks"}`. Both as `decode.rs` and the C
//! interface give them, to compare with the WebAssembly build (`run-wasm.mjs`).

use std::time::Instant;
use tastr_engine::Matrix;

fn read_f32(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read file");
    bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn write(dir: &str, out: &[(&'static str, Matrix)]) {
    std::fs::create_dir_all(dir).expect("out dir");
    let mut manifest = Vec::new();
    for (name, m) in out {
        let bytes: Vec<u8> = m.data.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(format!("{dir}/{name}.f32"), bytes).expect("write");
        manifest.push(format!("\"{name}\": [{}, {}]", m.rows, m.cols));
    }
    std::fs::write(format!("{dir}/manifest.json"), format!("{{{}}}\n", manifest.join(", "))).expect("write");
}

/// Audio at 22,050 Hz from a file (a .f32 file is taken as that already).
fn load(file: &str) -> Vec<f32> {
    if file.ends_with(".f32") {
        return read_f32(file);
    }
    tastr_engine::load(std::fs::read(file).expect("read file")).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    })
}

fn usage() -> ! {
    eprintln!("usage: tastr-engine <audio file> [out dir] | rhythm <onset.f32> [bpm] <out dir> | chroma <harmonic.f32> <out dir> | ward <z.f32> <rows> <k> <out dir> | card <audio file> <out.json> [beats per bar] | dj <audio file> [beats per bar] [--constant] | range <audio file> <start s> <end s | end> <out.f32> | probe <audio file>");
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |i: usize| args.get(i).map(String::as_str).unwrap_or_else(|| usage());
    match arg(1) {
        "rhythm" => {
            let (bpm, out) = if args.len() > 4 { (Some(arg(3).parse().expect("bpm")), arg(4)) } else { (None, arg(3)) };
            write(out, &tastr_engine::rhythm_outputs(&read_f32(arg(2)), bpm));
        }
        "chroma" => write(arg(3), &tastr_engine::chroma_outputs(&read_f32(arg(2)))),
        "ward" => {
            let data = read_f32(arg(2));
            let rows: usize = arg(3).parse().expect("rows");
            let k: usize = arg(4).parse().expect("k");
            let z = Matrix { rows, cols: data.len() / rows, data };
            let b = tastr_engine::segment::agglomerative(&z, k);
            let data: Vec<f32> = b.iter().map(|&v| v as f32).collect();
            write(arg(5), &[("boundaries", Matrix { rows: 1, cols: data.len(), data })]);
        }
        "dj" => {
            let mut opts = tastr_engine::dj::DjOptions::default();
            for a in &args[3..] {
                opts = match a.as_str() {
                    "--constant" => opts.with_grid(tastr_engine::dj::GridMode::Constant),
                    m => opts.with_beats_per_bar(m.parse().unwrap_or_else(|_| usage())),
                };
            }
            let r = tastr_engine::dj::analyze_mono(load(arg(2)), &opts);
            let mut out = String::new();
            r.to_json().write(&mut out);
            println!("{out}");
        }
        "range" => {
            let start: f64 = arg(3).parse().unwrap_or_else(|_| usage());
            let end = match arg(4) {
                "end" => None,
                e => Some(e.parse().unwrap_or_else(|_| usage())),
            };
            let pcm = tastr_engine::decode::decode_range(std::fs::read(arg(2)).expect("read file"), start, end)
                .unwrap_or_else(|e| {
                    eprintln!("{}: {e}", arg(2));
                    std::process::exit(1)
                });
            let bytes: Vec<u8> = pcm.samples.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(arg(5), bytes).expect("write");
            println!("{{\"rate\": {}, \"channels\": {}, \"frames\": {}}}", pcm.sr, pcm.channels, pcm.frames());
        }
        "probe" => match tastr_engine::probe_json(std::fs::read(arg(2)).expect("read file")) {
            Ok(j) => println!("{j}"),
            Err(e) => {
                eprintln!("{}: {e}", arg(2));
                std::process::exit(1)
            }
        },
        "card" => {
            let t0 = Instant::now();
            // A .f32 file is mono samples at 22,050 Hz already, as before; the mix stage then measures those (no width).
            let (y, mix) = if arg(2).ends_with(".f32") {
                (read_f32(arg(2)), None)
            } else {
                tastr_engine::load_mixed(std::fs::read(arg(2)).expect("read file")).unwrap_or_else(|e| {
                    eprintln!("{}: {e}", arg(2));
                    std::process::exit(1)
                })
            };
            let t1 = Instant::now();
            let meter = args.get(4).map(|m| m.parse().expect("beats per bar"));
            let json =
                tastr_engine::analyze_mixed(y, mix, meter, None).to_json(tastr_engine::json::Json::Null).to_string();
            let t2 = Instant::now();
            std::fs::write(arg(3), json + "\n").expect("write");
            println!("{{\"load\": {:.3}, \"card\": {:.3}}}", (t1 - t0).as_secs_f64(), (t2 - t1).as_secs_f64());
        }
        file => {
            let t0 = Instant::now();
            let y = load(file);
            let t1 = Instant::now();
            let seconds = y.len() as f64 / tastr_engine::SR as f64;
            let out = tastr_engine::signals(y);
            let t2 = Instant::now();
            println!(
                "{{\"seconds\": {:.3}, \"load\": {:.3}, \"signals\": {:.3}, \"fingerprint\": \"{:016x}\"}}",
                seconds,
                (t1 - t0).as_secs_f64(),
                (t2 - t1).as_secs_f64(),
                tastr_engine::fingerprint(out.iter().map(|(_, m)| m.data.as_slice()))
            );
            if let Some(dir) = args.get(2) {
                write(dir, &out);
            }
        }
    }
}
