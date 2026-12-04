//! Any bytes into `load` (decode, then resample to 22,050 Hz): it may refuse them, but must not panic, abort or
//! ask for a huge allocation (libFuzzer's -rss_limit_mb and -malloc_limit_mb catch those).
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = tastr_engine::load(data.to_vec());
});
