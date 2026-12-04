//! The mix stage: loudness (LUFS, loudness range, true peak), peak to loudness, tonal balance and stereo width
//! (mix.rs), in the card's `extras["mix"]`.

use super::Ctx;
use crate::card::Card;

pub fn run(ctx: &mut Ctx, card: &mut Card) -> Result<(), String> {
    let mix = match ctx.mix.take() {
        Some(m) => m,
        None => crate::mix::Mix::measure(&ctx.y, ctx.sr as u32, 1).ok_or("no audio to measure")?,
    };
    card.extras.set("mix", mix.to_json());
    Ok(())
}
