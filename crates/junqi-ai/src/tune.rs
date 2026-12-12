//! Cheap weight tuning: SPSA on paired self play.
//!
//! One iteration perturbs every knob up or down by a small factor, plays two
//! identical games per pair with the seats swapped, and moves the weights
//! along the sign of the result. Paired games are what makes this work: the
//! same two layouts are played twice, so most of the layout luck cancels.

use junqi_core::*;

use crate::arena::match_bots;
use crate::bot::PimcBot;
use crate::eval::Weights;

pub struct TuneCfg {
    pub iters: u32,
    /// Games per iteration; they are played in pairs.
    pub games: u32,
    pub depth: u32,
    pub samples: u32,
    pub map: MapKind,
    /// Relative step of each perturbation.
    pub c: f32,
    /// Learning rate at the start; it decays.
    pub alpha: f32,
}

impl Default for TuneCfg {
    fn default() -> Self {
        TuneCfg {
            iters: 30,
            games: 200,
            depth: 1,
            samples: 2,
            map: MapKind::Two,
            c: 0.15,
            alpha: 0.06,
        }
    }
}

pub struct TuneLog {
    pub iter: u32,
    pub score: f32,
    pub alpha: f32,
}

/// Returns the tuned weights. `on_iter` sees the score of every iteration.
pub fn spsa(
    base: Weights,
    cfg: &TuneCfg,
    seed: u64,
    mut on_iter: impl FnMut(&TuneLog),
) -> Weights {
    let mut w = base;
    let mut rng = Rng::new(seed);
    for iter in 0..cfg.iters {
        let mut sign = [0.0f32; Weights::KNOBS];
        let mut plus = w.clone();
        let mut minus = w.clone();
        for k in 0..Weights::KNOBS {
            let s = if rng.below(2) == 0 { 1.0 } else { -1.0 };
            sign[k] = s;
            let v = w.knob(k);
            plus.set_knob(k, v * (1.0 + cfg.c * s));
            minus.set_knob(k, v * (1.0 - cfg.c * s));
        }
        let mut a = PimcBot::new(seed + iter as u64 * 131, plus.clone(), cfg.depth, cfg.samples);
        let mut b = PimcBot::new(seed + iter as u64 * 131 + 17, minus.clone(), cfg.depth, cfg.samples);
        let st = match_bots(
            &mut a,
            &mut b,
            cfg.map,
            Visibility::Dark,
            cfg.games,
            seed + iter as u64 * 7,
            400,
        );
        let score = st.score_a();
        let alpha = cfg.alpha / (1.0 + iter as f32 / 20.0);
        for k in 0..Weights::KNOBS {
            let v = w.knob(k);
            let step = 1.0 + alpha * (score - 0.5) * sign[k];
            w.set_knob(k, v * step);
        }
        on_iter(&TuneLog {
            iter,
            score,
            alpha,
        });
    }
    w
}

/// Values in Rust source form, easy to paste into a preset.
pub fn to_source(w: &Weights) -> String {
    format!(
        "mat [{:.1}, {:.1}, {:.1}, {:.1}, {:.1}, {:.1}, {:.1}, {:.1}, {:.1}, {:.1}, {:.1}, {:.1}, {:.1}], \
         advance {:.2}, rail {:.2}, camp {:.2}, center {:.2}, hq_guard {:.2}, hanging {:.3}, flag_danger {:.1}, eng {:.2}",
        w.mat[0], w.mat[1], w.mat[2], w.mat[3], w.mat[4], w.mat[5], w.mat[6],
        w.mat[7], w.mat[8], w.mat[9], w.mat[10], w.mat[11], w.mat[12],
        w.advance, w.rail, w.camp, w.center, w.hq_guard, w.hanging, w.flag_danger, w.eng
    )
}
