//! Cheap weight tuning: hill climbing with self play.
//!
//! Each round mutates one or two knobs, plays a short match against the
//! current best weights, and keeps the change when the challenger does not
//! lose. No GPU, little CPU.

use junqi_core::*;

use crate::arena::match_bots;
use crate::bot::PimcBot;
use crate::eval::Weights;

pub struct TrainCfg {
    pub rounds: u32,
    pub games: u32,
    pub depth: u32,
    pub samples: u32,
    pub map: MapKind,
}

impl Default for TrainCfg {
    fn default() -> Self {
        TrainCfg {
            rounds: 30,
            games: 6,
            depth: 2,
            samples: 2,
            map: MapKind::Two,
        }
    }
}

pub struct RoundLog {
    pub round: u32,
    pub score: f32,
    pub accepted: bool,
    pub best_score: f32,
}

pub fn hill_climb(
    base: Weights,
    cfg: &TrainCfg,
    seed: u64,
    mut on_round: impl FnMut(&RoundLog),
) -> (Weights, Vec<RoundLog>) {
    let mut best = base;
    let mut best_score = 0.5f32;
    let mut log = Vec::new();
    let mut rng = Rng::new(seed);
    for round in 0..cfg.rounds {
        let mut cand = best.clone();
        let knobs = 1 + (round % 2);
        for _ in 0..knobs {
            let k = rng.below(Weights::KNOBS as u32) as usize;
            let cur = cand.knob(k);
            let factor = 0.85 + (rng.below(1000) as f32 / 1000.0) * 0.33;
            cand.set_knob(k, cur * factor);
        }
        let mut a = PimcBot::new(seed + round as u64 * 31, best.clone(), cfg.depth, cfg.samples);
        let mut b = PimcBot::new(
            seed + round as u64 * 31 + 7,
            cand.clone(),
            cfg.depth,
            cfg.samples,
        );
        let st = match_bots(&mut a, &mut b, cfg.map, Visibility::Dark, cfg.games, seed + round as u64, 400);
        let score = st.score_a();
        // Strict win condition: a 50 % round is noise, not progress.
        let accepted = score > 0.5;
        if accepted {
            best = cand;
            best_score = score;
        }
        let entry = RoundLog {
            round,
            score,
            accepted,
            best_score,
        };
        on_round(&entry);
        log.push(entry);
    }
    (best, log)
}
