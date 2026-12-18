//! Train the hidden-piece belief model from self-play.
//!
//! The engine plays games against itself (both sides PIMC). When a game ends,
//! every piece's true identity is known; `belief::collect_samples` turns the
//! public history into labeled samples. A multinomial logistic model is then
//! fit by SGD. This is supervised learning on self-generated data — the same
//! loop as policy distillation / expert iteration, applied to the *belief*
//! rather than the move policy. CPU only, no dependencies.

use std::sync::Arc;

use junqi_core::*;

use crate::belief::{
    collect_present_samples, collect_samples, BeliefModel, Sample, ALL_CODES_MASK, NFEAT,
};
use crate::bot::{Bot, LayoutPool, PimcBot};
use crate::eval::Weights;

#[derive(Clone)]
pub struct LearnCfg {
    pub games: u32,
    pub epochs: u32,
    pub lr: f32,
    pub depth: u32,
    pub samples: u32,
    /// Hidden width of the belief model (0 = linear softmax).
    pub hidden: usize,
    pub seed: u64,
    pub map: MapKind,
    pub max_ply: u32,
    /// Collect samples every N plies during self-play (0 = only at the end).
    /// Ataraxos/DeepJunqi train the belief model on every position of the
    /// final policy's trajectories; end-only sampling sees just survivors.
    pub every: u32,
    /// Write a checkpoint every N epochs (0 = only at the end). Epochs are
    /// cheap, so writing every one just adds needless I/O; a long run still
    /// gets resumable checkpoints every N epochs.
    pub checkpoint_every: u32,
    /// Optional human four-player layout pool used during self-play. When set,
    /// each seat uses a pool template with probability `layout_mix`, otherwise
    /// the default flag-defending generator.
    pub layout_pool: Option<Arc<LayoutPool>>,
    pub layout_mix: f32,
}

impl Default for LearnCfg {
    fn default() -> Self {
        LearnCfg {
            games: 200,
            epochs: 60,
            lr: 0.3,
            depth: 1,
            samples: 2,
            hidden: 0,
            seed: 12345,
            map: MapKind::Two,
            max_ply: 400,
            every: 0,
            checkpoint_every: 20,
            layout_pool: None,
            layout_mix: 0.0,
        }
    }
}

pub struct LearnLog {
    pub game: u32,
    pub samples: usize,
    pub epoch: u32,
    pub loss: f32,
    pub accuracy: f32,
}

fn accuracy(model: &BeliefModel, xs: &[[f32; NFEAT]], ys: &[u8], masks: &[u16]) -> f32 {
    if ys.is_empty() {
        return 0.0;
    }
    let mut ok = 0usize;
    for (i, (f, &label)) in xs.iter().zip(ys.iter()).enumerate() {
        let mask = masks.get(i).copied().unwrap_or(ALL_CODES_MASK);
        let p = model.posterior_mask(f, mask);
        let mut best = 0usize;
        for c in 1..NUM_CODES {
            if p[c] > p[best] {
                best = c;
            }
        }
        if best == label as usize {
            ok += 1;
        }
    }
    ok as f32 / ys.len() as f32
}

/// Play one self-play game and collect its labeled samples. Each game has its
/// own RNG streams, so games are independent and can run on any thread; the
/// samples and the bot decisions are the same as in a serial run.
///
/// Two-player games seat bots at 0 and 2 as before (same seeds and layout
/// order, so existing training runs reproduce). Four-player team games seat
/// one bot per active seat; before this fix only seats 0 and 2 had pieces and
/// on the four-player board those are teammates, so no real team game was
/// ever played.
/// Let a self-play bot sample from the configured human layout pool with
/// probability `layout_mix`. Uses the game RNG, so layouts stay deterministic.
pub(crate) fn attach_layout(cfg: &LearnCfg, bot: &mut PimcBot, rng: &mut Rng) {
    if cfg.layout_mix > 0.0 {
        if let Some(pool) = &cfg.layout_pool {
            if rng.unit() < cfg.layout_mix {
                bot.layout_pool = Some(pool.clone());
                bot.layout_pool_two = cfg.map == MapKind::Two;
            }
        }
    }
}

fn selfplay_one(
    cfg: &LearnCfg,
    board: &Arc<Board>,
    seats: [bool; 4],
    w: &Weights,
    gi: u32,
) -> Vec<Sample> {
    let mut rng = Rng::new(cfg.seed + gi as u64 * 104729);
    let mut g = Game::with_seats(board.clone(), Visibility::Dark, seats);
    let mut bots: [Option<PimcBot>; 4] = std::array::from_fn(|p| {
        if !seats[p] {
            return None;
        }
        let off = match p {
            0 => 0,
            1 => 500,
            2 => 999,
            _ => 1500,
        };
        let mut bot = PimcBot::new(
            cfg.seed + gi as u64 + off,
            w.clone(),
            cfg.depth,
            cfg.samples,
        );
        // The games themselves run in parallel, so one bot must stay single
        // threaded.
        bot.threads = 1;
        attach_layout(cfg, &mut bot, &mut rng);
        Some(bot)
    });
    for p in 0..4usize {
        if let Some(bot) = bots[p].as_mut() {
            let layout = bot.layout(board, p as u8, &mut rng);
            for &(n, c) in &layout {
                g.force_place(p as u8, n, c);
            }
        }
    }
    let mut out = Vec::new();
    while g.status == Status::Playing && g.ply < cfg.max_ply {
        if cfg.every > 0 && g.ply % cfg.every == 0 {
            collect_present_samples(&g, &mut out);
        }
        let seat = g.turn as usize;
        let Some(bot) = bots[seat].as_mut() else {
            break;
        };
        match bot.choose(&g, seat as u8) {
            Some(m) => {
                g.apply(m);
            }
            None => break,
        }
    }
    // End position is collected once; unlike the old end-only path, midgame
    // samples above are kept even if a long game hits max_ply.
    if g.status != Status::Playing {
        collect_samples(&g, &mut out);
    }
    out
}

/// Generate training samples from self-play games `first..first+count`, in
/// parallel across the cores. Sample order is game order, so a run is
/// reproducible regardless of thread scheduling.
pub fn selfplay_samples(
    cfg: &LearnCfg,
    first: u32,
    count: u32,
    mut on_progress: impl FnMut(u32, usize),
) -> Vec<Sample> {
    if count == 0 {
        return Vec::new();
    }
    let board = Arc::new(Board::new(cfg.map));
    let seats = if cfg.map == MapKind::Two {
        [true, false, true, false]
    } else {
        [true, true, true, true]
    };
    let w = Weights::default();
    let threads = crate::progress::cores().max(1);
    let chunk = (threads * 8).max(200).min(count as usize);
    let mut all: Vec<Sample> = Vec::new();
    let mut game = first;
    let end_all = first + count;
    while game < end_all {
        let end = (game as usize + chunk).min(end_all as usize) as u32;
        let n = (end - game) as usize;
        let next = std::sync::atomic::AtomicU32::new(game);
        let part: Vec<(u32, Vec<Sample>)> = std::thread::scope(|sc| {
            let workers = threads.min(n).max(1);
            let next = &next;
            let mut hs = Vec::new();
            for _ in 0..workers {
                let board = board.clone();
                let w = w.clone();
                hs.push(sc.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let gi = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if gi >= end {
                            break;
                        }
                        local.push((gi, selfplay_one(cfg, &board, seats, &w, gi)));
                    }
                    local
                }));
            }
            let mut out = Vec::with_capacity(n);
            for h in hs {
                out.extend(h.join().expect("learn worker"));
            }
            out.sort_by_key(|(gi, _)| *gi);
            out
        });
        for (gi, samples) in part {
            all.extend(samples);
            on_progress(gi + 1, all.len());
        }
        game = end;
    }
    all
}

/// Accuracy of a trained model on fresh self-play games (disjoint seeds).
pub fn eval_belief(cfg: &LearnCfg, model: &BeliefModel, games: u32) -> (f32, usize) {
    let mut vcfg = cfg.clone();
    vcfg.seed ^= 0x9E37_79B9_7F4A_7C15;
    let samples = selfplay_samples(&vcfg, 0, games, |_, _| {});
    let ys: Vec<u8> = samples.iter().map(|s| s.label).collect();
    let xs: Vec<[f32; NFEAT]> = samples.iter().map(|s| s.f).collect();
    let masks: Vec<u16> = samples.iter().map(|s| s.mask).collect();
    (accuracy(model, &xs, &ys, &masks), xs.len())
}

/// Play self-play games, collect labeled samples, train the model. Reports
/// progress once per epoch. Returns the trained model.
pub fn learn_belief(
    cfg: &LearnCfg,
    on_log: impl FnMut(&LearnLog),
) -> (BeliefModel, Vec<Sample>) {
    learn_belief_to(cfg, None, on_log)
}

/// Same, but writes a checkpoint to `save` every `cfg.checkpoint_every` epochs
/// (and once at the end), so a long run can be stopped without losing much work.
pub fn learn_belief_to(
    cfg: &LearnCfg,
    save: Option<&str>,
    mut on_log: impl FnMut(&LearnLog),
) -> (BeliefModel, Vec<Sample>) {
    let all = selfplay_samples(cfg, 0, cfg.games, &mut |game, total| {
        if game % 50 == 0 {
            on_log(&LearnLog {
                game: game as u32,
                samples: total,
                epoch: 0,
                loss: 0.0,
                accuracy: 0.0,
            });
        }
    });

    let xs: Vec<[f32; NFEAT]> = all.iter().map(|s| s.f).collect();
    let ys: Vec<u8> = all.iter().map(|s| s.label).collect();
    let masks: Vec<u16> = all.iter().map(|s| s.mask).collect();
    let mut model = if cfg.hidden > 0 {
        BeliefModel::new_mlp(cfg.hidden, cfg.seed ^ 0x1234)
    } else {
        BeliefModel::new()
    };
    let mut rng = Rng::new(cfg.seed ^ 0xABCD);
    let mut acc = 0.0f32;
    let batch = 64usize.max(1);
    let mut idx: Vec<usize> = (0..xs.len()).collect();
    let mut bx: Vec<[f32; NFEAT]> = Vec::with_capacity(batch);
    let mut by: Vec<u8> = Vec::with_capacity(batch);
    let mut bm: Vec<u16> = Vec::with_capacity(batch);
    for epoch in 0..cfg.epochs {
        // Shuffle samples each epoch for SGD (from the identity order, as a
        // fresh index list would be).
        for (i, v) in idx.iter_mut().enumerate() {
            *v = i;
        }
        rng.shuffle(&mut idx);
        let mut loss = 0.0f32;
        for chunk in idx.chunks(batch) {
            bx.clear();
            by.clear();
            bm.clear();
            bx.extend(chunk.iter().map(|&i| xs[i]));
            by.extend(chunk.iter().map(|&i| ys[i]));
            bm.extend(chunk.iter().map(|&i| masks[i]));
            loss += model.train_step_masked(&bx, &by, &bm, cfg.lr);
        }
        acc = accuracy(&model, &xs, &ys, &masks);
        let last = epoch + 1 == cfg.epochs;
        if let Some(path) = save {
            if cfg.checkpoint_every > 0 && ((epoch + 1) % cfg.checkpoint_every == 0 || last) {
                let _ = std::fs::write(path, model.save());
            }
        }
        if epoch % 10 == 0 || last {
            on_log(&LearnLog {
                game: cfg.games,
                samples: xs.len(),
                epoch: epoch + 1,
                loss: loss / ((xs.len() + batch - 1) / batch).max(1) as f32,
                accuracy: acc,
            });
        }
    }
    on_log(&LearnLog {
        game: cfg.games,
        samples: xs.len(),
        epoch: cfg.epochs,
        loss: 0.0,
        accuracy: acc,
    });
    (model, all)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_training_run() {
        let cfg = LearnCfg {
            games: 4,
            epochs: 3,
            depth: 1,
            samples: 1,
            ..Default::default()
        };
        let (model, samples) = learn_belief(&cfg, |_| {});
        assert!(model.trained);
        assert!(!samples.is_empty(), "self-play should yield labeled samples");
    }

    #[test]
    fn midgame_sampling_collects_more_positions() {
        let base = LearnCfg {
            games: 2,
            epochs: 1,
            depth: 1,
            samples: 1,
            map: MapKind::Four,
            seed: 99,
            ..Default::default()
        };
        let end = selfplay_samples(&base, 0, base.games, |_, _| {});
        let mid = selfplay_samples(
            &LearnCfg { every: 10, ..base.clone() },
            0,
            base.games,
            |_, _| {},
        );
        assert!(
            mid.len() > end.len(),
            "midgame sampling should add positions: mid={} end={}",
            mid.len(),
            end.len()
        );
    }

    #[test]
    fn four_player_selfplay_plays_a_real_game() {
        let cfg = LearnCfg {
            games: 4,
            epochs: 1,
            depth: 1,
            samples: 1,
            map: MapKind::Four,
            ..Default::default()
        };
        let samples = selfplay_samples(&cfg, 0, cfg.games, |_, _| {});
        assert!(!samples.is_empty(), "four-player self-play should yield samples");
        // Before the fix only seats 0/2 were laid out (as teammates) and the
        // game ended immediately with both untouched layouts: ~48 samples per
        // game. Real four-player games end with many fewer survivors.
        assert!(
            samples.len() < 160,
            "expected real four-player games, got {} samples",
            samples.len()
        );
    }
}
