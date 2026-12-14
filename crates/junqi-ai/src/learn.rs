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

use crate::belief::{collect_samples, BeliefModel, Sample, NFEAT};
use crate::bot::{Bot, PimcBot};
use crate::eval::Weights;

pub struct LearnCfg {
    pub games: u32,
    pub epochs: u32,
    pub lr: f32,
    pub depth: u32,
    pub samples: u32,
    pub seed: u64,
    pub map: MapKind,
    pub max_ply: u32,
    /// Write a checkpoint every N epochs (0 = only at the end). Epochs are
    /// cheap, so writing every one just adds needless I/O; a long run still
    /// gets resumable checkpoints every N epochs.
    pub checkpoint_every: u32,
}

impl Default for LearnCfg {
    fn default() -> Self {
        LearnCfg {
            games: 200,
            epochs: 60,
            lr: 0.3,
            depth: 1,
            samples: 2,
            seed: 12345,
            map: MapKind::Two,
            max_ply: 400,
            checkpoint_every: 20,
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

fn accuracy(model: &BeliefModel, xs: &[[f32; NFEAT]], ys: &[u8]) -> f32 {
    if ys.is_empty() {
        return 0.0;
    }
    let mut ok = 0usize;
    for (f, &label) in xs.iter().zip(ys.iter()) {
        let avail = [1u8; NUM_CODES];
        let p = model.posterior(f, &avail);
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
    let board = Arc::new(Board::new(cfg.map));
    let seats = if cfg.map == MapKind::Two {
        [true, false, true, false]
    } else {
        [true, true, true, true]
    };
    let mut all: Vec<Sample> = Vec::new();
    let w = Weights::default();
    for game in 0..cfg.games {
        let mut rng = Rng::new(cfg.seed + game as u64 * 104729);
        let mut g = Game::with_seats(board.clone(), Visibility::Dark, seats);
        let mut a = PimcBot::new(cfg.seed + game as u64, w.clone(), cfg.depth, cfg.samples);
        let mut b = PimcBot::new(cfg.seed + game as u64 + 999, w.clone(), cfg.depth, cfg.samples);
        let la = a.layout(&board, 0, &mut rng);
        let lb = b.layout(&board, 2, &mut rng);
        for &(n, c) in &la {
            g.force_place(0, n, c);
        }
        for &(n, c) in &lb {
            g.force_place(2, n, c);
        }
        while g.status == Status::Playing && g.ply < cfg.max_ply {
            let seat = g.turn;
            let mv = if seat == 0 {
                a.choose(&g, 0)
            } else if seat == 2 {
                b.choose(&g, 2)
            } else {
                None
            };
            match mv {
                Some(m) => {
                    g.apply(m);
                }
                None => break,
            }
        }
        collect_samples(&g, &mut all);
        if (game + 1) % 50 == 0 {
            on_log(&LearnLog {
                game: game + 1,
                samples: all.len(),
                epoch: 0,
                loss: 0.0,
                accuracy: 0.0,
            });
        }
    }

    let xs: Vec<[f32; NFEAT]> = all.iter().map(|s| s.f).collect();
    let ys: Vec<u8> = all.iter().map(|s| s.label).collect();
    let mut model = BeliefModel::new();
    let mut rng = Rng::new(cfg.seed ^ 0xABCD);
    let mut acc = 0.0f32;
    for epoch in 0..cfg.epochs {
        // Shuffle samples each epoch for SGD.
        let mut idx: Vec<usize> = (0..xs.len()).collect();
        rng.shuffle(&mut idx);
        let mut loss = 0.0f32;
        let batch = 64usize.max(1);
        for chunk in idx.chunks(batch) {
            let bx: Vec<[f32; NFEAT]> = chunk.iter().map(|&i| xs[i]).collect();
            let by: Vec<u8> = chunk.iter().map(|&i| ys[i]).collect();
            loss += model.train_step(&bx, &by, cfg.lr);
        }
        acc = accuracy(&model, &xs, &ys);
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
}
