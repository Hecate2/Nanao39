//! Self-play training for the move prior and the value net.
//!
//! One pass over self-play games produces both data sets:
//!
//! - for every decision, the candidates the engine searched and the move it
//!   picked. Fit a conditional-logit model to rank candidates the way the
//!   engine does, but with the noise averaged out;
//! - for every position, the team that was to move and the final result. Fit a
//!   logistic model for P(win) — Monte-Carlo value learning.
//!
//! Games are independent, so collection is spread over the cores. Training is
//! single threaded and tiny (a few million multiply-adds).

use std::sync::Arc;

use junqi_core::*;

use crate::bot::{Bot, PimcBot};
use crate::eval::Weights;
use crate::net::{
    move_features, position_features, value_features, MovePrior, ValueNet, MFEAT, V2FEAT, VFEAT,
};

pub struct TrainCfg {
    pub games: u32,
    pub seed: u64,
    pub map: MapKind,
    pub depth: u32,
    pub samples: u32,
    pub max_ply: u32,
    pub epochs: u32,
    pub lr: f32,
    pub l2: f32,
    /// Candidate moves kept per decision (the chosen move plus a random
    /// subset). Conditional logit only needs a subset; this bounds memory.
    pub cands: usize,
    /// Hard cap on decisions collected per worker. This is only a memory
    /// guard: when it is reached the worker stops recording, so the tail of
    /// that worker's games contributes nothing. The run documented in
    /// docs/AI.md (800 games, 14 workers) hits it exactly, which is why it
    /// reports 70k decisions rather than all of them.
    pub cap: usize,
    /// Cap on value positions per worker (same caveat).
    pub vcap: usize,
}

impl Default for TrainCfg {
    fn default() -> Self {
        TrainCfg {
            games: 800,
            seed: 20241214,
            map: MapKind::Two,
            depth: 2,
            samples: 4,
            max_ply: 400,
            epochs: 6,
            lr: 0.05,
            l2: 1e-4,
            cands: 12,
            cap: 5000,
            vcap: 5000,
        }
    }
}

pub struct TrainStats {
    pub decisions: usize,
    pub values: usize,
    /// Share of decisions whose chosen move the prior also ranks first.
    pub policy_hit: f32,
    pub value_loss: f32,
    pub value_acc: f32,
    pub value_val_loss: f32,
    pub value_val_acc: f32,
}

pub struct Decision {
    pub feats: Vec<[f32; MFEAT]>,
    pub chosen: usize,
}

struct Batch {
    decisions: Vec<Decision>,
    /// (features, moving team). The label is filled in when the game ends.
    values: Vec<([f32; VFEAT], u8)>,
}

fn worker(cfg: &TrainCfg, first: u32, count: u32, w: &Weights) -> Batch {
    let board = Arc::new(Board::new(cfg.map));
    let seats: [bool; 4] = if cfg.map == MapKind::Two {
        [true, false, true, false]
    } else {
        [true; 4]
    };
    let mut out = Batch {
        decisions: Vec::new(),
        values: Vec::new(),
    };
    let mut pick = Rng::new(cfg.seed ^ 0x5EED);
    // Two-player map: seats 0 and 2. Four-player map: all four seats.
    let seat_list: &[u8] = if cfg.map == MapKind::Two { &[0, 2] } else { &[0, 1, 2, 3] };
    for k in 0..count {
        let gi = first + k;
        let mut g = Game::with_seats(board.clone(), Visibility::Dark, seats);
        let mut rng = Rng::new(cfg.seed ^ (gi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut bots: Vec<Box<dyn Bot>> = (0..seat_list.len())
            .map(|i| {
                let mut b = PimcBot::new(
                    cfg.seed + gi as u64 * 8 + i as u64,
                    w.clone(),
                    cfg.depth,
                    cfg.samples,
                );
                b.threads = 1;
                Box::new(b) as Box<dyn Bot>
            })
            .collect();
        for (k, &s) in seat_list.iter().enumerate() {
            for (n, c) in bots[k].layout(&board, s, &mut rng) {
                g.force_place(s, n, c);
            }
        }
        let mark = out.values.len();
        while g.status == Status::Playing && g.ply < cfg.max_ply {
            let seat = g.turn;
            let bi = seat_list.iter().position(|&s| s == seat).unwrap_or(0);
            let mv = match bots[bi].choose(&g, seat) {
                Some(m) => m,
                None => break,
            };
            let team = g.teams[seat as usize];
            if out.values.len() < cfg.vcap {
                out.values.push((position_features(&g, team, w), team));
            }
            // Generate the move list only when it is needed for a recorded
            // decision; the bot already generated its own copy. Once the cap
            // is reached this saves a Game clone and a move generation per
            // ply.
            if out.decisions.len() < cfg.cap {
                let moves = g.moves_for(seat);
                if moves.len() > 1 {
                    let chosen = moves
                        .iter()
                        .position(|m| m.from == mv.from && m.to == mv.to)
                        .unwrap_or(0);
                    out.decisions
                        .push(decision(&g, seat, &moves, chosen, cfg.cands, &mut pick));
                }
            }
            g.apply(mv);
        }
        match g.status {
            Status::Finished { winner } => {
                for e in out.values[mark..].iter_mut() {
                    e.1 = (e.1 == winner) as u8;
                }
            }
            // No outcome: an unfinished game teaches nothing about values.
            _ => out.values.truncate(mark),
        }
    }
    out
}

/// The chosen move plus a random subset of the other candidates.
fn decision(g: &Game, seat: u8, moves: &[Mv], chosen: usize, want: usize, rng: &mut Rng) -> Decision {
    if moves.len() <= want {
        return Decision {
            feats: moves.iter().map(|&m| move_features(g, seat, m)).collect(),
            chosen,
        };
    }
    let mut idx: Vec<usize> = (0..moves.len()).filter(|&i| i != chosen).collect();
    rng.shuffle(&mut idx);
    idx.truncate(want.saturating_sub(1));
    idx.insert(0, chosen);
    Decision {
        feats: idx.iter().map(|&i| move_features(g, seat, moves[i])).collect(),
        chosen: 0,
    }
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn logit(net: &ValueNet, f: &[f32; VFEAT]) -> f32 {
    (0..VFEAT).map(|k| net.w[k] * f[k]).sum()
}

fn evaluate(net: &ValueNet, all: &[([f32; VFEAT], f32)], idx: &[usize]) -> (f32, f32) {
    if idx.is_empty() {
        return (0.0, 0.0);
    }
    let mut loss = 0.0f32;
    let mut ok = 0usize;
    for &i in idx {
        let (f, y) = &all[i];
        let p = sigmoid(logit(net, f));
        loss -= y * (p + 1e-9).ln() + (1.0 - y) * (1.0 - p + 1e-9).ln();
        ok += ((p >= 0.5) == (*y >= 0.5)) as usize;
    }
    (loss / idx.len() as f32, ok as f32 / idx.len() as f32)
}

/// Positions with their final outcome, from PIMC self-play, for training the
/// deep value net. One sample per ply: the label is whether the moving team
/// won, so the net is fitted on the same distribution it is used on (every
/// stage of the game), which is the Ataraxos/DeepJunqi lesson applied to the
/// value head rather than the belief head.
pub fn value_dataset(cfg: &TrainCfg, limit: usize) -> Vec<([f32; V2FEAT], f32)> {
    let w = Weights::default();
    let threads = crate::progress::cores().max(1) as u32;
    let per = cfg.games.div_ceil(threads).max(1);
    let per_thread = limit.div_ceil(threads as usize).max(1);
    let mut out: Vec<([f32; V2FEAT], f32)> = Vec::new();
    std::thread::scope(|sc| {
        let mut hs = Vec::new();
        let mut first = 0u32;
        while first < cfg.games {
            let count = per.min(cfg.games - first);
            let w = w.clone();
            let cfg = cfg;
            hs.push(sc.spawn(move || value_worker(cfg, first, count, per_thread, &w)));
            first += count;
        }
        for h in hs {
            out.extend(h.join().expect("value worker"));
        }
    });
    out
}

fn value_worker(
    cfg: &TrainCfg,
    first: u32,
    count: u32,
    cap: usize,
    w: &Weights,
) -> Vec<([f32; V2FEAT], f32)> {
    let board = Arc::new(Board::new(cfg.map));
    let seats: [bool; 4] = if cfg.map == MapKind::Two {
        [true, false, true, false]
    } else {
        [true; 4]
    };
    let seat_list: &[u8] = if cfg.map == MapKind::Two {
        &[0, 2]
    } else {
        &[0, 1, 2, 3]
    };
    let mut out: Vec<([f32; V2FEAT], f32)> = Vec::with_capacity(cap);
    for k in 0..count {
        if out.len() >= cap {
            break;
        }
        let gi = first + k;
        let mut g = Game::with_seats(board.clone(), Visibility::Dark, seats);
        let mut rng = Rng::new(cfg.seed ^ (gi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut bots: Vec<Box<dyn Bot>> = (0..seat_list.len())
            .map(|i| {
                let mut b = PimcBot::new(
                    cfg.seed + gi as u64 * 8 + i as u64,
                    w.clone(),
                    cfg.depth,
                    cfg.samples,
                );
                b.threads = 1;
                Box::new(b) as Box<dyn Bot>
            })
            .collect();
        for (k, &s) in seat_list.iter().enumerate() {
            for (n, c) in bots[k].layout(&board, s, &mut rng) {
                g.force_place(s, n, c);
            }
        }
        let mark = out.len();
        while g.status == Status::Playing && g.ply < cfg.max_ply && out.len() < cap {
            let seat = g.turn;
            let team = g.teams[seat as usize];
            out.push((value_features(&g, team, w), team as f32));
            let bi = seat_list.iter().position(|&s| s == seat).unwrap_or(0);
            match bots[bi].choose(&g, seat) {
                Some(m) => {
                    g.apply(m);
                }
                None => break,
            }
        }
        match g.status {
            Status::Finished { winner } => {
                for e in out[mark..].iter_mut() {
                    e.1 = if e.1 as u8 == winner { 1.0 } else { 0.0 };
                }
            }
            _ => out.truncate(mark),
        }
    }
    out
}

pub fn train_from_selfplay(
    cfg: &TrainCfg,
    mut on_log: impl FnMut(&str),
) -> (MovePrior, ValueNet, TrainStats) {
    let w = Weights::default();
    let threads = crate::progress::cores().max(1) as u32;
    let per = cfg.games.div_ceil(threads).max(1);
    let mut batches: Vec<Batch> = Vec::new();
    std::thread::scope(|sc| {
        let mut hs = Vec::new();
        let mut first = 0u32;
        while first < cfg.games {
            let count = per.min(cfg.games - first);
            let w = w.clone();
            hs.push((first, sc.spawn(move || worker(cfg, first, count, &w))));
            first += count;
        }
        for (_, h) in hs {
            batches.push(h.join().expect("train worker"));
        }
    });
    let mut decisions: Vec<Decision> = Vec::new();
    let mut values: Vec<([f32; VFEAT], f32)> = Vec::new();
    for b in batches {
        decisions.extend(b.decisions);
        // `values` holds 1 for "the moving team won", 0 otherwise.
        for (f, lab) in b.values {
            values.push((f, lab as f32));
        }
    }
    on_log(&format!(
        "collected {} decisions, {} positions",
        decisions.len(),
        values.len()
    ));

    // ---- policy: conditional logit over the candidates of each decision ----
    let mut prior = MovePrior::new();
    let mut rng = Rng::new(cfg.seed ^ 0xA11CE);
    let mut order: Vec<usize> = (0..decisions.len()).collect();
    for epoch in 0..cfg.epochs {
        let lr = cfg.lr * (1.0 - epoch as f32 / cfg.epochs.max(1) as f32).max(0.15);
        rng.shuffle(&mut order);
        let mut loss = 0.0f32;
        let mut hit = 0usize;
        for &i in order.iter() {
            let d = &decisions[i];
            let (l, ok) = prior.train_choice(&d.feats, d.chosen, lr, cfg.l2);
            loss += l;
            hit += ok as usize;
        }
        if !decisions.is_empty() {
            on_log(&format!(
                "  policy epoch {:>2}  loss {:.4}  hit {:.3}",
                epoch + 1,
                loss / decisions.len() as f32,
                hit as f32 / decisions.len() as f32
            ));
        }
    }
    let mut policy_hit = 0usize;
    for d in &decisions {
        let mut best = 0usize;
        for j in 1..d.feats.len() {
            if prior.logit(&d.feats[j]) > prior.logit(&d.feats[best]) {
                best = j;
            }
        }
        policy_hit += (best == d.chosen) as usize;
    }

    // ---- value: logistic regression on the final results ----
    let mut net = ValueNet::new();
    let mut order: Vec<usize> = (0..values.len()).collect();
    rng.shuffle(&mut order);
    let split = order.len() * 9 / 10;
    let (train, val) = order.split_at(split);
    let val: Vec<usize> = val.to_vec();
    let rounds = (cfg.epochs * 10).max(1);
    for epoch in 0..rounds {
        let lr = cfg.lr * 4.0 * (1.0 - epoch as f32 / rounds as f32).max(0.1);
        let mut loss = 0.0f32;
        for &i in train {
            let (l, _) = net.train_one(&values[i].0, values[i].1, lr, 1e-5);
            loss += l;
        }
        if epoch % 10 == 9 || epoch + 1 == rounds {
            let (vl, va) = evaluate(&net, &values, &val);
            on_log(&format!(
                "  value epoch {:>3}  train loss {:.4}  val loss {:.4}  val acc {:.3}",
                epoch + 1,
                loss / train.len().max(1) as f32,
                vl,
                va
            ));
        }
    }
    let (val_loss, val_acc) = evaluate(&net, &values, &val);
    let (loss_all, acc_all) = evaluate(&net, &values, &order);
    let stats = TrainStats {
        decisions: decisions.len(),
        values: values.len(),
        policy_hit: policy_hit as f32 / decisions.len().max(1) as f32,
        value_loss: loss_all,
        value_acc: acc_all,
        value_val_loss: val_loss,
        value_val_acc: val_acc,
    };
    (prior, net, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_selfplay_run_learns_something() {
        let cfg = TrainCfg {
            games: 4,
            depth: 1,
            samples: 1,
            epochs: 1,
            max_ply: 60,
            cands: 6,
            ..Default::default()
        };
        let (prior, value, st) = train_from_selfplay(&cfg, |_| {});
        assert!(prior.trained && value.trained);
        assert!(st.decisions > 0, "no decisions");
        assert!(st.values > 0, "no positions");
        assert!(MovePrior::load(&prior.save()).is_some());
        assert!(ValueNet::load(&value.save()).is_some());
    }
}
