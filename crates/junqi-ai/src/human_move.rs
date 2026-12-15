//! Train and evaluate the linear move prior on extracted human games.
//!
//! Every human action is replayed through the engine (`HumanRecord::drive_game`)
//! so the feature extractor sees exactly the public state a bot would see at
//! that decision (own pieces visible, enemy identities only where public).
//! The chosen human move is contrasted against a deterministic sample of the
//! other legal moves with the same conditional-logit objective used by
//! self-play training. Evaluation is top-1 over *all* legal moves on a held-out
//! set of games, which is stricter than the candidate-subset training hit.

use std::sync::Arc;

use junqi_core::*;

use crate::net::{move_features, MovePrior, MFEAT};

pub struct HumanDecision {
    pub feats: Vec<[f32; MFEAT]>,
    /// Index into `feats`; always 0 because the chosen move is stored first.
    pub chosen: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct EvalStats {
    pub games: usize,
    pub decisions: usize,
    pub legal_moves: usize,
    pub top1: usize,
    pub logloss: f64,
}

impl EvalStats {
    pub fn top1_rate(&self) -> f32 {
        if self.decisions == 0 {
            0.0
        } else {
            self.top1 as f32 / self.decisions as f32
        }
    }
    pub fn mean_legal(&self) -> f32 {
        if self.decisions == 0 {
            0.0
        } else {
            self.legal_moves as f32 / self.decisions as f32
        }
    }
    pub fn mean_logloss(&self) -> f32 {
        if self.decisions == 0 {
            0.0
        } else {
            (self.logloss / self.decisions as f64) as f32
        }
    }
}

/// Collect training decisions from records, capped at `max_decisions`
/// (`0` = unlimited). The chosen move is always index 0; remaining slots are
/// deterministic random draws from the other legal moves, up to `cands`.
pub fn collect_human_decisions(
    board: &Arc<Board>,
    records: &[HumanRecord],
    cands: usize,
    seed: u64,
    max_decisions: usize,
) -> Result<Vec<HumanDecision>, String> {
    let cands = cands.max(2);
    let mut out = Vec::new();
    let mut dec_id = 0u64;
    for rec in records {
        let mut g = Game::with_seats(board.clone(), Visibility::Dark, [true; 4]);
        rec.drive_game(&mut g, |g, seat, mv| {
            if max_decisions != 0 && out.len() >= max_decisions {
                return;
            }
            let legal = g.moves_for(seat);
            if legal.len() <= 1 {
                return;
            }
            let chosen = match legal.iter().position(|&m| m == mv) {
                Some(i) => i,
                None => return,
            };
            let mut feats = Vec::with_capacity(cands.min(legal.len()));
            feats.push(move_features(g, seat, mv));
            if legal.len() <= cands {
                for (i, &m) in legal.iter().enumerate() {
                    if i != chosen {
                        feats.push(move_features(g, seat, m));
                    }
                }
            } else {
                let mut rng = Rng::new(seed ^ dec_id.wrapping_mul(0x9E3779B97F4A7C15));
                let mut pool: Vec<usize> = (0..legal.len()).filter(|&i| i != chosen).collect();
                // Partial Fisher-Yates: select cands-1 distinct distractors.
                for k in 0..(cands - 1) {
                    let j = k + rng.below((pool.len() - k) as u32) as usize;
                    pool.swap(k, j);
                    feats.push(move_features(g, seat, legal[pool[k]]));
                }
            }
            out.push(HumanDecision { feats, chosen: 0 });
            dec_id += 1;
        })?;
    }
    Ok(out)
}

pub fn train_human_prior(
    decisions: &[HumanDecision],
    epochs: u32,
    lr: f32,
    l2: f32,
    seed: u64,
    mut log: impl FnMut(&str),
) -> MovePrior {
    let mut prior = MovePrior::new();
    if decisions.is_empty() {
        return prior;
    }
    let mut rng = Rng::new(seed);
    let mut order: Vec<usize> = (0..decisions.len()).collect();
    for epoch in 0..epochs {
        let lr_e = lr * (1.0 - epoch as f32 / epochs.max(1) as f32).max(0.15);
        rng.shuffle(&mut order);
        let mut loss = 0.0f32;
        let mut hit = 0usize;
        for &i in order.iter() {
            let d = &decisions[i];
            let (l, ok) = prior.train_choice(&d.feats, d.chosen, lr_e, l2);
            loss += l;
            hit += ok as usize;
        }
        if epoch + 1 == epochs || (epoch + 1) % 5 == 0 {
            log(&format!(
                "  human policy epoch {:>3}  loss {:.4}  cand-hit {:.3}",
                epoch + 1,
                loss / decisions.len() as f32,
                hit as f32 / decisions.len() as f32
            ));
        }
    }
    prior
}

/// Evaluate `prior` top-1 over every legal move on all moves of `records`.
pub fn evaluate_human_prior(
    board: &Arc<Board>,
    records: &[HumanRecord],
    prior: &MovePrior,
) -> Result<EvalStats, String> {
    let mut st = EvalStats::default();
    for rec in records {
        let mut g = Game::with_seats(board.clone(), Visibility::Dark, [true; 4]);
        let mut has_move = false;
        rec.drive_game(&mut g, |g, seat, mv| {
            let legal = g.moves_for(seat);
            if legal.len() <= 1 {
                return;
            }
            has_move = true;
            let chosen = match legal.iter().position(|&m| m == mv) {
                Some(i) => i,
                None => return,
            };
            let scores: Vec<f32> = legal
                .iter()
                .map(|&m| move_features(g, seat, m))
                .map(|f| prior.logit(&f))
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f64;
            for &s in &scores {
                sum += ((s - max) as f64).exp();
            }
            let mut best = 0usize;
            for j in 1..scores.len() {
                if scores[j] > scores[best] {
                    best = j;
                }
            }
            st.decisions += 1;
            st.legal_moves += scores.len();
            if best == chosen {
                st.top1 += 1;
            }
            st.logloss += -((scores[chosen] - max) as f64) + sum.ln();
        })?;
        if has_move {
            st.games += 1;
        }
    }
    Ok(st)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn sample_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/human/sggame")
    }

    #[test]
    fn trains_human_prior_on_local_corpus() {
        let dir = sample_dir();
        if !dir.exists() {
            return;
        }
        let mut paths: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("txt"))
            .collect();
        paths.sort();
        let records: Vec<HumanRecord> = paths
            .iter()
            .take(80)
            .map(|p| HumanRecord::parse(&std::fs::read(p).unwrap()).unwrap())
            .collect();
        let board = Arc::new(Board::new(MapKind::Four));
        let decisions = collect_human_decisions(&board, &records, 8, 7, 5000).unwrap();
        assert!(!decisions.is_empty());
        for d in &decisions {
            assert_eq!(d.chosen, 0);
            assert!(d.feats.len() >= 2 && d.feats.len() <= 8);
            assert!(d.feats.iter().all(|f| f.iter().all(|x| x.is_finite())));
        }
        let prior = train_human_prior(&decisions, 4, 0.05, 1e-4, 7, |_| {});
        assert!(prior.trained);
        let test: Vec<HumanRecord> = paths
            .iter()
            .skip(80)
            .take(10)
            .map(|p| HumanRecord::parse(&std::fs::read(p).unwrap()).unwrap())
            .collect();
        let st = evaluate_human_prior(&board, &test, &prior).unwrap();
        assert!(st.decisions > 0);
        assert!(st.top1_rate() >= 0.0 && st.top1_rate() <= 1.0);
        assert!(st.mean_logloss().is_finite());
    }
}
