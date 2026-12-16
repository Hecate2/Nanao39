//! Belief-model samples and training from human four-player records.
//!
//! Self-play beliefs are learned from the end of bot games; human records are
//! replayed through the engine and sampled every few plies. Features come from
//! `belief::features` (public history only), while labels use the true piece
//! codes stored in the record. Training reuses `BeliefModel::train_step` with
//! an optional warm start from the self-play model.

use std::sync::Arc;

use junqi_core::*;

use crate::belief::{collect_present_samples, BeliefModel, Sample, NFEAT};

/// Split records deterministically by filename order: every `split`-th record
/// is held out. Matches the split used by the human move-prior experiment.
pub fn split_records(
    records: Vec<(std::path::PathBuf, HumanRecord)>,
    split: usize,
) -> (Vec<HumanRecord>, Vec<HumanRecord>) {
    let split = split.max(1);
    let mut train = Vec::new();
    let mut test = Vec::new();
    for (i, (_, rec)) in records.into_iter().enumerate() {
        if i % split == 0 {
            test.push(rec);
        } else {
            train.push(rec);
        }
    }
    (train, test)
}

/// Replay records and collect labeled samples at ply 0, every `every_ply`
/// plies, and at the end of each game that had at least one move.
pub fn collect_human_samples(
    board: &Arc<Board>,
    records: &[HumanRecord],
    every_ply: u32,
) -> Vec<Sample> {
    if records.is_empty() {
        return Vec::new();
    }
    let every = every_ply.max(1);
    let threads = crate::progress::cores().max(1).min(records.len());
    let chunk = records.len().div_ceil(threads).max(1);
    let parts: Vec<Vec<Sample>> = std::thread::scope(|sc| {
        let mut hs = Vec::new();
        for part in records.chunks(chunk) {
            let board = board.clone();
            hs.push(sc.spawn(move || collect_serial(&board, part, every)));
        }
        hs.into_iter()
            .map(|h| h.join().expect("human belief collector"))
            .collect()
    });
    parts.into_iter().flatten().collect()
}

fn collect_serial(board: &Arc<Board>, records: &[HumanRecord], every: u32) -> Vec<Sample> {
    let mut out = Vec::new();
    for rec in records {
        let mut g = Game::with_seats(board.clone(), Visibility::Dark, [true; 4]);
        let mut last = u32::MAX;
        let res = rec.drive_game(&mut g, |g, _, _| {
            if g.ply % every == 0 && g.ply != last {
                collect_present_samples(g, &mut out);
                last = g.ply;
            }
        });
        if res.is_ok() && g.ply > 0 && g.ply != last {
            collect_present_samples(&g, &mut out);
        }
    }
    out
}

/// Top-1 accuracy and mean negative log-likelihood with the same uniform
/// counts baseline used by the self-play `learn` command.
pub fn eval_samples(model: &BeliefModel, samples: &[Sample]) -> (f32, f64) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let mut ok = 0usize;
    let mut nll = 0.0f64;
    for s in samples {
        // Deployment metrics: conditional posterior over the candidate codes.
        let p = model.posterior_mask(&s.f, s.mask);
        let mut best = 0usize;
        for c in 1..NUM_CODES {
            if p[c] > p[best] {
                best = c;
            }
        }
        ok += (best == s.label as usize) as usize;
        nll -= (p[s.label as usize] as f64 + 1e-9).ln();
    }
    (
        ok as f32 / samples.len() as f32,
        nll / samples.len() as f64,
    )
}

/// Fit a belief model on samples, optionally starting from existing weights.
pub fn train_belief_samples(
    samples: &[Sample],
    init: Option<BeliefModel>,
    epochs: u32,
    lr: f32,
    batch: usize,
    seed: u64,
    mut log: impl FnMut(u32, f32, (f32, f64)),
) -> BeliefModel {
    let mut model = init.unwrap_or_else(|| BeliefModel::new_mlp(16, seed ^ 0x1234));
    if samples.is_empty() || epochs == 0 {
        return model;
    }
    let xs: Vec<[f32; NFEAT]> = samples.iter().map(|s| s.f).collect();
    let ys: Vec<u8> = samples.iter().map(|s| s.label).collect();
    let masks: Vec<u16> = samples.iter().map(|s| s.mask).collect();
    let batch = batch.max(1);
    let mut rng = Rng::new(seed ^ 0xABCD);
    let mut idx: Vec<usize> = (0..xs.len()).collect();
    let mut bx: Vec<[f32; NFEAT]> = Vec::with_capacity(batch);
    let mut by: Vec<u8> = Vec::with_capacity(batch);
    let mut bm: Vec<u16> = Vec::with_capacity(batch);
    for epoch in 0..epochs {
        for (i, v) in idx.iter_mut().enumerate() {
            *v = i;
        }
        rng.shuffle(&mut idx);
        let lr_e = lr * (1.0 - epoch as f32 / epochs.max(1) as f32).max(0.15);
        let mut loss = 0.0f32;
        for chunk in idx.chunks(batch) {
            bx.clear();
            by.clear();
            bm.clear();
            bx.extend(chunk.iter().map(|&i| xs[i]));
            by.extend(chunk.iter().map(|&i| ys[i]));
            bm.extend(chunk.iter().map(|&i| masks[i]));
            loss += model.train_step_masked(&bx, &by, &bm, lr_e);
        }
        if (epoch + 1) % 5 == 0 || epoch + 1 == epochs {
            let loss_avg = loss / ((xs.len() + batch - 1) / batch).max(1) as f32;
            log(epoch + 1, loss_avg, eval_samples(&model, samples));
        }
    }
    model
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collects_samples_from_local_records() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/human/sggame");
        let Ok(rd) = std::fs::read_dir(&dir) else {
            return; // corpus is local-only and ignored by git
        };
        let path = rd
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .find(|p| p.extension().and_then(|s| s.to_str()) == Some("txt"));
        let Some(path) = path else { return };
        let rec = HumanRecord::parse(&std::fs::read(&path).unwrap()).unwrap();
        let board = Arc::new(Board::new(MapKind::Four));
        let samples = collect_human_samples(&board, &[rec], 20);
        assert!(!samples.is_empty());
        assert!(samples.iter().all(|s| s.f.iter().all(|v| v.is_finite())));
        let model = BeliefModel::new();
        let (acc, nll) = eval_samples(&model, &samples[..samples.len().min(16)]);
        assert!((0.0..=1.0).contains(&acc));
        assert!(nll.is_finite());
    }
}
