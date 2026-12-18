
use junqi_ai::*;
use junqi_core::*;

use crate::util::*;
use junqi_ai::progress::Bar as ProgressBar;

/// Train the hidden-piece belief model from self-play and print its accuracy.
pub(crate) fn learn(args: &[String]) {
    let cfg = LearnCfg {
        games: num(args, "--games", 200),
        epochs: num(args, "--epochs", 60),
        lr: num(args, "--lr", 0.3f32),
        depth: num(args, "--depth", 1u32),
        samples: num(args, "--samples", 2u32),
        hidden: num(args, "--hidden", 0usize),
        seed: num(args, "--seed", 12345u64),
        map: MapKind::parse(&arg(args, "--map", "two")).expect("bad map"),
        max_ply: 400,
        every: num(args, "--every", 0u32),
        checkpoint_every: num(args, "--checkpoint", 20u32),
        layout_pool: None,
        layout_mix: 0.0,
    };
    println!(
        "learn map={} games={} epochs={} lr={} depth={} samples={} hidden={}",
        cfg.map.name(), cfg.games, cfg.epochs, cfg.lr, cfg.depth, cfg.samples, cfg.hidden
    );
    let path = arg(args, "--out", "models/belief.txt");
    let mut bar = ProgressBar::new(cfg.games as u64, "learn games");
    let (model, samples) = learn_belief_to(&cfg, Some(&path), |log| {
        if log.epoch == 0 {
            bar.set(log.game as u64);
        } else {
            println!(
                "  epoch {:>3}  loss {:.4}  acc {:.3}",
                log.epoch, log.loss, log.accuracy
            );
        }
    });
    bar.finish();
    // Baseline: always guess the most frequent surviving code.
    let mut counts = [0u32; NUM_CODES];
    for s in &samples {
        counts[s.label as usize] += 1;
    }
    let majority = (1..NUM_CODES).max_by_key(|&c| counts[c]).unwrap_or(0);
    let base_acc = if samples.is_empty() {
        0.0
    } else {
        counts[majority] as f32 / samples.len() as f32
    };
    println!(
        "done: {} samples, {} weights, final accuracy {:.3}, majority({}) {:.3}, trained={}",
        samples.len(),
        model.num_weights(),
        accuracy_of(&model, &samples),
        NAMES[majority],
        base_acc,
        model.trained
    );
    if std::fs::write(&path, model.save()).is_ok() {
        println!("saved model to {}", path);
    }
    let val_games: u32 = num(args, "--val-games", 0u32);
    if val_games > 0 {
        let (acc, n) = junqi_ai::learn::eval_belief(&cfg, &model, val_games);
        println!("validation: {} samples from {} games, accuracy {:.3}", n, val_games, acc);
    }
}

/// Recompute top-1 accuracy from a fresh conditional posterior over the
/// sample's candidate codes.
pub(crate) fn accuracy_of(model: &BeliefModel, samples: &[junqi_ai::belief::Sample]) -> f32 {
    let mut ok = 0usize;
    for s in samples {
        let p = model.posterior_mask(&s.f, s.mask);
        let mut best = 0usize;
        for c in 1..NUM_CODES {
            if p[c] > p[best] {
                best = c;
            }
        }
        if best == s.label as usize {
            ok += 1;
        }
    }
    if samples.is_empty() { 0.0 } else { ok as f32 / samples.len() as f32 }
}

