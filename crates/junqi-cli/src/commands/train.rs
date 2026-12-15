
use junqi_ai::*;
use junqi_core::*;

use crate::util::*;

/// Train the move prior and the value net from self-play, then print the
/// weights that matter most. The weights are the explanation: a positive
/// "eat_flag" weight says the engine learned to value taking the flag, a
/// positive "eng_x_mines" says engineers are worth more while enemy mines
/// remain.
pub(crate) fn train_nets(args: &[String]) {
    let cfg = TrainCfg {
        games: num(args, "--games", 800u32),
        seed: num(args, "--seed", 20241214u64),
        map: MapKind::parse(&arg(args, "--map", "two")).expect("bad map"),
        depth: num(args, "--depth", 2u32),
        samples: num(args, "--samples", 4u32),
        max_ply: 400,
        epochs: num(args, "--epochs", 6u32),
        lr: num(args, "--lr", 0.05f32),
        cands: num(args, "--cands", 12usize),
        ..TrainCfg::default()
    };
    println!(
        "train map={} games={} depth={} samples={} epochs={} lr={}",
        cfg.map.name(),
        cfg.games,
        cfg.depth,
        cfg.samples,
        cfg.epochs,
        cfg.lr
    );
    let t0 = std::time::Instant::now();
    let (prior, value, st) = train_from_selfplay(&cfg, |line| println!("{}", line));
    println!(
        "done in {:.1}s: {} decisions (hit {:.3}), {} positions (acc {:.3}, val acc {:.3}, val loss {:.4})",
        t0.elapsed().as_secs_f64(),
        st.decisions,
        st.policy_hit,
        st.values,
        st.value_acc,
        st.value_val_acc,
        st.value_val_loss
    );
    show("move prior", &prior.w, &junqi_ai::net::MOVE_FEATURE_NAMES);
    show("value net", &value.w, &junqi_ai::net::VALUE_FEATURE_NAMES);
    for (path, text) in [
        ("models/policy.txt", prior.save()),
        ("models/value.txt", value.save()),
    ] {
        match std::fs::write(path, text) {
            Ok(()) => println!("saved {}", path),
            Err(e) => println!("could not write {}: {}", path, e),
        }
    }
}

/// Print the eight largest weights, signed, so the trained model can be read.
pub(crate) fn show(name: &str, w: &[f32], names: &[&str]) {
    let mut idx: Vec<usize> = (0..w.len()).collect();
    idx.sort_by(|&a, &b| w[b].abs().partial_cmp(&w[a].abs()).unwrap());
    let parts: Vec<String> = idx
        .iter()
        .take(8)
        .map(|&i| format!("{}{:+.3}", names[i], w[i]))
        .collect();
    println!("  {}: {}", name, parts.join("  "));
}

