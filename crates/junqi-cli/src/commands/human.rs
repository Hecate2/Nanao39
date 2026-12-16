use std::path::{Path, PathBuf};
use std::sync::Arc;

use junqi_ai::human_belief::{
    collect_human_samples, eval_samples, split_records, train_belief_samples,
};
use junqi_ai::human_move::{
    collect_human_decisions, evaluate_human_prior, train_human_prior,
};
use junqi_ai::learn::selfplay_samples;
use junqi_ai::{BeliefModel, LearnCfg, MovePrior};
use junqi_core::{Board, HumanRecord, MapKind};

use crate::util::{arg, num};

fn has_flag(args: &[String], key: &str) -> bool {
    args.iter().any(|a| a == key)
}

fn find_dir(raw: &str) -> PathBuf {
    let mut dir = PathBuf::from(raw);
    if !dir.exists() {
        let fallback = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(raw);
        if fallback.exists() {
            dir = fallback;
        }
    }
    dir
}

fn load_records(dir: &Path) -> Vec<(PathBuf, HumanRecord)> {
    let mut paths: Vec<PathBuf> = match std::fs::read_dir(dir) {
        Ok(rd) => rd
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("txt"))
            .collect(),
        Err(e) => {
            println!("cannot read {}: {}", dir.display(), e);
            return Vec::new();
        }
    };
    paths.sort();
    let mut out = Vec::with_capacity(paths.len());
    for path in paths {
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) => {
                println!("read error {}: {}", path.display(), e);
                continue;
            }
        };
        match HumanRecord::parse(&bytes) {
            Ok(r) => out.push((path, r)),
            Err(e) => println!("parse error {}: {}", path.display(), e),
        }
    }
    out
}

/// Validate the locally extracted human record corpus (not tracked by git).
/// With `--train-prior`, also fit the linear move prior on a deterministic
/// split and report held-out top-1 over all legal moves.
pub(crate) fn human(args: &[String]) {
    let raw = arg(args, "--dir", "data/human/sggame");
    let dir = find_dir(&raw);
    if !Path::new(&dir).is_dir() {
        println!(
            "human records directory not found: {} (extract decrypted .txt records there first)",
            dir.display()
        );
        return;
    }
    let board = Board::new(MapKind::Four);
    let paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("txt"))
                .collect()
        })
        .unwrap_or_default();
    let mut paths = paths;
    paths.sort();
    let (mut files, mut games, mut no_moves) = (0usize, 0usize, 0usize);
    let (mut moves, mut attacks, mut events, mut eliminations) = (0usize, 0usize, 0usize, 0usize);
    let mut errors = 0usize;
    for path in &paths {
        files += 1;
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                errors += 1;
                println!("read error {}: {}", path.display(), e);
                continue;
            }
        };
        let rec = match HumanRecord::parse(&bytes) {
            Ok(r) => r,
            Err(e) => {
                errors += 1;
                println!("parse error {}: {}", path.display(), e);
                continue;
            }
        };
        match rec.replay(&board) {
            Ok(s) => {
                games += 1;
                if s.moves == 0 {
                    no_moves += 1;
                }
                moves += s.moves;
                attacks += s.attacks;
                events += s.events;
                eliminations += s.eliminations;
            }
            Err(e) => {
                errors += 1;
                println!("replay error {}: {}", path.display(), e);
            }
        }
    }
    println!(
        "human records: files={} replay_ok={} with_moves={} no_moves={} errors={}",
        files,
        games,
        games.saturating_sub(no_moves),
        no_moves,
        errors
    );
    println!(
        "  moves={} attacks={} plain={} events={} status_eliminations={}",
        moves,
        attacks,
        moves.saturating_sub(attacks),
        events,
        eliminations
    );
    if errors > 0 {
        println!("failures: {}", errors);
        return;
    }
    if has_flag(args, "--train-prior") {
        train_prior(args, &dir);
    }
    if has_flag(args, "--train-belief") || has_flag(args, "--eval-belief") {
        train_human_belief(args, &dir);
    }
}

fn fmt_belief(label: &str, model: &BeliefModel, samples: &[junqi_ai::Sample]) {
    let (acc, nll) = eval_samples(model, samples);
    println!(
        "  {:>28}  samples={} top1={:.4} nll={:.4}",
        label,
        samples.len(),
        acc,
        nll
    );
}

fn train_human_belief(args: &[String], dir: &Path) {
    let records = load_records(dir);
    let split: usize = num(args, "--split", 5usize).max(1);
    let (mut train_recs, test_recs) = split_records(records, split);
    let max_games: usize = num(args, "--max-games", 0usize);
    if max_games > 0 {
        train_recs.truncate(max_games);
    }
    let every: u32 = num(args, "--every", 10u32).max(1);
    let board = Arc::new(Board::new(MapKind::Four));
    println!(
        "human belief: train games={} test games={} every_ply={}",
        train_recs.len(), test_recs.len(), every
    );
    let t0 = std::time::Instant::now();
    let test = collect_human_samples(&board, &test_recs, every);
    println!("  test samples={} in {:.2}s", test.len(), t0.elapsed().as_secs_f64());
    for label in ["models/belief-four.txt", "models/belief-default.txt"] {
        if let Ok(text) = std::fs::read_to_string(label) {
            if let Some(m) = BeliefModel::load(&text) {
                fmt_belief(label, &m, &test);
            }
        }
    }
    if !has_flag(args, "--train-belief") {
        return;
    }
    let t1 = std::time::Instant::now();
    let mut train = collect_human_samples(&board, &train_recs, every);
    println!("  human train samples={} in {:.2}s", train.len(), t1.elapsed().as_secs_f64());
    let sp_games: u32 = num(args, "--selfplay", 0u32);
    if sp_games > 0 {
        let cfg = LearnCfg {
            games: sp_games,
            depth: num(args, "--sp-depth", 1u32),
            samples: num(args, "--sp-samples", 2u32),
            map: MapKind::Four,
            seed: num(args, "--seed", 20261216u64),
            ..Default::default()
        };
        let t3 = std::time::Instant::now();
        let sp = selfplay_samples(&cfg, 0, sp_games, |_, _| {});
        println!("  selfplay samples={} in {:.2}s", sp.len(), t3.elapsed().as_secs_f64());
        let repeat: usize = num(args, "--selfplay-weight", 1usize).max(1);
        for _ in 0..repeat {
            train.extend(sp.iter().map(|s| junqi_ai::Sample { f: s.f, label: s.label, mask: s.mask }));
        }
    }
    println!("  combined train samples={}", train.len());
    let init_path = arg(args, "--init", "");
    let init = if init_path.is_empty() {
        None
    } else {
        std::fs::read_to_string(&init_path)
            .ok()
            .and_then(|t| BeliefModel::load(&t))
    };
    if !init_path.is_empty() && init.is_none() {
        println!("  could not load init model {}", init_path);
    }
    let hidden: usize = num(args, "--hidden", 16usize);
    let init = init.or_else(|| {
        if hidden > 0 {
            Some(BeliefModel::new_mlp(hidden, num(args, "--seed", 20261216u64) ^ 0x1234))
        } else {
            None
        }
    });
    let epochs: u32 = num(args, "--epochs", 30u32);
    let lr: f32 = num(args, "--lr", 0.2f32);
    let batch: usize = num(args, "--batch", 64usize);
    let seed: u64 = num(args, "--seed", 20261216u64);
    let t2 = std::time::Instant::now();
    let model = train_belief_samples(&train, init, epochs, lr, batch, seed, |ep, loss, (acc, nll)| {
        println!("  epoch {:>3}  loss {:.4}  train acc {:.4}  nll {:.4}", ep, loss, acc, nll);
    });
    println!("  trained in {:.2}s", t2.elapsed().as_secs_f64());
    fmt_belief("human belief (test)", &model, &test);
    let out = arg(args, "--belief-out", "models/belief-human.txt");
    match std::fs::write(&out, model.save()) {
        Ok(()) => println!("saved {}", out),
        Err(e) => println!("could not write {}: {}", out, e),
    }
}

fn fmt_eval(label: &str, st: &junqi_ai::human_move::EvalStats) {
    println!(
        "  {:>16}  decisions={} mean_legal={:.2} top1={:.4} logloss={:.4}",
        label,
        st.decisions,
        st.mean_legal(),
        st.top1_rate(),
        st.mean_logloss()
    );
}

fn train_prior(args: &[String], dir: &Path) {
    let records = load_records(dir);
    let split: usize = num(args, "--split", 5usize).max(1);
    let mut train_recs = Vec::new();
    let mut test_recs = Vec::new();
    for (i, (path, rec)) in records.into_iter().enumerate() {
        // Deterministic temporal/index split by filename order.
        if i % split == 0 {
            test_recs.push((path, rec));
        } else {
            train_recs.push(rec);
        }
    }
    let train_refs: Vec<HumanRecord> = train_recs;
    let test_refs: Vec<HumanRecord> = test_recs.iter().map(|(_, r)| r.clone()).collect();
    let cands: usize = num(args, "--cands", 12usize).max(2);
    let seed: u64 = num(args, "--seed", 20261215u64);
    let max_train: usize = num(args, "--max-train", 0usize);
    let epochs: u32 = num(args, "--epochs", 20u32);
    let lr: f32 = num(args, "--lr", 0.05f32);
    let l2: f32 = num(args, "--l2", 1e-4f32);
    println!(
        "human move prior: games train={} test={} cands={} max_train={} epochs={} lr={} l2={} seed={}",
        train_refs.len(),
        test_refs.len(),
        cands,
        max_train,
        epochs,
        lr,
        l2,
        seed
    );
    let board = Arc::new(Board::new(MapKind::Four));
    let t0 = std::time::Instant::now();
    let decisions = match collect_human_decisions(&board, &train_refs, cands, seed, max_train) {
        Ok(d) => d,
        Err(e) => {
            println!("collect error: {}", e);
            return;
        }
    };
    println!(
        "  collected {} training decisions in {:.2}s",
        decisions.len(),
        t0.elapsed().as_secs_f64()
    );

    let baseline_path = arg(args, "--baseline", "models/policy-default.txt");
    if let Ok(text) = std::fs::read_to_string(&baseline_path) {
        if let Some(p) = MovePrior::load(&text) {
            match evaluate_human_prior(&board, &test_refs, &p) {
                Ok(st) => fmt_eval(&format!("baseline {}", baseline_path), &st),
                Err(e) => println!("baseline eval error: {}", e),
            }
        } else {
            println!("  baseline {}: failed to parse", baseline_path);
        }
    } else {
        println!("  baseline {}: not found", baseline_path);
    }

    let t1 = std::time::Instant::now();
    let prior = train_human_prior(&decisions, epochs, lr, l2, seed, |line| println!("{}", line));
    println!("  trained in {:.2}s", t1.elapsed().as_secs_f64());
    match evaluate_human_prior(&board, &test_refs, &prior) {
        Ok(st) => fmt_eval("human prior", &st),
        Err(e) => println!("human prior eval error: {}", e),
    }
    let out = arg(args, "--out", "models/policy-human.txt");
    match std::fs::write(&out, prior.save()) {
        Ok(()) => println!("saved {}", out),
        Err(e) => println!("could not write {}: {}", out, e),
    }
    let names = junqi_ai::net::MOVE_FEATURE_NAMES;
    let mut idx: Vec<usize> = (0..names.len()).collect();
    idx.sort_by(|&a, &b| prior.w[b].abs().partial_cmp(&prior.w[a].abs()).unwrap());
    let parts: Vec<String> = idx
        .iter()
        .take(10)
        .map(|&i| format!("{}{:+.3}", names[i], prior.w[i]))
        .collect();
    println!("  weights: {}", parts.join(" "));
}
