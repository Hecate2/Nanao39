mod adapter;

use std::sync::Arc;

use junqi_ai::progress::Bar as ProgressBar;
use junqi_ai::*;
use junqi_core::*;

fn arg(args: &[String], key: &str, default: &str) -> String {
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == key {
            if let Some(v) = it.next() {
                return v.clone();
            }
        }
        if let Some(rest) = a.strip_prefix(&format!("{}=", key)) {
            return rest.to_string();
        }
    }
    default.to_string()
}

fn num<T: std::str::FromStr>(args: &[String], key: &str, default: T) -> T {
    arg(args, key, "").parse().unwrap_or(default)
}

fn model_bot(seed: u64, strength: f32, conf: f32, depth: u32, samples: u32) -> Box<dyn Bot> {
    let w = Weights::default();
    let mut b = PimcBot::new(seed, w, depth, samples);
    if let Ok(text) = std::fs::read_to_string("models/belief-default.txt") {
        if let Some(m) = BeliefModel::load(&text) {
            b.model = Some(std::sync::Arc::new(m));
            b.belief_lr = strength;
            b.belief_conf = conf;
        }
    }
    Box::new(b)
}

fn make(kind: &str, seed: u64) -> Box<dyn Bot> {
    let w = Weights::default();
    match kind {
        "net" => {
            let text = std::fs::read_to_string("models/value-net.txt").unwrap_or_default();
            match Net::load(&text) {
                Some(net) => {
                    let mut b = PimcBot::new(seed, w, 2, 4);
                    b.net = Some(net);
                    b.mix = 0.6;
                    Box::new(b)
                }
                None => Box::new(PimcBot::new(seed, w, 2, 4)),
            }
        }
        "net1" => {
            let text = std::fs::read_to_string("models/value-net.txt").unwrap_or_default();
            match Net::load(&text) {
                Some(net) => {
                    let mut b = PimcBot::new(seed, w, 1, 4);
                    b.net = Some(net);
                    b.mix = 0.7;
                    Box::new(b)
                }
                None => Box::new(PimcBot::new(seed, w, 1, 4)),
            }
        }
        "random" => Box::new(RandomBot::new(seed)),
        "greedy" => Box::new(GreedyBot::new(seed, w)),
        "mcts" => Box::new(MctsBot::new(seed, 150, w)),
        "pimc1" => Box::new(PimcBot::new(seed, w, 1, 4)),
        "pimc2" => Box::new(PimcBot::new(seed, w, 2, 4)),
        "pimc3" => Box::new(PimcBot::new(seed, w, 3, 2)),
        "pimc2s8" => Box::new(PimcBot::new(seed, w, 2, 8)),
        "pimc1d" => {
            let mut b = PimcBot::new(seed, w, 1, 4);
            b.defensive_layout = true;
            Box::new(b)
        }
        "pimc2d" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.defensive_layout = true;
            Box::new(b)
        }
        "pimc1s16" => Box::new(PimcBot::new(seed, w, 1, 16)),
        "pimc1s32" => Box::new(PimcBot::new(seed, w, 1, 32)),
        "pimc1s64" => Box::new(PimcBot::new(seed, w, 1, 64)),
        "pimc3s6" => Box::new(PimcBot::new(seed, w, 3, 6)),
        "pimc4s4" => Box::new(PimcBot::new(seed, w, 4, 4)),
        // Ablations, for measuring what each part is worth.
        "pimc2nq" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.quiet = false;
            Box::new(b)
        }
        "pimc2w" => Box::new(PimcBot::new(seed, Weights::flat(), 2, 4)),
        "pimc2m" => Box::new(PimcBot::new(seed, Weights::mild(), 2, 4)),
        "pimc2risk" => {
            let mut w2 = w;
            w2.hanging = 0.12;
            Box::new(PimcBot::new(seed, w2, 2, 4))
        }
        "pimc2e" => {
            let mut w2 = w;
            w2.eng = 25.0;
            Box::new(PimcBot::new(seed, w2, 2, 4))
        }
        "pimc2bb" => {
            let mut w2 = w;
            w2.bomb_big = 15.0;
            Box::new(PimcBot::new(seed, w2, 2, 4))
        }
        "pimc2cs" => {
            let mut w2 = w;
            w2.cic_safe = 40.0;
            Box::new(PimcBot::new(seed, w2, 2, 4))
        }
        "pimc2ml" => {
            let mut w2 = w;
            w2.mine_lock = 30.0;
            Box::new(PimcBot::new(seed, w2, 2, 4))
        }
        "pimc2dyn" => {
            let mut w2 = w;
            w2.eng = 15.0;
            w2.bomb_big = 10.0;
            w2.cic_safe = 25.0;
            w2.mine_lock = 20.0;
            Box::new(PimcBot::new(seed, w2, 2, 4))
        }
        "pimc2dp" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.deaths = true;
            Box::new(b)
        }
        "pimc2vote" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.decide = Decide::Vote;
            Box::new(b)
        }
        "pimc2rank" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.decide = Decide::Rank;
            Box::new(b)
        }
        "pimc2votedp" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.decide = Decide::Vote;
            b.deaths = true;
            Box::new(b)
        }
        "pimc3dp" => {
            let mut b = PimcBot::new(seed, w, 3, 2);
            b.deaths = true;
            Box::new(b)
        }
        "pimc1dp" => {
            let mut b = PimcBot::new(seed, w, 1, 4);
            b.deaths = true;
            Box::new(b)
        }
        "pimc2s8dp" => {
            let mut b = PimcBot::new(seed, w, 2, 8);
            b.deaths = true;
            Box::new(b)
        }
        "pimc2l1" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.layout_tries = 1;
            Box::new(b)
        }
        "pimc2l20" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.layout_tries = 20;
            Box::new(b)
        }
        "pimc2b" => model_bot(seed, 1.0, 0.0, 2, 4),
        "pimc2b05" => model_bot(seed, 0.5, 0.0, 2, 4),
        "pimc2b2" => model_bot(seed, 2.0, 0.0, 2, 4),
        "pimc2bc" => model_bot(seed, 0.8, 0.35, 2, 4), // confidence-gated
        "pimc2bc2" => model_bot(seed, 1.2, 0.30, 2, 4),
        "pimc2nt" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.turns = false;
            Box::new(b)
        }
        "pimc2nb" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.bounds = false;
            Box::new(b)
        }
        "pimc1h" => {
            let mut b = PimcBot::new(seed, w, 1, 4);
            b.fixed_layout = true;
            Box::new(b)
        }
        "pimc3h" => {
            let mut b = PimcBot::new(seed, w, 3, 2);
            b.fixed_layout = true;
            Box::new(b)
        }

        other => panic!("unknown bot {}", other),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().cloned().unwrap_or_else(|| "help".into());
    match cmd.as_str() {
        "bench" => bench(&args),
        "match" => match_pair(&args),
        "team" => team_match(&args),
        "train" => train(&args),
        "tune" => tune(&args),
        "learn" => learn(&args),
        "why" => why(&args),
        "value" => value(&args),
        "play" => play(&args),
        "adapter" => adapter::run(),
        _ => {
            println!("junqi commands:");
            println!("  bench  [--games N] [--map two|four]");
            println!("  match  --a BOT --b BOT [--games N] [--map two|four] [--vis dark|all]");
            println!("  team   --a BOT --b BOT [--games N] [--vis dark|all]   (four players, two teams)");
            println!("  train  [--rounds N] [--games N] [--depth D] [--samples S] [--map two|four]");
            println!("  tune   [--iters N] [--games N] [--depth D] [--samples S] [--map two|four]");
            println!("  learn  [--games N] [--epochs N] [--lr X] [--map two|four]  (train hidden-piece beliefs)");
            println!("  why    [--games N] [--bot BOT] [--map two|four]   (describe what the engine does)");
            println!("  value  [--games N] [--threads T] [--epochs E] [--out net.txt]   (self taught value net)");
            println!("  play   [--map two|four] [--vis dark|all] [--seat 0|2] [--bot pimc2]");
            println!("  adapter   JSON line protocol on stdin/stdout (see docs/ADAPTER.md)");
        }
    }
}

fn bench(args: &[String]) {
    let games: u32 = num(args, "--games", 2);
    let map = MapKind::parse(&arg(args, "--map", "two")).expect("bad map");
    let kinds = ["random", "greedy", "pimc1", "pimc2", "mcts"];
    println!(
        "bench map={} games={} (seat swap on odd games)",
        map.name(),
        games
    );
    for i in 0..kinds.len() {
        for j in (i + 1)..kinds.len() {
            let mut a = make(kinds[i], 11 + i as u64);
            let mut b = make(kinds[j], 29 + j as u64);
            let st = match_bots(a.as_mut(), b.as_mut(), map, Visibility::Dark, games, 1000, 400);
            println!(
                "{:>7} vs {:<7}  score {:.2}  (+{} ={} -{})  {:>6.1} ms vs {:>6.1} ms  avg {} plies",
                kinds[i],
                kinds[j],
                st.score_a(),
                st.a_wins,
                st.draws,
                st.b_wins,
                st.ms_a,
                st.ms_b,
                st.plies / st.games.max(1)
            );
        }
    }
}

fn match_pair(args: &[String]) {
    let games: u32 = num(args, "--games", 8);
    let map = MapKind::parse(&arg(args, "--map", "two")).expect("bad map");
    let vis = Visibility::parse(&arg(args, "--vis", "dark")).expect("bad vis");
    let ka = arg(args, "--a", "greedy");
    let kb = arg(args, "--b", "pimc2");
    let mut a = make(&ka, 3);
    let mut b = make(&kb, 9);
    let st = match_bots(a.as_mut(), b.as_mut(), map, vis, games, 4242, 400);
    println!(
        "{} vs {}  map={} vis={}  score {:.2}  (+{} ={} -{})  {:>6.1} vs {:>6.1} ms  avg {} plies",
        ka,
        kb,
        map.name(),
        vis.name(),
        st.score_a(),
        st.a_wins,
        st.draws,
        st.b_wins,
        st.ms_a,
        st.ms_b,
        st.plies / st.games.max(1)
    );
    println!(
        "  ends: flag {} wipe {} draw {} maxply {}",
        st.flag_wins,
        st.wipes,
        st.draws,
        st.maxply
    );
}

/// Four seat match: team A on north+south, team B on east+west.
fn team_match(args: &[String]) {
    let games: u32 = num(args, "--games", 6);
    let vis = Visibility::parse(&arg(args, "--vis", "dark")).expect("bad vis");
    let ka = arg(args, "--a", "pimc2");
    let kb = arg(args, "--b", "greedy");
    let (mut aw, mut bw, mut dr) = (0u32, 0u32, 0u32);
    let mut ms = 0.0f64;
    for i in 0..games {
        let mut s0 = make(&ka, 100 + i as u64);
        let mut s1 = make(&kb, 200 + i as u64);
        let mut s2 = make(&ka, 300 + i as u64);
        let mut s3 = make(&kb, 400 + i as u64);
        let r = junqi_ai::arena::play_game4(
            s0.as_mut(),
            s1.as_mut(),
            s2.as_mut(),
            s3.as_mut(),
            vis,
            900 + i as u64 * 17,
            400,
        );
        ms += r.ms_a;
        match r.winner {
            Some(0) => aw += 1,
            Some(1) => bw += 1,
            _ => dr += 1,
        }
    }
    println!(
        "team match: north+south {} vs east+west {}  ({} games, vis={})  wins {} - {} draws {}  avg {:.1} ms/move",
        ka,
        kb,
        games,
        vis.name(),
        aw,
        bw,
        dr,
        ms / games.max(1) as f64
    );
}

/// Train the hidden-piece belief model from self-play and print its accuracy.
fn learn(args: &[String]) {
    let cfg = LearnCfg {
        games: num(args, "--games", 200),
        epochs: num(args, "--epochs", 60),
        lr: num(args, "--lr", 0.3f32),
        depth: num(args, "--depth", 1u32),
        samples: num(args, "--samples", 2u32),
        seed: num(args, "--seed", 12345u64),
        map: MapKind::parse(&arg(args, "--map", "two")).expect("bad map"),
        max_ply: 400,
    };
    println!(
        "learn map={} games={} epochs={} lr={} depth={} samples={}",
        cfg.map.name(), cfg.games, cfg.epochs, cfg.lr, cfg.depth, cfg.samples
    );
    let (model, samples) = learn_belief(&cfg, |log| {
        if log.epoch == 0 {
            println!("  played {:>4} games, {:>6} labeled samples", log.game, log.samples);
        } else {
            println!(
                "  epoch {:>3}  loss {:.4}  acc {:.3}",
                log.epoch, log.loss, log.accuracy
            );
        }
    });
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
        model.w.len(),
        accuracy_of(&model, &samples),
        NAMES[majority],
        base_acc,
        model.trained
    );
    let path = arg(args, "--out", "belief.txt");
    if std::fs::write(&path, model.save()).is_ok() {
        println!("saved model to {}", path);
    }
}

/// Recompute top-1 accuracy from a fresh posterior with uniform availability.
fn accuracy_of(model: &BeliefModel, samples: &[junqi_ai::belief::Sample]) -> f32 {
    let avail = [1u8; NUM_CODES];
    let mut ok = 0usize;
    for s in samples {
        let p = model.posterior(&s.f, &avail);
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

/// Play a few games and describe what the engine does, move by move.
fn why(args: &[String]) {
    use std::sync::Arc;
    let games: u32 = num(args, "--games", 6);
    let map = MapKind::parse(&arg(args, "--map", "two")).expect("bad map");
    let kind = arg(args, "--bot", "pimc2");
    let samples: u32 = num(args, "--samples", 6);
    let mut moves = 0u32;
    let mut caps = 0u32;
    let mut risk = 0u32;
    let mut quiet = 0u32;
    let mut flags = 0u32;
    let mut bounds = 0u32;
    let mut cap_rank = 0.0f32;
    let mut lost_rank = 0.0f32;
    let mut mat = 0.0f32;
    let mut pos = 0.0f32;
    let mut att_rank = 0.0f32;
    let mut big_att = 0u32;
    let mut blind_big = 0u32;
    let mut first_blood = Vec::new();
    for i in 0..games {
        let board = Arc::new(Board::new(map));
        let mut rng = Rng::new(900 + i as u64);
        let mut a = make(&kind, 11 + i as u64);
        let mut b = make(&kind, 22 + i as u64);
        let mut g = Game::with_seats(board.clone(), Visibility::Dark, [true, false, true, false]);
        for (n, c) in a.layout(&board, 0, &mut rng) {
            g.force_place(0, n, c);
        }
        for (n, c) in b.layout(&board, 2, &mut rng) {
            g.force_place(2, n, c);
        }
        let w = Weights::default();
        let mut ply = 0;
        while g.status == Status::Playing && ply < 400 {
            let seat = g.turn;
            let mv = match if seat == 0 { a.choose(&g, 0) } else { b.choose(&g, 2) } {
                Some(m) => m,
                None => break,
            };
            let ex = junqi_ai::explain(&g, seat, mv, &w, samples, &mut rng);
            moves += 1;
            let my_rank = rank(g.code[mv.from as usize]);
            let enemy_there = g.owner[mv.to as usize] != NOBODY
                && g.teams[g.owner[mv.to as usize] as usize] != g.teams[seat as usize];
            if !ex.captures.is_empty() {
                caps += 1;
                let best = ex.captures.iter().map(|&(c, k)| (rank(c), k)).max().unwrap();
                cap_rank += best.0 as f32;
                att_rank += my_rank as f32;
            }
            if my_rank >= 8 {
                big_att += 1;
                if enemy_there && ex.target_rank_floor == 0 {
                    blind_big += 1;
                }
            }
            if !ex.losses.is_empty() {
                risk += 1;
                let worst = ex.losses.iter().map(|&(c, k)| (rank(c), k)).max().unwrap();
                lost_rank += worst.0 as f32;
            }
            if ex.quiet == ex.samples {
                quiet += 1;
            }
            if ex.wins > 0 {
                flags += 1;
            }
            if ex.target_rank_floor > 0 {
                bounds += 1;
            }
            mat += ex.delta.material / ex.samples as f32;
            pos += ex.delta.position / ex.samples as f32;
            if first_blood.len() < games as usize && !ex.captures.is_empty() {
                first_blood.push(ply);
            }
            g.apply(mv);
            ply += 1;
        }
    }
    let pct = |n: u32| 100.0 * n as f32 / moves.max(1) as f32;
    println!("games {}  moves {}", games, moves);
    println!("  出手就吃子      {:5.1}%   平均吃到的军衔 {:.2}", pct(caps), cap_rank / caps.max(1) as f32);
    println!("  会被反吃        {:5.1}%   平均赔掉的军衔 {:.2}", pct(risk), lost_rank / risk.max(1) as f32);
    println!("  不接触（走位）  {:5.1}%", pct(quiet));
    println!("  直接扛旗        {:5.1}%", pct(flags));
    println!("  用到军衔区间    {:5.1}%", pct(bounds));
    println!("  吃子时我方军衔  {:.2}（越高越靠司令）", att_rank / caps.max(1) as f32);
    println!(
        "  用司令/军长出手 {:5.1}%   其中摊未知子 {:5.1}%",
        pct(big_att),
        pct(blind_big)
    );
    println!("  平均子力变化    {:+.1}   平均位置变化 {:+.1}", mat / moves.max(1) as f32, pos / moves.max(1) as f32);
    if !first_blood.is_empty() {
        let s: u32 = first_blood.iter().sum();
        println!("  首次吃子的手数  {:.1}", s as f32 / first_blood.len() as f32);
    }
}

/// Self play, then fit the value network on the results. Pure self taught.
fn value(args: &[String]) {
    let games: u32 = num(args, "--games", 400);
    let default_threads = junqi_ai::selfplay::cores().saturating_sub(1).max(1);
    let threads: usize = num(args, "--threads", default_threads as u32) as usize;
    let depth: u32 = num(args, "--depth", 2);
    let samples: u32 = num(args, "--samples", 2);
    let epochs: u32 = num(args, "--epochs", 12);
    let lr: f32 = num(args, "--lr", 0.02);
    let map = MapKind::parse(&arg(args, "--map", "two")).expect("bad map");
    let out = arg(args, "--out", "models/value-net.txt");
    let seed: u64 = num(args, "--seed", 7u64);
    let w = Weights::default();
    let t0 = std::time::Instant::now();
    println!(
        "self play: {} games, depth {}, samples {}, {} threads",
        games, depth, samples, threads
    );
    let mut gen_bar = ProgressBar::new(games as u64, "self play");
    let data = junqi_ai::selfplay::generate_with(
        map,
        &w,
        depth,
        samples,
        games,
        threads,
        seed,
        400,
        |n| gen_bar.add(n as u64),
    );
    gen_bar.finish();
    let secs = t0.elapsed().as_secs_f32();
    let wins = data.iter().filter(|s| s.y > 0.0).count();
    let draws = data.iter().filter(|s| s.y == 0.0).count();
    println!(
        "  {} samples in {:.0} s ({:.0}/s): win {} draw {} loss {}",
        data.len(),
        secs,
        data.len() as f32 / secs.max(0.1),
        wins,
        draws,
        data.len() - wins - draws
    );
    let split = data.len() * 9 / 10;
    let mut train: Vec<(Vec<f32>, f32)> =
        data[..split].iter().map(|s| (s.x.clone(), s.y)).collect();
    let test: Vec<(Vec<f32>, f32)> = data[split..]
        .iter()
        .map(|s| (s.x.clone(), s.y))
        .collect();
    let mut net = match std::fs::read_to_string(&out) {
        Ok(t) => Net::load(&t).unwrap_or_default(),
        Err(_) => Net::default(),
    };
    let mut fit_bar = ProgressBar::new(epochs as u64, "fit");
    let mut rate = lr;
    let mut loss = 0.0;
    for e in 0..epochs {
        loss = net.fit(&mut train, 1, rate, 1.0, seed + e as u64);
        rate *= 0.97;
        fit_bar.add(1);
        // Checkpoint after every pass: a long run can be stopped any time.
        let _ = std::fs::write(&out, net.save());
    }
    fit_bar.finish();
    let mean = |set: &[(Vec<f32>, f32)]| -> (f32, f32) {
        if set.is_empty() {
            return (0.0, 0.0);
        }
        let mut err = 0.0;
        let mut acc = 0.0;
        for (x, y) in set {
            let p = net.predict(x);
            err += (p - y) * (p - y);
            if (p > 0.0) == (*y > 0.0) {
                acc += 1.0;
            }
        }
        (err / set.len() as f32, acc / set.len() as f32)
    };
    let (te, ta) = mean(&test);
    let (tre, tra) = mean(&train.iter().map(|(x, y)| (x.clone(), *y)).collect::<Vec<_>>());
    println!(
        "train loss {:.3} sign acc {:.3} | test loss {:.3} sign acc {:.3}",
        tre, tra, te, ta
    );
    println!("  final loss {:.4}", loss);
    std::fs::write(&out, net.save()).expect("write net");
    println!("saved {}", out);
}

fn tune(args: &[String]) {
    let cfg = TuneCfg {
        iters: num(args, "--iters", 30),
        games: num(args, "--games", 200),
        depth: num(args, "--depth", 1),
        samples: num(args, "--samples", 2),
        map: MapKind::parse(&arg(args, "--map", "two")).expect("bad map"),
        c: num(args, "--c", 0.15),
        alpha: num(args, "--alpha", 0.06),
    };
    println!(
        "tune iters={} games={} depth={} samples={} map={:?}",
        cfg.iters, cfg.games, cfg.depth, cfg.samples, cfg.map
    );
    let seed: u64 = num(args, "--seed", 11u64);
    let w = spsa(Weights::default(), &cfg, seed, |l| {
        println!(
            "iter {:>3}  score {:.3}  alpha {:.4}",
            l.iter, l.score, l.alpha
        );
    });
    println!("tuned: {}", to_source(&w));
}

fn train(args: &[String]) {
    let cfg = TrainCfg {
        rounds: num(args, "--rounds", 20),
        games: num(args, "--games", 6),
        depth: num(args, "--depth", 2),
        samples: num(args, "--samples", 2),
        map: MapKind::parse(&arg(args, "--map", "two")).expect("bad map"),
    };
    println!(
        "train rounds={} games={} depth={} samples={} map={:?}",
        cfg.rounds, cfg.games, cfg.depth, cfg.samples, cfg.map
    );
    let start = std::time::Instant::now();
    let (w, log) = hill_climb(Weights::default(), &cfg, 42, |r| {
        println!(
            "round {:>2}  score {:.2}  {}  best {:.2}",
            r.round,
            r.score,
            if r.accepted { "accept" } else { "reject" },
            r.best_score
        );
    });
    println!("done in {:.1}s, accepted {}", start.elapsed().as_secs_f32(), log.iter().filter(|r| r.accepted).count());
    println!("tuned weights: {:?}", w);
}

fn play(args: &[String]) {
    let map = MapKind::parse(&arg(args, "--map", "two")).expect("bad map");
    let vis = Visibility::parse(&arg(args, "--vis", "all")).expect("bad visibility");
    let seat: u8 = num(args, "--seat", 0);
    let bot_kind = arg(args, "--bot", "pimc2");
    let board = Arc::new(Board::new(map));
    let mut rng = Rng::new(7);
    let mut g = Game::with_seats(board.clone(), vis, [true, false, true, false]);
    let mut bot = make(&bot_kind, 5);
    let other = junqi_core::heuristic_layout(&board, if seat == 0 { 2 } else { 0 }, &mut rng, 1);
    let mine = bot.layout(&board, seat, &mut rng);
    for (n, c) in mine {
        g.force_place(seat, n, c);
    }
    let opp = if seat == 0 { 2 } else { 0 };
    for (n, c) in other {
        g.force_place(opp, n, c);
    }
    println!("map={} vis={} you are seat {} vs {}", map.name(), vis.name(), seat, bot.name());
    let mut guard = 0;
    while g.status == Status::Playing && guard < 400 {
        guard += 1;
        if g.turn == seat {
            print_board(&g, seat);
            let mv = bot.as_mut().choose(&g, seat).expect("bot move");
            println!("bot plays {} -> {}", mv.from, mv.to);
            g.apply(mv);
        } else {
            // The opponent uses the same bot, for a quick text demo.
            let mv = bot.as_mut().choose(&g, g.turn).expect("opponent move");
            g.apply(mv);
        }
    }
    print_board(&g, seat);
    println!("status {:?}", g.status);
}

fn print_board(g: &Game, viewer: u8) {
    let b = &g.b;
    println!("---");
    for y in 0..=16i8 {
        let mut line = String::new();
        for x in 0..=16i8 {
            let mut found = None;
            for i in 0..b.n {
                if b.x[i] == x && b.y[i] == y {
                    found = Some(i);
                    break;
                }
            }
            line.push_str(&match found {
                None => "  ".to_string(),
                Some(i) => {
                    let c = g.visible(viewer, i);
                    match b.nk[i] {
                        NodeKind::Camp => format!("({})", if c == 0 { " " } else { SHORT[c as usize] }),
                        NodeKind::Hq => format!("[{}]", if c == 0 { " " } else { SHORT[c as usize] }),
                        NodeKind::Post => format!(" {} ", if c == 0 { "." } else { SHORT[c as usize] }),
                    }
                }
            });
        }
        println!("{}", line);
    }
}
