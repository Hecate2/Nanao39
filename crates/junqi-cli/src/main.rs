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

fn load_model(path: &str) -> Option<Arc<BeliefModel>> {
    let text = std::fs::read_to_string(path).ok()?;
    BeliefModel::load(&text).map(Arc::new)
}

fn belief_model() -> Option<Arc<BeliefModel>> {
    // JUNQI_BELIEF lets a user or an experiment point at another model file
    // without overwriting the default.
    let path = std::env::var("JUNQI_BELIEF").unwrap_or_else(|_| "models/belief-default.txt".into());
    load_model(&path)
}

/// Four-player model, learned from four-player team self-play. A user override
/// of `JUNQI_BELIEF` applies to both maps; otherwise a separate file can be
/// supplied with `JUNQI_BELIEF_FOUR` or the default `models/belief-four.txt`.
fn belief_model_four() -> Option<Arc<BeliefModel>> {
    if let Ok(path) = std::env::var("JUNQI_BELIEF_FOUR") {
        return load_model(&path);
    }
    if std::env::var_os("JUNQI_BELIEF").is_some() {
        return None;
    }
    load_model("models/belief-four.txt")
}

/// Attach the map-specific belief models if present (four-player falls back
/// to the two-player model inside `PimcBot` when its file is absent).
fn set_models(b: &mut PimcBot, lr: f32) {
    b.model = belief_model();
    b.model_four = belief_model_four();
    b.belief_lr = lr;
}

fn model_bot(seed: u64, strength: f32, conf: f32, depth: u32, samples: u32) -> Box<dyn Bot> {
    let w = Weights::default();
    let mut b = PimcBot::new(seed, w, depth, samples);
    set_models(&mut b, strength);
    b.belief_conf = conf;
    Box::new(b)
}

/// A bot that also loads the belief model, used as the opponent's reader for
/// concealment: it both uses the model as a prior and penalizes revealing its
/// own moved pieces to that same model.
fn conceal_bot(seed: u64, strength: f32, depth: u32, samples: u32) -> Box<dyn Bot> {
    let mut b = PimcBot::new(seed, Weights::default(), depth, samples);
    set_models(&mut b, 0.0); // don't use the model as a sampling prior
    b.conceal = strength;
    Box::new(b)
}

/// Attach the learned move prior / value net if the model files exist. The
/// files are produced by `junqi-cli train`; without them the ablation bots
/// behave exactly like the plain engine.
fn with_nets(mut b: PimcBot) -> PimcBot {
    if let Ok(text) = std::fs::read_to_string("models/policy-default.txt") {
        if let Some(p) = MovePrior::load(&text) {
            b.prior = Some(Arc::new(p));
        }
    }
    if let Ok(text) = std::fs::read_to_string("models/value-default.txt") {
        if let Some(v) = ValueNet::load(&text) {
            b.value = Some(Arc::new(v));
        }
    }
    b
}

fn model_guard_bot(seed: u64, guard: f32) -> Box<dyn Bot> {
    let mut b = PimcBot::new(seed, Weights::default(), 2, 4);
    set_models(&mut b, 1.0);
    b.belief_guard = guard;
    Box::new(b)
}

fn canonical_team_bot(seed: u64, w: Weights) -> Box<dyn Bot> {
    let mut b = PimcBot::new(seed, w, 3, 8);
    b.depth_four = 3;
    b.samples_four = 4;
    b.belief_guard = DEFAULT_BELIEF_GUARD;
    set_models(&mut b, 1.0);
    Box::new(b)
}

fn model_guard_double_eng_bot(seed: u64, guard: f32, double_eng: f32) -> Box<dyn Bot> {
    let mut b = PimcBot::new(seed, Weights::default(), 2, 4);
    set_models(&mut b, 1.0);
    b.belief_guard = guard;
    b.w.double_eng = double_eng;
    Box::new(b)
}

fn model_guard_ally_turns_bot(seed: u64, guard: f32) -> Box<dyn Bot> {
    let mut b = PimcBot::new(seed, Weights::default(), 2, 4);
    set_models(&mut b, 1.0);
    b.belief_guard = guard;
    b.ally_turns = true;
    Box::new(b)
}

fn make(kind: &str, seed: u64) -> Box<dyn Bot> {
    let w = Weights::default();
    match kind {
        "random" => Box::new(RandomBot::new(seed)),
        "greedy" => Box::new(GreedyBot::new(seed, w)),
        "pimc1" => Box::new(PimcBot::new(seed, w, 1, 4)),
        "pimc2" => Box::new(PimcBot::new(seed, w, 2, 4)),
        "pimc3" => Box::new(PimcBot::new(seed, w, 3, 2)),
        // Canonical default: depth 3 with 8 samples on the two-player map and
        // depth 3 with 4 on the four-player one, forward flag-defending layout
        // on both maps, the trained belief model if present, and the strong
        // structural guard prior (`DEFAULT_BELIEF_GUARD`). `pimc3s8` is the
        // same without the map override/model/guard; `pimc2` is the old
        // depth-2 reference every historical ablation in docs/AI.md is
        // measured against (`PimcBot::new` keeps guard 1.0 for that reason).
        "pimc" => {
            let mut b = PimcBot::new(seed, w, 3, 8);
            b.depth_four = 3;
            b.samples_four = 4;
            b.belief_guard = DEFAULT_BELIEF_GUARD;
            set_models(&mut b, 1.0);
            Box::new(b)
        }
        // Information-set search (one decision per belief set, see isset.rs).
        // `iss2` is the control: it should reproduce the plain depth-2 PIMC.
        "iss2" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.iss_k = 6;
            Box::new(b)
        }
        "iss3" => {
            let mut b = PimcBot::new(seed, w, 3, 4);
            b.iss_k = 6;
            Box::new(b)
        }
        "iss4" => {
            let mut b = PimcBot::new(seed, w, 4, 3);
            b.iss_k = 3;
            Box::new(b)
        }
        // Robustness check for the inner branching cap: the opponent node is
        // truncated to its most damaging moves, so a wide cap tests whether
        // that truncation is what limits `iss3`.
        "iss3k12" => {
            let mut b = PimcBot::new(seed, w, 3, 4);
            b.iss_k = 12;
            Box::new(b)
        }
        "iss2s8" => {
            let mut b = PimcBot::new(seed, w, 2, 8);
            b.iss_k = 6;
            Box::new(b)
        }
        // Ablations, for measuring what each part is worth.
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
        "pimc2nd" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.deaths = false;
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
        // Layout softmax temperature: unpredictable openings (deception).
        "pimc2lt10" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.layout_temp = 10.0;
            Box::new(b)
        }
        "pimc2lt30" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.layout_temp = 30.0;
            Box::new(b)
        }
        "pimc2mx10" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.policy_temp = 10.0;
            Box::new(b)
        }
        "pimc2mx40" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.policy_temp = 40.0;
            Box::new(b)
        }
        "pimc2mx120" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.policy_temp = 120.0;
            Box::new(b)
        }
        "pimc2c20" => conceal_bot(seed, 20.0, 2, 4),
        "pimc2c60" => conceal_bot(seed, 60.0, 2, 4),
        "pimc2c150" => conceal_bot(seed, 150.0, 2, 4),
        "pimc2sp05" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.setup_strength = 0.5;
            Box::new(b)
        }
        "pimc2sp10" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.setup_strength = 1.0;
            Box::new(b)
        }
        "pimc2sp20" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.setup_strength = 2.0;
            Box::new(b)
        }
        "pimc2lt80" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.layout_temp = 80.0;
            Box::new(b)
        }
        "pimc2b" => model_bot(seed, 1.0, 0.0, 2, 4),
        "pimc2ba" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            set_models(&mut b, 1.0);
            b.belief_ally = true;
            Box::new(b)
        }
        "pimc2g1" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.belief_guard = 1.0;
            Box::new(b)
        }
        // Previous defaults: edge layout had not been introduced yet (legacy
        // layout, uniform guard, no model); useful as a headline baseline.
        "pimc2old" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.layout_variant = 0;
            b.belief_guard = 1.0;
            Box::new(b)
        }
        k if k.strip_prefix("pimc2bg").map(|x| {
            !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit())
        }).unwrap_or(false) => {
            let g: f32 = k[7..].parse().unwrap_or(128.0);
            model_guard_bot(seed, g)
        }
        k if k.strip_prefix("pimc2bg128d").map(|x| {
            !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit())
        }).unwrap_or(false) => {
            let f: f32 = k[11..].parse().unwrap_or(0.0);
            model_guard_double_eng_bot(seed, 128.0, f)
        }
        "pimc2bg128at" => model_guard_ally_turns_bot(seed, 128.0),
        "pimc2b05" => model_bot(seed, 0.5, 0.0, 2, 4),
        "pimc2b2" => model_bot(seed, 2.0, 0.0, 2, 4),
        "pimc2bc" => model_bot(seed, 0.8, 0.35, 2, 4), // confidence-gated
        "pimc2bc2" => model_bot(seed, 1.2, 0.30, 2, 4),
        "pimc2nt" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.turns = false;
            Box::new(b)
        }
        k if k.strip_prefix("pimc3td").map(|x| {
            !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit())
        }).unwrap_or(false) => {
            let mut w = Weights::default();
            w.double_eng = k[7..].parse().unwrap_or(0.0);
            canonical_team_bot(seed, w)
        }
        "pimc3h" => {
            let mut b = PimcBot::new(seed, w, 3, 2);
            b.fixed_layout = true;
            Box::new(b)
        }
        "pimc2def" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.defensive_layout = true;
            Box::new(b)
        }
        k if k.starts_with("pimc2v") => {
            let v: u8 = k[6..].parse().unwrap_or(0);
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.layout_variant = v;
            Box::new(b)
        }
        // Old layout baseline: heuristic layout on every map. `pimc2` now
        // uses the flag-defending layout on both maps (`pimc2hm` reproduces
        // the old heuristic-layout behaviour for ablations).
        "pimc2hm" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.auto_defensive = false;
            Box::new(b)
        }
        "pimc2mix" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.defensive_mix = 0.5;
            Box::new(b)
        }
        "pimc2mix75" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.defensive_mix = 0.75;
            Box::new(b)
        }
        // Flag-race evaluation: material that can reach a flag in <=3 moves.
        "pimc2r" => {
            let mut w = Weights::default();
            w.race = 0.01;
            Box::new(PimcBot::new(seed, w, 2, 4))
        }
        "pimc2r3" => {
            let mut w = Weights::default();
            w.race = 0.03;
            Box::new(PimcBot::new(seed, w, 2, 4))
        }
        // Endgame depth extension: (max hidden enemies, depth).
        "pimc2e3" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.endgame = Some((6, 3));
            Box::new(b)
        }
        "pimc2e4" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.endgame = Some((6, 4));
            Box::new(b)
        }
        // Chance-node resolution of hidden fights (measured 0.26: weaker).
        "pimc2ch" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.chance = true;
            Box::new(b)
        }
        // Structural belief: mines/bombs screen the flag (see docs/AI.md).
        "pimc2g" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.belief_guard = 4.0;
            Box::new(b)
        }
        "pimc2s16g" => {
            let mut b = PimcBot::new(seed, w, 2, 16);
            b.belief_guard = 4.0;
            Box::new(b)
        }
        "pimc2g8" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.belief_guard = 8.0;
            Box::new(b)
        }
        k if k.strip_prefix("pimc2g").map(|x| {
            !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit())
        }).unwrap_or(false) => {
            let g: f32 = k[6..].parse().unwrap_or(1.0);
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.belief_guard = g;
            Box::new(b)
        }
        // Optimistic aggregation over 16 samples: average only the best k.
        "pimc2op4" => {
            let mut b = PimcBot::new(seed, w, 2, 16);
            b.decide = Decide::Optimistic(4);
            Box::new(b)
        }
        "pimc2op8" => {
            let mut b = PimcBot::new(seed, w, 2, 16);
            b.decide = Decide::Optimistic(8);
            Box::new(b)
        }
        // Generic sweep name: pimc<depth>s<samples>[w<root width>], e.g.
        // pimc3s4 / pimc2s16 / pimc4s8w12. Keeps parameter sweeps out of this
        // list.
        _ => {
            if let Some(rest) = kind.strip_prefix("pimc") {
                if let Some((d, rest)) = rest.split_once('s') {
                    // `pimc<depth>s<samples>` plus optional tags in any order:
                    // `m` = late-move reductions, `w<k>` = root width,
                    // `e<k>` = search one ply deeper once at most k enemy
                    // pieces are still unrevealed.
                    let bytes = rest.as_bytes();
                    let mut i = 0;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    let samples: u32 = rest[..i].parse().unwrap_or(0);
                    let mut width = 0usize;
                    let mut endgame = 0usize;
                    let mut lmr = false;
                    while i < bytes.len() {
                        let tag = bytes[i];
                        i += 1;
                        let start = i;
                        while i < bytes.len() && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                        let v: usize = rest[start..i].parse().unwrap_or(0);
                        match tag {
                            b'w' => width = v,
                            b'e' => endgame = v,
                            b'm' => lmr = true,
                            _ => {}
                        }
                    }
                    if let (Ok(depth), true) = (d.parse::<u32>(), samples > 0) {
                        let depth = depth.max(1);
                        let mut b = PimcBot::new(seed, w, depth, samples);
                        b.root_width = width;
                        b.lmr = lmr;
                        if endgame > 0 {
                            b.endgame = Some((endgame, depth + 1));
                        }
                        return Box::new(b);
                    }
                }
            }
            // Learned nets. `pimc2p<W>` = move prior with weight W (eval units),
            // `pimc2v<P>` = value net with weight P/100, `pimc2pv` = both at the
            // default weights, `pimc2pk<K>` = prior used only to prune the root
            // to K candidates.
            if let Some(rest) = kind.strip_prefix("pimc2") {
                if rest == "pv" {
                    let mut b = with_nets(PimcBot::new(seed, w, 2, 4));
                    b.prior_w = 150.0;
                    b.value_w = 1.0;
                    return Box::new(b);
                }
                if let Some(k) = rest.strip_prefix("pk") {
                    if let Ok(k) = k.parse::<usize>() {
                        let mut b = with_nets(PimcBot::new(seed, w, 2, 4));
                        b.prior_topk = k.max(1);
                        return Box::new(b);
                    }
                }
                if let Some(x) = rest.strip_prefix('p') {
                    let mut b = with_nets(PimcBot::new(seed, w, 2, 4));
                    b.prior_w = x.parse().unwrap_or(150.0);
                    return Box::new(b);
                }
                if let Some(x) = rest.strip_prefix('v') {
                    let mut b = with_nets(PimcBot::new(seed, w, 2, 4));
                    b.value_w = x.parse::<f32>().unwrap_or(100.0) / 100.0;
                    return Box::new(b);
                }
            }
            panic!("unknown bot {}", kind)
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().cloned().unwrap_or_else(|| "help".into());
    // One game at a time may use every core. The self-play generators already
    // run many games in parallel, so their bots stay single threaded.
    if cmd != "learn" && cmd != "train" {
        // JUNQI_THREADS overrides the core count, e.g. to leave cores free or
        // to benchmark how a fixed budget scales with thread count.
        let threads = std::env::var("JUNQI_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(junqi_ai::progress::cores);
        junqi_ai::set_default_threads(threads);
    }
    match cmd.as_str() {
        "bench" => bench(&args),
        "speed" => speed(&args),
        "match" => match_pair(&args),
        "team" => team_match(&args),
        "learn" => learn(&args),
        "train" => train_nets(&args),
        "why" => why(&args),
        "deception" => deception(&args),
        "play" => play(&args),
        "adapter" => adapter::run(),
        _ => {
            println!("junqi commands:");
            println!("  bench  [--games N] [--map two|four]");
            println!("  match  --a BOT --b BOT [--games N] [--map two|four] [--vis dark|all]");
            println!("  team   --a BOT --b BOT [--games N] [--vis dark|all]   (four players, two teams)");
            println!("  learn  [--games N] [--epochs N] [--lr X] [--map two|four]  (train hidden-piece beliefs)");
            println!("  train  [--games N] [--epochs N] [--map two|four]  (train the move prior + value net)");
            println!("  why    [--games N] [--bot BOT] [--map two|four]   (describe what the engine does)");
            println!("  deception [--games N] [--map two|four]   (measure how predictable each bot's layout is)");
            println!("  play   [--map two|four] [--vis dark|all] [--seat 0|2] [--bot pimc]");
            println!("  adapter   JSON line protocol on stdin/stdout (see docs/ADAPTER.md)");
        }
    }
}

/// Time one decision of a bot on a fixed, reproducible position. Match timing
/// mixes in how the opponent plays, so it cannot compare two search variants:
/// this plays the same warm-up moves for every bot and then times the same
/// decision, which is what a search change should be judged on.
fn speed(args: &[String]) {
    let kind = arg(args, "--bot", "pimc");
    let map = MapKind::parse(&arg(args, "--map", "two")).expect("bad map");
    let plies: u32 = num(args, "--plies", 24);
    let reps: u32 = num(args, "--reps", 3);
    let board = Arc::new(Board::new(map));
    let mut g = Game::new(board.clone(), Visibility::Dark);
    for p in 0..4u8 {
        if !g.seats[p as usize] {
            continue;
        }
        let mut rng = Rng::new(11 + p as u64);
        for (n, c) in defensive_layout(&board, p, &mut rng) {
            g.force_place(p, n, c);
        }
    }
    let mut warm = make("greedy", 5);
    for _ in 0..plies {
        if g.status != Status::Playing {
            break;
        }
        match warm.choose(&g, g.turn) {
            Some(m) => {
                g.apply(m);
            }
            None => break,
        }
    }
    let mut bot = make(&kind, 3);
    let seat = g.turn;
    let mut best = f64::MAX;
    for _ in 0..reps.max(1) {
        let t = std::time::Instant::now();
        let _ = bot.choose(&g, seat);
        best = best.min(t.elapsed().as_secs_f64() * 1000.0);
    }
    println!(
        "{:<10} map={} ply={} -> {:.1} ms (best of {})",
        kind,
        map.name(),
        g.ply,
        best,
        reps.max(1)
    );
}

fn bench(args: &[String]) {
    let games: u32 = num(args, "--games", 2);
    let map = MapKind::parse(&arg(args, "--map", "two")).expect("bad map");
    let kinds = ["random", "greedy", "pimc1", "pimc2"];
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
    let kb = arg(args, "--b", "pimc");
    // Replication: repeat a headline match with another independent seed.
    // Without --seed the historical defaults are kept so old tables reproduce
    // bit for bit.
    let (sa, sb, arena) = match args.iter().position(|x| x == "--seed") {
        Some(i) => {
            let s: u64 = args.get(i + 1).and_then(|v| v.parse().ok()).expect("--seed");
            (s, s ^ 6, s)
        }
        None => (3, 9, 4242),
    };
    let mut a = make(&ka, sa);
    let mut b = make(&kb, sb);
    let st = match_bots(a.as_mut(), b.as_mut(), map, vis, games, arena, 400);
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
    let ka = arg(args, "--a", "pimc");
    let kb = arg(args, "--b", "greedy");
    let seed: u64 = num(args, "--seed", 900u64);
    let (mut aw, mut bw, mut dr) = (0u32, 0u32, 0u32);
    let mut ms = 0.0f64;
    for i in 0..games {
        let mut s0 = make(&ka, seed + 100 + i as u64);
        let mut s1 = make(&kb, seed + 200 + i as u64);
        let mut s2 = make(&ka, seed + 300 + i as u64);
        let mut s3 = make(&kb, seed + 400 + i as u64);
        let r = junqi_ai::arena::play_game4(
            s0.as_mut(),
            s1.as_mut(),
            s2.as_mut(),
            s3.as_mut(),
            vis,
            seed + i as u64 * 17,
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

/// Train the move prior and the value net from self-play, then print the
/// weights that matter most. The weights are the explanation: a positive
/// "eat_flag" weight says the engine learned to value taking the flag, a
/// positive "eng_x_mines" says engineers are worth more while enemy mines
/// remain.
fn train_nets(args: &[String]) {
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
fn show(name: &str, w: &[f32], names: &[&str]) {
    let mut idx: Vec<usize> = (0..w.len()).collect();
    idx.sort_by(|&a, &b| w[b].abs().partial_cmp(&w[a].abs()).unwrap());
    let parts: Vec<String> = idx
        .iter()
        .take(8)
        .map(|&i| format!("{}{:+.3}", names[i], w[i]))
        .collect();
    println!("  {}: {}", name, parts.join("  "));
}

/// Train the hidden-piece belief model from self-play and print its accuracy.
fn learn(args: &[String]) {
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
        checkpoint_every: num(args, "--checkpoint", 20u32),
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

/// Measure how hard each bot's opening layout is to read from position alone.
/// A lower predictability score means an opponent with a learned position
/// prior would guess the pieces less well (better concealment/deception).
fn deception(args: &[String]) {
    use junqi_ai::setup_prior::SetupPrior;
    let games: u32 = num(args, "--games", 20);
    let map = MapKind::parse(&arg(args, "--map", "two")).expect("bad map");
    let mode = arg(args, "--mode", "moves");
    let board = Arc::new(Board::new(map));
    let kinds = [
        "pimc2", "pimc2def", "pimc2c20", "pimc2c60", "pimc2c150", "greedy",
    ];
    if mode == "layout" {
        // Positional predictability of the opening setup under a fixed scout.
        let scout = SetupPrior::learn(&board, |b, p, r| junqi_core::heuristic_layout(b, p, r, 1), 300, 1.0);
        println!("deception(mode=layout) map={} layouts={} (lower = harder to read)", map.name(), games);
        for kind in kinds {
            let mut rng = Rng::new(4242);
            let mut bot = make(kind, 7);
            let mut sum = 0.0f32;
            for _ in 0..games {
                sum += scout.predictability(&board, &bot.layout(&board, 0, &mut rng));
            }
            println!("  {:>10}  predictability {:+.4}", kind, sum / games.max(1) as f32);
        }
        return;
    }
    // mode=moves: how well can a fixed belief-model reader identify a bot's
    // pieces from their *public behaviour* during self-play? Lower = better
    // in-play concealment. This is the adversarial "reader vs concealer" test.
    let reader = std::fs::read_to_string("models/belief-default.txt")
        .ok()
        .and_then(|t| BeliefModel::load(&t))
        .expect("models/belief-default.txt needed for --mode moves");
    println!("deception(mode=moves) map={} games={} (lower read% = better concealment)", map.name(), games);
    for kind in kinds {
        let mut ok = 0usize;
        let mut total = 0usize;
        for gi in 0..games {
            let mut rng = Rng::new(900 + gi as u64);
            let mut a = make(kind, 11 + gi as u64);
            let mut b = make(kind, 22 + gi as u64);
            let mut g = Game::with_seats(board.clone(), Visibility::Dark, [true, false, true, false]);
            for (n, c) in a.layout(&board, 0, &mut rng) { g.force_place(0, n, c); }
            for (n, c) in b.layout(&board, 2, &mut rng) { g.force_place(2, n, c); }
            let mut ply = 0;
            while g.status == Status::Playing && ply < 300 {
                ply += 1;
                let seat = g.turn;
                let mv = match if seat == 0 { a.choose(&g, 0) } else { b.choose(&g, 2) } {
                    Some(m) => m, None => break,
                };
                let mover = g.owner[mv.from as usize];
                let truth = g.code[mv.from as usize];
                g.apply(mv);
                // After the move, if our piece survived at `to`, ask the reader.
                if g.owner[mv.to as usize] != mover || truth == FLAG || truth == MINE {
                    continue;
                }
                let f = junqi_ai::features(&g, mover, mv.to);
                let avail = [1u8; NUM_CODES];
                let p = reader.posterior(&f, &avail);
                let mut best = 0usize;
                for c in 1..NUM_CODES { if p[c] > p[best] { best = c; } }
                if best == truth as usize { ok += 1; }
                total += 1;
            }
        }
        let pct = if total == 0 { 0.0 } else { ok as f32 / total as f32 * 100.0 };
        println!("  {:>10}  read {:.1}%  ({} moves)", kind, pct, total);
    }
}

/// Play a few games and describe what the engine does, move by move.
fn why(args: &[String]) {
    use std::sync::Arc;
    let games: u32 = num(args, "--games", 6);
    let map = MapKind::parse(&arg(args, "--map", "two")).expect("bad map");
    let kind = arg(args, "--bot", "pimc");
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

fn play(args: &[String]) {
    let map = MapKind::parse(&arg(args, "--map", "two")).expect("bad map");
    let vis = Visibility::parse(&arg(args, "--vis", "all")).expect("bad visibility");
    let seat: u8 = num(args, "--seat", 0);
    let bot_kind = arg(args, "--bot", "pimc");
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
