mod adapter;

use std::sync::Arc;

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

fn make(kind: &str, seed: u64) -> Box<dyn Bot> {
    let w = Weights::default();
    match kind {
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
        "play" => play(&args),
        "adapter" => adapter::run(),
        _ => {
            println!("junqi commands:");
            println!("  bench  [--games N] [--map two|four]");
            println!("  match  --a BOT --b BOT [--games N] [--map two|four] [--vis dark|all]");
            println!("  team   --a BOT --b BOT [--games N] [--vis dark|all]   (four players, two teams)");
            println!("  train  [--rounds N] [--games N] [--depth D] [--samples S] [--map two|four]");
            println!("  tune   [--iters N] [--games N] [--depth D] [--samples S] [--map two|four]");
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
