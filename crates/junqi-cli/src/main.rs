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
        other => panic!("unknown bot {}", other),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().cloned().unwrap_or_else(|| "help".into());
    match cmd.as_str() {
        "bench" => bench(&args),
        "train" => train(&args),
        "play" => play(&args),
        "adapter" => adapter::run(),
        _ => {
            println!("junqi commands:");
            println!("  bench  [--games N] [--map two|four]");
            println!("  train  [--rounds N] [--games N] [--depth D] [--samples S] [--map two|four]");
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
