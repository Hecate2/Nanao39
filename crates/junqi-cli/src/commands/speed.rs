use std::sync::Arc;

use junqi_core::*;

use crate::bots::*;
use crate::util::*;

/// Time one decision of a bot on a fixed, reproducible position. Match timing
/// mixes in how the opponent plays, so it cannot compare two search variants:
/// this plays the same warm-up moves for every bot and then times the same
/// decision, which is what a search change should be judged on.
pub(crate) fn speed(args: &[String]) {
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

