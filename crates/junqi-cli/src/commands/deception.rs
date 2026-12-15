use std::sync::Arc;

use junqi_ai::*;
use junqi_core::*;

use crate::bots::*;
use crate::util::*;

/// Measure how hard each bot's opening layout is to read from position alone.
/// A lower predictability score means an opponent with a learned position
/// prior would guess the pieces less well (better concealment/deception).
pub(crate) fn deception(args: &[String]) {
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

