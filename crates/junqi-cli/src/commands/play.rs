use std::sync::Arc;

use junqi_core::*;

use crate::bots::*;
use crate::util::*;

pub(crate) fn play(args: &[String]) {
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

pub(crate) fn print_board(g: &Game, viewer: u8) {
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
