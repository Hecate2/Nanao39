
use junqi_ai::*;
use junqi_core::*;

use crate::bots::*;
use crate::util::*;

/// Play a few games and describe what the engine does, move by move.
pub(crate) fn why(args: &[String]) {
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

