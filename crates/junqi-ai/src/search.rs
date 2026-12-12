use junqi_core::*;

use crate::eval::{eval, quick_value, Weights};

pub const WIN: f32 = 1.0e6;

/// Depth limited alpha-beta search. Values are from the point of view of
/// `team`; both players of a team share one value.
pub fn search(g: &mut Game, depth: u32, alpha0: f32, beta0: f32, team: u8, w: &Weights) -> f32 {
    match g.status {
        Status::Finished { winner } => {
            return if winner == team {
                WIN - g.ply as f32
            } else {
                -WIN + g.ply as f32
            };
        }
        Status::Draw => return 0.0,
        Status::Playing => {}
    }
    if depth == 0 {
        return eval(g, team, w);
    }
    if g.teams[g.turn as usize] != team {
        let v = search(g, depth, -beta0, -alpha0, 1 - team, w);
        return -v;
    }
    let mut moves = g.legal_moves();
    if moves.is_empty() {
        return eval(g, team, w);
    }
    order(g, &mut moves);
    let mut alpha = alpha0;
    let mut best = -WIN * 2.0;
    for mv in moves {
        let mut c = g.clone_light();
        c.apply(mv);
        let v = search(&mut c, depth - 1, alpha, beta0, team, w);
        if v > best {
            best = v;
        }
        if best > alpha {
            alpha = best;
        }
        if alpha >= beta0 {
            break;
        }
    }
    best
}

/// Try captures first, then moves toward the enemy.
pub fn order(g: &Game, moves: &mut Vec<Mv>) {
    let mut keyed: Vec<(f32, Mv)> = moves
        .iter()
        .map(|&m| {
            let def = g.code[m.to as usize];
            let mut k = 0.0;
            if def != EMPTY {
                k += 50.0 + quick_value(def);
            } else {
                let r = g.b.local_row(m.to) as f32;
                k += (6.0 - r) * 0.1;
            }
            (k, m)
        })
        .collect();
    keyed.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    moves.clear();
    moves.extend(keyed.into_iter().map(|(_, m)| m));
}
