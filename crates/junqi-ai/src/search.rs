use junqi_core::*;

use crate::eval::{eval, quick_value, Weights};
use crate::features::encode;
use crate::net::Net;

pub const WIN: f32 = 1.0e6;
/// Extra plies of captures searched at the leaves.
pub const QUIESCE_DEPTH: u32 = 4;
/// Scale of the value network output, roughly the range of the hand score.
pub const NET_SCALE: f32 = 900.0;

/// What a leaf is worth: the hand score, the value network, or a mix.
pub enum Leaf<'a> {
    Hand(&'a Weights),
    Net(&'a Weights, &'a Net, f32),
}

impl Leaf<'_> {
    pub fn value(&self, g: &Game, team: u8) -> f32 {
        match self {
            Leaf::Hand(w) => eval(g, team, w),
            Leaf::Net(w, net, mix) => {
                let hand = eval(g, team, w);
                let learned = net.predict(&encode(g, team)) * NET_SCALE;
                (1.0 - mix) * hand + mix * learned
            }
        }
    }

    /// Cheap value for the capture search: the network is too slow to call at
    /// every capture node, so quiescence keeps using the hand score.
    pub fn quick(&self, g: &Game, team: u8) -> f32 {
        match self {
            Leaf::Hand(w) => eval(g, team, w),
            Leaf::Net(w, _, _) => eval(g, team, w),
        }
    }
}

/// Depth limited alpha-beta search. Values are from the point of view of
/// `team`; both players of a team share one value.
pub fn search(
    g: &mut Game,
    depth: u32,
    alpha0: f32,
    beta0: f32,
    team: u8,
    leaf: &Leaf,
    quiet: bool,
) -> f32 {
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
        return if quiet {
            quiesce(g, QUIESCE_DEPTH, alpha0, beta0, team, leaf)
        } else {
            leaf.value(g, team)
        };
    }
    if g.teams[g.turn as usize] != team {
        return -search(g, depth, -beta0, -alpha0, 1 - team, leaf, quiet);
    }
    let mut moves = g.legal_moves();
    if moves.is_empty() {
        return leaf.quick(g, team);
    }
    order(g, &mut moves);
    let mut alpha = alpha0;
    let mut best = -WIN * 2.0;
    let mut first = true;
    for mv in moves {
        let mut c = g.clone_light();
        c.apply(mv);
        // Principal variation search: later moves only get a null window and
        // are re-searched when they beat the best value so far.
        let mut v = if first {
            search(&mut c, depth - 1, alpha, beta0, team, leaf, quiet)
        } else {
            search(&mut c, depth - 1, alpha, alpha + 1.0, team, leaf, quiet)
        };
        if !first && v > alpha && v < beta0 {
            v = search(&mut c, depth - 1, alpha, beta0, team, leaf, quiet);
        }
        first = false;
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

/// Search only captures until the position is quiet. This removes most of the
/// horizon effect: a capture that is left hanging at the depth limit still
/// gets punished.
pub fn quiesce(g: &mut Game, q: u32, alpha0: f32, beta0: f32, team: u8, leaf: &Leaf) -> f32 {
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
    let stand = leaf.quick(g, team);
    if q == 0 {
        return stand;
    }
    if g.teams[g.turn as usize] != team {
        return -quiesce(g, q, -beta0, -alpha0, 1 - team, leaf);
    }
    let mut alpha = if stand > alpha0 { stand } else { alpha0 };
    if alpha >= beta0 {
        return stand;
    }
    let mut moves = g.legal_moves();
    moves.retain(|&m| g.code[m.to as usize] != EMPTY);
    if moves.is_empty() {
        return stand;
    }
    order(g, &mut moves);
    let mut best = stand;
    for mv in moves {
        let mut c = g.clone_light();
        c.apply(mv);
        let v = -quiesce(&mut c, q - 1, -beta0, -alpha, 1 - team, leaf);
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

/// Captures first, biggest victim first, then moves toward the enemy.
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
