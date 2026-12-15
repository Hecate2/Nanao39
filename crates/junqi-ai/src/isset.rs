//! Information-set search over a set of sampled worlds.
//!
//! PIMC decides each move of the tree inside one sampled world. Below the root
//! that is *strategy fusion*: a player who does not know the world cannot pick
//! the move that is best in it. Measured (docs/AI.md): depth-3 PIMC scores 0.42
//! against depth 2, and the extra ply is not the whole story — the per-world
//! decisions below the root are.
//!
//! Here one decision is taken for the whole belief set: a move is scored by its
//! average value over every world still consistent with what we know, and the
//! *same* move is applied to all of them. An opponent move is public, so it
//! filters the belief: worlds where it is illegal drop out and the rest
//! continue as a smaller set. The sampled world is still our belief (so the
//! search still assumes the opponent can see our hidden pieces — that "omnis-
//! cient opponent" bias is what keeps it conservative, see docs/AI.md); only
//! the fusion is removed, which makes this an isolated single-variable change.

use junqi_core::*;

use crate::eval::{eval_t, PosTable, Weights};
use crate::search::{order_vec, quiesce_t, QUIESCE_DEPTH, WIN};

fn terminal(g: &Game, winner: u8, team: u8) -> f32 {
    if winner == team {
        WIN - g.ply as f32
    } else {
        -WIN + g.ply as f32
    }
}

/// Union of the moves of the player to move. Our own moves do not depend on
/// the hidden identities of enemy pieces, so the union is only needed for the
/// opponent: a mine cannot move in the world where it is a mine and can move
/// in the world where it is not.
fn union_moves(live: &[&Game], turn: u8) -> Vec<Mv> {
    let mut out: Vec<Mv> = Vec::new();
    for g in live {
        for m in g.moves_for(turn) {
            if !out.contains(&m) {
                out.push(m);
            }
        }
    }
    order_vec(live[0], &mut out);
    out
}

/// Mean value of a world set from `team`'s point of view.
///
/// `depth` counts plies from this node. Every world in `worlds` shares the same
/// public history; they differ only in the identities we cannot see.
fn value(
    worlds: &[Game],
    depth: u32,
    team: u8,
    w: &Weights,
    tbl: &PosTable,
    k: usize,
) -> f32 {
    let n = worlds.len() as f32;
    let mut fixed = 0.0f32;
    let mut live: Vec<&Game> = Vec::with_capacity(worlds.len());
    for g in worlds {
        match g.status {
            Status::Finished { winner } => fixed += terminal(g, winner, team),
            Status::Draw => {}
            Status::Playing => live.push(g),
        }
    }
    if live.is_empty() {
        return fixed / n;
    }
    // Quiescence is per world on purpose: it is a leaf heuristic (search only
    // forced captures), not a strategic decision, and the PIMC baseline uses
    // it too, so both sides of the A/B get it.
    if depth == 0 {
        let mut s = fixed;
        for g in &live {
            let mut c = g.clone_light();
            s += quiesce_t(
                &mut c,
                QUIESCE_DEPTH,
                f32::NEG_INFINITY,
                f32::INFINITY,
                team,
                w,
                tbl,
            );
        }
        return s / n;
    }
    let turn = live[0].turn;
    let ours = live[0].teams[turn as usize] == team;
    let mut cand = if ours {
        // One information set, one decision: our own legality is world
        // independent (we know our pieces; occupancy is public).
        live[0].moves_for(turn)
    } else {
        union_moves(&live, turn)
    };
    if cand.is_empty() {
        let mut s = fixed;
        for g in &live {
            s += eval_t(g, team, w, tbl);
        }
        return s / n;
    }
    if k > 0 && cand.len() > k {
        order_vec(live[0], &mut cand);
        cand.truncate(k);
    }
    let mut best = if ours {
        f32::NEG_INFINITY
    } else {
        f32::INFINITY
    };
    for mv in cand {
        let mut children: Vec<Game> = Vec::with_capacity(live.len());
        for g in &live {
            let mut c = g.clone_light();
            c.turn = turn;
            // An illegal move only means "this world is ruled out by the
            // observed move", not an error.
            if c.apply_reported_silent(mv, Reported::Auto).is_err() {
                continue;
            }
            children.push(c);
        }
        if children.is_empty() {
            continue;
        }
        // Unconditional expectation: worlds that the move rules out must not
        // be renormalised away, or a move that is only legal in one unlikely
        // world would look as good as one legal everywhere.
        let p = children.len() as f32 / n;
        let v = fixed / n + p * value(&children, depth - 1, team, w, tbl, k);
        best = if ours { best.max(v) } else { best.min(v) };
    }
    if !best.is_finite() {
        let mut s = fixed;
        for g in &live {
            s += eval_t(g, team, w, tbl);
        }
        return s / n;
    }
    best
}

/// Score every root move for one belief set. The returned vector is aligned
/// with `moves` (the caller's root move list), so it plugs into the existing
/// aggregation in `PimcBot::choose` unchanged.
///
/// Root moves are independent, so they are spread over threads; the worlds
/// inside one move stay together, which is what keeps each decision an
/// information-set decision.
pub fn root_scores(
    worlds: &[Game],
    seat: u8,
    team: u8,
    moves: &[Mv],
    depth: u32,
    k: usize,
    w: &Weights,
    threads: usize,
) -> Vec<f32> {
    if worlds.is_empty() || moves.is_empty() {
        return vec![f32::NEG_INFINITY; moves.len()];
    }
    let nth = threads.clamp(1, moves.len());
    let mut out = vec![0.0f32; moves.len()];
    let tbl = PosTable::new(&worlds[0].b, w);
    if nth <= 1 {
        for (i, &mv) in moves.iter().enumerate() {
            out[i] = root_value(worlds, seat, team, mv, depth, k, w, &tbl);
        }
        return out;
    }
    let per = moves.len().div_ceil(nth);
    std::thread::scope(|sc| {
        let mut hs = Vec::new();
        let tbl = &tbl;
        for t in 0..nth {
            let lo = t * per;
            let hi = ((t + 1) * per).min(moves.len());
            if lo >= hi {
                continue;
            }
            hs.push((
                lo,
                sc.spawn(move || {
                    moves[lo..hi]
                        .iter()
                        .map(|&mv| root_value(worlds, seat, team, mv, depth, k, w, tbl))
                        .collect::<Vec<f32>>()
                }),
            ));
        }
        for (lo, h) in hs {
            for (i, v) in h.join().expect("iss thread").into_iter().enumerate() {
                out[lo + i] = v;
            }
        }
    });
    out
}

#[allow(clippy::too_many_arguments)]
fn root_value(
    worlds: &[Game],
    seat: u8,
    team: u8,
    mv: Mv,
    depth: u32,
    k: usize,
    w: &Weights,
    tbl: &PosTable,
) -> f32 {
    let mut children: Vec<Game> = Vec::with_capacity(worlds.len());
    for g in worlds {
        let mut c = g.clone_light();
        c.turn = seat;
        if c.apply_reported_silent(mv, Reported::Auto).is_err() {
            continue;
        }
        children.push(c);
    }
    if children.is_empty() {
        return f32::NEG_INFINITY;
    }
    value(&children, depth - 1, team, w, tbl, k)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn game() -> Game {
        let b = Arc::new(Board::new(MapKind::Two));
        Game::with_seats(b, Visibility::All, [true, false, true, false])
    }

    #[test]
    fn scores_are_aligned_and_finite() {
        let mut g = game();
        g.force_place(0, g.b.node(2, 1, 1), ENG);
        g.force_place(2, g.b.node(2, 5, 1), ENG);
        g.force_place(2, g.b.node(2, 5, 2), PLT);
        g.turn = 0;
        let mut rng = Rng::new(9);
        let dets: Vec<Game> = (0..3).map(|_| g.determinize(0, &mut rng)).collect();
        let moves = g.moves_for(0);
        let s = root_scores(&dets, 0, 0, &moves, 3, 6, &Weights::default(), 2);
        assert_eq!(s.len(), moves.len());
        assert!(s.iter().all(|v| v.is_finite()), "{:?}", s);
    }

    #[test]
    fn takes_the_flag() {
        let mut g = game();
        let flag = g.b.hq[2][0];
        let adj = g.b.node(2, 5, 2);
        g.force_place(2, flag, FLAG);
        g.force_place(2, g.b.node(2, 1, 1), ENG);
        g.force_place(0, adj, ENG);
        g.turn = 0;
        let mut rng = Rng::new(1);
        for depth in [2u32, 3] {
            for samples in [1u32, 3] {
                let dets: Vec<Game> =
                    (0..samples).map(|_| g.determinize(0, &mut rng)).collect();
                let moves = g.moves_for(0);
                let s = root_scores(&dets, 0, 0, &moves, depth, 6, &Weights::default(), 1);
                let mut bi = 0;
                for i in 0..moves.len() {
                    if s[i] > s[bi] {
                        bi = i;
                    }
                }
                assert_eq!(moves[bi].to, flag, "d{} s{} picks {:?}", depth, samples, moves[bi]);
            }
        }
    }

    /// Worlds are averaged, so a move must be chosen for the set as a whole:
    /// scoring the same set twice must give the same values, and reversing the
    /// world order must not change them either.
    #[test]
    fn scores_do_not_depend_on_world_order() {
        let mut g = game();
        g.force_place(0, g.b.node(2, 5, 1), CIC);
        g.force_place(2, g.b.node(2, 5, 2), PLT);
        g.force_place(2, g.b.node(2, 4, 2), ENG);
        g.force_place(2, g.b.node(2, 2, 2), BOMB);
        g.turn = 0;
        let mut rng = Rng::new(11);
        let a: Vec<Game> = (0..4).map(|_| g.determinize(0, &mut rng)).collect();
        let mut b = a.clone();
        b.reverse();
        let moves = g.moves_for(0);
        let sa = root_scores(&a, 0, 0, &moves, 3, 8, &Weights::default(), 1);
        let sb = root_scores(&b, 0, 0, &moves, 3, 8, &Weights::default(), 1);
        for i in 0..moves.len() {
            assert!(
                (sa[i] - sb[i]).abs() < 1.0,
                "move {:?}: {} vs {}",
                moves[i],
                sa[i],
                sb[i]
            );
        }
    }
}
