use junqi_core::*;

use crate::eval::{eval, quick_value, Weights};

pub const WIN: f32 = 1.0e6;
/// Extra plies of captures searched at the leaves.
pub const QUIESCE_DEPTH: u32 = 4;

/// What each seat's *opponent* still cannot identify, by code: the public
/// piece pool of that seat. `pools[owner][code]` counts the pieces that are
/// neither publicly revealed (`known`) nor visible to everyone (open mode).
///
/// This is what makes a hidden fight a chance node instead of a certainty.
/// Without it, `search` resolves every capture from the sampled world, where
/// the opponent can see our hidden pieces — it dodges our 司令 and bombs it
/// exactly. The sampled world is *our* belief; it must not be the opponent's
/// knowledge as well. Measured consequence: extra samples made the bot more
/// cautious and weaker (docs/AI.md).
pub type Pools = [[f32; NUM_CODES]; 4];

pub fn public_pools(g: &Game) -> Pools {
    let mut pools = [[0.0f32; NUM_CODES]; 4];
    for p in 0..4 {
        for c in 1..NUM_CODES {
            pools[p][c] = code_count(c as u8) as f32;
        }
    }
    for i in 0..g.b.n {
        let o = g.owner[i];
        if o as usize >= 4 {
            continue;
        }
        // In open mode every piece is public, so a hidden fight cannot happen.
        let c = if g.vis == Visibility::All {
            g.code[i]
        } else {
            g.known[i]
        };
        if c != EMPTY && (c as usize) < NUM_CODES {
            pools[o as usize][c as usize] -= 1.0;
        }
    }
    for p in 0..4 {
        for c in 0..NUM_CODES {
            pools[p][c] = pools[p][c].max(0.0);
        }
    }
    pools
}

/// Value of a capture whose defender is hidden from the mover: average over
/// the three (or four) possible fight outcomes, weighted by the public pool of
/// the defender's owner. Each outcome leads to a concrete position, so this is
/// an exact chance node over identities — not a sampled guess.
fn chance_value(
    g: &Game,
    mv: Mv,
    depth: u32,
    team: u8,
    w: &Weights,
    quiet: bool,
    pools: &Pools,
) -> Option<f32> {
    let to = mv.to as usize;
    let owner = g.owner[to];
    if owner as usize >= 4 {
        return None;
    }
    let att = g.code[mv.from as usize];
    let row = g.b.local_row(to as u32);
    let hq = g.b.nk[to] == NodeKind::Hq;
    let pool = &pools[owner as usize];
    let (mut p_win, mut p_lose, mut p_both, mut p_flag, mut total) = (0.0f32, 0.0, 0.0, 0.0, 0.0);
    for c in 1..NUM_CODES as u8 {
        // Starting-placement rules still hold for an unseen piece.
        if c == FLAG && !hq {
            continue;
        }
        if c == MINE && row < 5 {
            continue;
        }
        if c == BOMB && row == 1 {
            continue;
        }
        let wt = pool[c as usize];
        if wt <= 0.0 {
            continue;
        }
        total += wt;
        match fight(att, c) {
            Fight::AttackerWins => p_win += wt,
            Fight::DefenderWins => p_lose += wt,
            Fight::BothDie => p_both += wt,
            Fight::FlagTaken => p_flag += wt,
            Fight::Moved => {}
        }
    }
    if total <= 0.0 {
        return None; // nothing hidden here (e.g. open mode): resolve normally
    }
    // Full windows: averaging bounds would misrank, the same failure mode the
    // root already avoids by giving every root move a full window.
    let mut v = 0.0;
    for (p, rep) in [
        (p_win, Reported::Win),
        (p_lose, Reported::Lose),
        (p_both, Reported::Both),
        (p_flag, Reported::Flag),
    ] {
        if p <= 0.0 {
            continue;
        }
        let mut c = g.clone_light();
        if c.apply_reported(mv, rep).is_err() {
            continue;
        }
        v += (p / total)
            * search(
                &mut c,
                depth - 1,
                f32::NEG_INFINITY,
                f32::INFINITY,
                team,
                w,
                quiet,
                pools,
            );
    }
    Some(v)
}

/// Depth limited alpha-beta search. Values are from the point of view of
/// `team`; both players of a team share one value.
pub fn search(
    g: &mut Game,
    depth: u32,
    alpha0: f32,
    beta0: f32,
    team: u8,
    w: &Weights,
    quiet: bool,
    pools: &Pools,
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
            quiesce(g, QUIESCE_DEPTH, alpha0, beta0, team, w)
        } else {
            eval(g, team, w)
        };
    }
    if g.teams[g.turn as usize] != team {
        return -search(g, depth, -beta0, -alpha0, 1 - team, w, quiet, pools);
    }
    let mut moves = g.legal_moves();
    if moves.is_empty() {
        return eval(g, team, w);
    }
    order(g, &mut moves);
    let mut alpha = alpha0;
    let mut best = -WIN * 2.0;
    let mut first = true;
    for mv in moves {
        // A capture into an unrevealed square is a chance node: the mover does
        // not know what it is hitting. Resolving it from the sampled world
        // would give the mover knowledge it does not have.
        let hidden = g.code[mv.to as usize] != EMPTY && g.known[mv.to as usize] == EMPTY;
        let chance = if hidden {
            chance_value(g, mv, depth, team, w, quiet, pools)
        } else {
            None
        };
        let v = match chance {
            Some(v) => v,
            None => {
                let mut c = g.clone_light();
                c.apply(mv);
                // Principal variation search: later moves only get a null
                // window and are re-searched when they beat the best so far.
                let mut v = if first {
                    search(&mut c, depth - 1, alpha, beta0, team, w, quiet, pools)
                } else {
                    search(&mut c, depth - 1, alpha, alpha + 1.0, team, w, quiet, pools)
                };
                if !first && v > alpha && v < beta0 {
                    v = search(&mut c, depth - 1, alpha, beta0, team, w, quiet, pools);
                }
                v
            }
        };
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
pub fn quiesce(g: &mut Game, q: u32, alpha0: f32, beta0: f32, team: u8, w: &Weights) -> f32 {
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
    let stand = eval(g, team, w);
    if q == 0 {
        return stand;
    }
    if g.teams[g.turn as usize] != team {
        return -quiesce(g, q, -beta0, -alpha0, 1 - team, w);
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
        let v = -quiesce(&mut c, q - 1, -beta0, -alpha, 1 - team, w);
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
