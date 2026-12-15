use std::mem::MaybeUninit;

use junqi_core::*;

use crate::eval::{eval_t, quick_value, PosTable, Weights};

pub const WIN: f32 = 1.0e6;
/// Late-move reduction: moves at or after this rank in the ordering are searched
/// one ply shallower, provided they are quiet and the node is deep enough.
pub const LMR_FIRST: usize = 3;
pub const LMR_MIN_DEPTH: u32 = 2;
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
    tbl: &PosTable,
    quiet: bool,
    pools: &Pools,
    lmr: bool,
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
        if c.apply_reported_silent(mv, rep).is_err() {
            continue;
        }
        v += (p / total)
            * search_t(
                &mut c,
                depth - 1,
                f32::NEG_INFINITY,
                f32::INFINITY,
                team,
                w,
                tbl,
                quiet,
                pools,
                lmr,
            );
    }
    Some(v)
}

/// Depth limited alpha-beta search. Values are from the point of view of
/// `team`; both players of a team share one value. Builds the positional
/// table once for the whole tree.
pub fn search(
    g: &mut Game,
    depth: u32,
    alpha0: f32,
    beta0: f32,
    team: u8,
    w: &Weights,
    quiet: bool,
    pools: &Pools,
    lmr: bool,
) -> f32 {
    let tbl = PosTable::new(&g.b, w);
    search_t(g, depth, alpha0, beta0, team, w, &tbl, quiet, pools, lmr)
}

/// `search` with a positional table built by the caller.
pub fn search_t(
    g: &mut Game,
    depth: u32,
    alpha0: f32,
    beta0: f32,
    team: u8,
    w: &Weights,
    tbl: &PosTable,
    quiet: bool,
    pools: &Pools,
    lmr: bool,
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
            quiesce_t(g, QUIESCE_DEPTH, alpha0, beta0, team, w, tbl)
        } else {
            eval_t(g, team, w, tbl)
        };
    }
    if g.teams[g.turn as usize] != team {
        return -search_t(g, depth, -beta0, -alpha0, 1 - team, w, tbl, quiet, pools, lmr);
    }
    let mut moves = MoveList::new();
    g.gen_into(&mut moves);
    if moves.is_empty() {
        return eval_t(g, team, w, tbl);
    }
    let mut keys = order_keys(g, &moves);
    let mut alpha = alpha0;
    let mut best = -WIN * 2.0;
    let mut first = true;
    for i in 0..moves.n {
        let b = pick_best(&keys, i, moves.n);
        moves.swap(i, b);
        keys.swap(i, b);
        let mv = moves.get(i);
        // A capture into an unrevealed square is a chance node: the mover does
        // not know what it is hitting. Resolving it from the sampled world
        // would give the mover knowledge it does not have.
        let hidden = g.code[mv.to as usize] != EMPTY && g.known[mv.to as usize] == EMPTY;
        let chance = if hidden {
            chance_value(g, mv, depth, team, w, tbl, quiet, pools, lmr)
        } else {
            None
        };
        let v = match chance {
            Some(v) => v,
            None => {
                let mut c = g.clone_light();
                c.apply_silent(mv);
                // Principal variation search: later moves only get a null
                // window and are re-searched when they beat the best so far.
                // Late quiet moves are additionally searched one ply shallower
                // (LMR): with ~40 legal moves per node, the tail of the move
                // list is where most nodes are spent, and a quiet move that is
                // not even among the first few is unlikely to be best.
                let reduce = lmr && !first && depth >= LMR_MIN_DEPTH && i >= LMR_FIRST
                    && g.code[mv.to as usize] == EMPTY;
                let mut v = if first {
                    search_t(&mut c, depth - 1, alpha, beta0, team, w, tbl, quiet, pools, lmr)
                } else {
                    let d = if reduce { depth - 2 } else { depth - 1 };
                    search_t(&mut c, d, alpha, alpha + 1.0, team, w, tbl, quiet, pools, lmr)
                };
                if !first && v > alpha && v < beta0 {
                    v = search_t(&mut c, depth - 1, alpha, beta0, team, w, tbl, quiet, pools, lmr);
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
    let tbl = PosTable::new(&g.b, w);
    quiesce_t(g, q, alpha0, beta0, team, w, &tbl)
}

/// `quiesce` with a positional table built by the caller.
pub fn quiesce_t(
    g: &mut Game,
    q: u32,
    alpha0: f32,
    beta0: f32,
    team: u8,
    w: &Weights,
    tbl: &PosTable,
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
    if q == 0 {
        return eval_t(g, team, w, tbl);
    }
    // Flip to the side to move before evaluating: the old order evaluated the
    // position from `team`'s view and then immediately discarded it in the
    // negamax call for the opponent, paying one full eval per leaf twice.
    if g.teams[g.turn as usize] != team {
        return -quiesce_t(g, q, -beta0, -alpha0, 1 - team, w, tbl);
    }
    let stand = eval_t(g, team, w, tbl);
    let mut alpha = if stand > alpha0 { stand } else { alpha0 };
    if alpha >= beta0 {
        return stand;
    }
    let mut moves = MoveList::new();
    g.gen_captures_into(&mut moves);
    if moves.is_empty() {
        return stand;
    }
    let mut keys = order_keys(g, &moves);
    let mut best = stand;
    for i in 0..moves.n {
        let b = pick_best(&keys, i, moves.n);
        moves.swap(i, b);
        keys.swap(i, b);
        let mv = moves.get(i);
        let mut c = g.clone_light();
        c.apply_silent(mv);
        let v = -quiesce_t(&mut c, q - 1, -beta0, -alpha, 1 - team, w, tbl);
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

/// Sort key of one move: captures first, biggest victim first, then moves
/// toward the enemy.
#[inline]
pub fn key_of(g: &Game, m: Mv) -> f32 {
    let def = g.code[m.to as usize];
    if def != EMPTY {
        50.0 + quick_value(def)
    } else {
        let r = g.b.local_row(m.to) as f32;
        (6.0 - r) * 0.1
    }
}

/// Sort keys kept in a parallel array so that the search can pick the next best
/// move lazily: a node that cuts off after two moves never pays for sorting the
/// other forty. Uninitialised for the same reason as `MoveList` (a `[f32; 384]`
/// initialisation per node was visible as `memset`).
pub struct Keys {
    k: [MaybeUninit<f32>; MAX_MOVES],
}

impl Keys {
    fn new() -> Keys {
        Keys {
            k: [MaybeUninit::uninit(); MAX_MOVES],
        }
    }

    #[inline]
    fn get(&self, i: usize) -> f32 {
        // SAFETY: `order_keys` initialises exactly `moves.n` entries and only
        // those are read; every bit pattern is a valid `f32`.
        unsafe { *self.k[i].assume_init_ref() }
    }

    #[inline]
    fn swap(&mut self, i: usize, j: usize) {
        self.k.swap(i, j);
    }
}

pub fn order_keys(g: &Game, moves: &MoveList) -> Keys {
    let mut keys = Keys::new();
    for i in 0..moves.n {
        keys.k[i] = MaybeUninit::new(key_of(g, moves.get(i)));
    }
    keys
}

/// Same ordering for callers that keep a `Vec` (information-set search, the
/// adapters). Allocates, so the search itself does not use it.
pub fn order_vec(g: &Game, moves: &mut Vec<Mv>) {
    moves.sort_by(|a, b| {
        key_of(g, *b)
            .partial_cmp(&key_of(g, *a))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
}

/// Index of the highest key at or after `from`. Ties keep generator order, so
/// this reproduces a stable descending sort exactly.
#[inline]
fn pick_best(keys: &Keys, from: usize, n: usize) -> usize {
    let mut best = from;
    for i in (from + 1)..n {
        if keys.get(i) > keys.get(best) {
            best = i;
        }
    }
    best
}
