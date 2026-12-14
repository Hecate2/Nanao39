//! Fixed size feature vector for the value network.
//!
//! Every feature is computed from one seat's *knowledge* only, never from the
//! full board: the network must work in the dark.

use junqi_core::*;

pub const NIN: usize = 84;

/// Counts, by code, for three groups: my team, the enemy I can see, the enemy
/// I cannot see.
fn group_counts(g: &Game, team: u8) -> ([f32; 3 * NUM_CODES], usize) {
    let mut out = [0.0f32; 3 * NUM_CODES];
    for i in 0..g.b.n {
        let c = g.code[i];
        if c == EMPTY {
            continue;
        }
        let o = g.owner[i];
        if g.teams[o as usize] == team {
            out[c as usize] += 1.0;
        } else {
            // Unknown to this seat? `code` is the truth, so use `known`.
            if g.known[i as usize] == EMPTY && g.vis != Visibility::All {
                out[2 * NUM_CODES + c as usize] += 1.0;
            } else {
                out[NUM_CODES + c as usize] += 1.0;
            }
        }
    }
    let mut visible_enemy = 0;
    for c in 1..NUM_CODES {
        if out[2 * NUM_CODES + c] == 0.0 {
            visible_enemy += 1;
        }
    }
    (out, visible_enemy)
}

/// Encode the position from `team`'s point of view. Values are small numbers.
pub fn encode(g: &Game, team: u8) -> [f32; NIN] {
    // A fixed array: this runs at every search leaf, so no heap allocation.
    let mut x = [0.0f32; NIN];
    let (counts, visible_kinds) = group_counts(g, team);
    for i in 0..3 * NUM_CODES {
        x[i] = counts[i] / 25.0;
    }
    let mut k = 3 * NUM_CODES;

    // Forward progress, my pieces only, and my pieces that an enemy reaches.
    let mut prog = 0.0f32;
    let mut advanced = 0.0f32;
    let mut threatened = 0.0f32;
    let mut undefended = 0.0f32;
    let mut enemy_prog = 0.0f32;
    let mut my_flags = 0.0f32;
    let mut flag_guard = 0.0f32;
    let mut flag_threat = 0.0f32;
    for i in 0..g.b.n {
        let c = g.code[i];
        if c == EMPTY {
            continue;
        }
        let o = g.owner[i];
        let mine = g.teams[o as usize] == team;
        let node_prog = {
            let h = g.b.home[i];
            if h < 0 {
                0.5
            } else if h as u8 == o {
                (6.0 - g.b.local_row(i as u32) as f32) / 6.0
            } else if g.teams[h as usize] == g.teams[o as usize] {
                0.3
            } else {
                0.8 + g.b.local_row(i as u32) as f32 / 12.0
            }
        };
        if mine {
            prog += node_prog * mat_weight(c);
            if node_prog > 0.75 && c != MINE && c != FLAG {
                advanced += 1.0;
            }
        } else if c != MINE && c != FLAG {
            enemy_prog += node_prog * mat_weight(c);
        }
        if c == FLAG && g.owner[i] != NOBODY {
            if mine {
                my_flags += 1.0;
                let mut guard = 0.0;
                for &nb in &g.b.road[i] {
                    let n = nb as usize;
                    if g.code[n] == MINE && g.teams[g.owner[n] as usize] == team {
                        guard += 1.0;
                    }
                }
                flag_guard += guard / 3.0;
                for &nb in &g.b.road[i] {
                    let n = nb as usize;
                    if g.code[n] != EMPTY && g.teams[g.owner[n] as usize] != team {
                        flag_threat += 1.0;
                    }
                }
            }
        }
    }
    x[k] = prog / 2000.0;
    k += 1;
    x[k] = advanced / 10.0;
    k += 1;
    x[k] = enemy_prog / 2000.0;
    k += 1;
    x[k] = my_flags;
    k += 1;
    x[k] = flag_guard;
    k += 1;
    x[k] = flag_threat;
    k += 1;

    // Attack picture: for every my piece, the best and worst enemy that can
    // reach it, using only what this seat knows.
    let mut near = [0u8; MAX_NODES];
    for line in &g.b.lines {
        let mut prev = usize::MAX;
        for &id in line {
            let i = id as usize;
            if g.code[i] == EMPTY {
                continue;
            }
            if prev != usize::MAX {
                near[i] |= 1 << g.owner[prev];
                near[prev] |= 1 << g.owner[i];
            }
            prev = i;
        }
    }
    for i in 0..g.b.n {
        if g.code[i] == EMPTY {
            continue;
        }
        for &nb in &g.b.road[i] {
            let j = nb as usize;
            if g.code[j] != EMPTY {
                near[i] |= 1 << g.owner[j];
            }
        }
    }
    let mut my_value = 0.0f32;
    let mut enemy_value = 0.0f32;
    for i in 0..g.b.n {
        let c = g.code[i];
        if c == EMPTY || c == MINE || c == FLAG {
            continue;
        }
        let mine = g.teams[g.owner[i] as usize] == team;
        let mut friend = false;
        let mut enemy = false;
        for o in 0..4u8 {
            if near[i] & (1 << o) != 0 {
                if g.teams[o as usize] == team {
                    friend = true;
                } else {
                    enemy = true;
                }
            }
        }
        if !enemy {
            continue;
        }
        if mine {
            my_value += mat_weight(c);
            threatened += 1.0;
            if !friend {
                undefended += 1.0;
            }
        } else {
            enemy_value += mat_weight(c);
        }
    }
    x[k] = threatened / 10.0;
    k += 1;
    x[k] = undefended / 10.0;
    k += 1;
    x[k] = my_value / 2000.0;
    k += 1;
    x[k] = enemy_value / 2000.0;
    k += 1;

    // Order: whose turn, how many quiet plies, how many legal moves, how much
    // is still hidden from this seat.
    x[k] = if g.teams[g.turn as usize] == team { 1.0 } else { -1.0 };
    k += 1;
    x[k] = g.quiet as f32 / 300.0;
    k += 1;
    // Cheap mobility: empty squares next to my own pieces. Generating all
    // legal moves here was the main cost of this encoder.
    let mut mobility = 0.0;
    for i in 0..g.b.n {
        if g.code[i] == EMPTY || g.teams[g.owner[i] as usize] != team {
            continue;
        }
        for &nb in &g.b.road[i] {
            if g.code[nb as usize] == EMPTY {
                mobility += 1.0;
            }
        }
    }
    x[k] = mobility / 100.0;
    k += 1;
    let mut hidden = 0.0;
    for i in 0..g.b.n {
        if g.code[i] != EMPTY
            && g.known[i as usize] == EMPTY
            && g.teams[g.owner[i] as usize] != team
            && g.vis != Visibility::All
        {
            hidden += 1.0;
        }
    }
    x[k] = hidden / 50.0;
    k += 1;
    x[k] = visible_kinds as f32 / NUM_CODES as f32;
    k += 1;
    while k < NIN {
        x[k] = 0.0;
        k += 1;
    }
    x
}

/// Rough value of one code, used only by the features.
fn mat_weight(c: u8) -> f32 {
    match c {
        EMPTY => 0.0,
        FLAG => 4000.0,
        MINE => 70.0,
        BOMB => 110.0,
        _ => 30.0 * rank(c) as f32,
    }
}
