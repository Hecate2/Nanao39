//! Head to head games, used for benchmarks and for training.
//!
//! Matches are played in *pairs*: each bot contributes one north and one
//! south layout, and the two games swap which bot sits in which seat. Each
//! bot's seat-specific pattern is therefore held constant across the pair,
//! which removes most of the luck of one layout. This matters a lot because
//! a match is only a few dozen games.

use std::sync::Arc;
use std::time::Instant;

use junqi_core::*;

use crate::bot::Bot;

pub struct GameResult {
    /// Winning team, if the game ended.
    pub winner: Option<u8>,
    pub plies: u32,
    pub ms_a: f64,
    pub ms_b: f64,
    /// How the game ended, for diagnostics.
    pub reason: &'static str,
}

fn end_reason(g: &Game, max_ply: u32) -> &'static str {
    match g.status {
        Status::Draw => "draw",
        Status::Playing => "maxply",
        Status::Finished { .. } => {
            if g.ply >= max_ply {
                "maxply"
            } else if g.history.last().map(|h| h.fight == Fight::FlagTaken).unwrap_or(false) {
                "flag"
            } else {
                "wipe"
            }
        }
    }
}

/// One game between two bots on seat 0 (north) and seat 2 (south), with the
/// given layouts, so both games of a pair can be identical.
pub fn play_with(
    a: &mut dyn Bot,
    b: &mut dyn Bot,
    map: MapKind,
    vis: Visibility,
    la: &[(u32, u8)],
    lb: &[(u32, u8)],
    max_ply: u32,
) -> GameResult {
    let board = Arc::new(Board::new(map));
    let mut g = Game::with_seats(board, vis, [true, false, true, false]);
    for &(n, c) in la {
        g.force_place(0, n, c);
    }
    for &(n, c) in lb {
        g.force_place(2, n, c);
    }
    let (mut ta, mut tb) = (0.0f64, 0.0f64);
    let (mut na, mut nb) = (0u32, 0u32);
    while g.status == Status::Playing && g.ply < max_ply {
        let seat = g.turn;
        let t0 = Instant::now();
        let mv = if seat == 0 {
            let m = a.choose(&g, 0);
            ta += t0.elapsed().as_secs_f64() * 1000.0;
            na += 1;
            m
        } else {
            let m = b.choose(&g, 2);
            tb += t0.elapsed().as_secs_f64() * 1000.0;
            nb += 1;
            m
        };
        match mv {
            Some(m) => {
                g.apply(m);
            }
            None => break,
        }
    }
    let winner = match g.status {
        Status::Finished { winner } => Some(winner),
        _ => None,
    };
    GameResult {
        winner,
        plies: g.ply,
        ms_a: if na > 0 { ta / na as f64 } else { 0.0 },
        ms_b: if nb > 0 { tb / nb as f64 } else { 0.0 },
        reason: end_reason(&g, max_ply),
    }
}

/// One game with fresh layouts from `a` and `b`.
pub fn play_game(
    a: &mut dyn Bot,
    b: &mut dyn Bot,
    map: MapKind,
    vis: Visibility,
    seed: u64,
    max_ply: u32,
) -> GameResult {
    let board = Arc::new(Board::new(map));
    let mut ra = Rng::new(seed ^ 0xA);
    let mut rb = Rng::new(seed ^ 0xB);
    let la = a.layout(&board, 0, &mut ra);
    let lb = b.layout(&board, 2, &mut rb);
    play_with(a, b, map, vis, &la, &lb, max_ply)
}

/// One four-player game: seats 0..3 (north, east, south, west).
pub fn play_game4(
    s0: &mut dyn Bot,
    s1: &mut dyn Bot,
    s2: &mut dyn Bot,
    s3: &mut dyn Bot,
    vis: Visibility,
    seed: u64,
    max_ply: u32,
) -> GameResult {
    let board = Arc::new(Board::new(MapKind::Four));
    let mut g = Game::with_seats(board.clone(), vis, [true; 4]);
    let bots: [&mut dyn Bot; 4] = [s0, s1, s2, s3];
    for p in 0..4usize {
        // One rng stream per seat: a bot's layout must not depend on how many
        // random numbers an earlier seat happened to draw.
        let mut rng = Rng::new(seed ^ (p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let l = bots[p].layout(&board, p as u8, &mut rng);
        for (n, c) in l {
            g.force_place(p as u8, n, c);
        }
    }
    let mut t = 0.0f64;
    let mut n = 0u32;
    while g.status == Status::Playing && g.ply < max_ply {
        let seat = g.turn as usize;
        let t0 = Instant::now();
        let mv = bots[seat].choose(&g, seat as u8);
        t += t0.elapsed().as_secs_f64() * 1000.0;
        n += 1;
        match mv {
            Some(m) => {
                g.apply(m);
            }
            None => break,
        }
    }
    let winner = match g.status {
        Status::Finished { winner } => Some(winner),
        _ => None,
    };
    let avg = if n > 0 { t / n as f64 } else { 0.0 };
    GameResult {
        winner,
        plies: g.ply,
        ms_a: avg,
        ms_b: avg,
        reason: end_reason(&g, max_ply),
    }
}

#[derive(Default, Clone, Debug)]
pub struct MatchStats {
    pub games: u32,
    pub a_wins: u32,
    pub b_wins: u32,
    pub draws: u32,
    pub ms_a: f64,
    pub ms_b: f64,
    pub plies: u32,
    pub flag_wins: u32,
    pub wipes: u32,
    pub maxply: u32,
}

impl MatchStats {
    pub fn score_a(&self) -> f32 {
        if self.games == 0 {
            return 0.5;
        }
        (self.a_wins as f32 + 0.5 * self.draws as f32) / self.games as f32
    }
}

/// Play `games` games in pairs that share their layouts and swap seats.
pub fn match_bots<'x>(
    a: &'x mut dyn Bot,
    b: &'x mut dyn Bot,
    map: MapKind,
    vis: Visibility,
    games: u32,
    seed: u64,
    max_ply: u32,
) -> MatchStats {
    let board = Arc::new(Board::new(map));
    let mut st = MatchStats::default();
    let mut done = 0;
    let mut pair = 0u64;
    // A bot's layout must not depend on how many random numbers the opponent
    // drew. Generate each bot's north/south layouts from its own seed, so
    // both games of a pair are reproducible functions of the pair seed and
    // only the seats (and therefore the seat-specific layouts) are swapped.
    // North and south deliberately share one seed: the same layout *draw* is
    // rendered for both seats, so a pair also controls the layout luck itself.
    let layout_seed = |tag: u64| seed ^ tag.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    while done < games {
        let pair_seed = seed + pair * 7919;
        let mut ra_n = Rng::new(layout_seed(pair_seed ^ 0xA));
        let mut ra_s = Rng::new(layout_seed(pair_seed ^ 0xA));
        let mut rb_n = Rng::new(layout_seed(pair_seed ^ 0xB));
        let mut rb_s = Rng::new(layout_seed(pair_seed ^ 0xB));
        let la_n = a.layout(&board, 0, &mut ra_n);
        let la_s = a.layout(&board, 2, &mut ra_s);
        let lb_n = b.layout(&board, 0, &mut rb_n);
        let lb_s = b.layout(&board, 2, &mut rb_s);
        for swap in [false, true] {
            if done >= games {
                break;
            }
            let (x, y, l0, l2) = if swap {
                (&mut *b, &mut *a, &lb_n, &la_s)
            } else {
                (&mut *a, &mut *b, &la_n, &lb_s)
            };
            let r = play_with(x, y, map, vis, l0, l2, max_ply);
            st.games += 1;
            st.plies += r.plies;
            match r.reason {
                "flag" => st.flag_wins += 1,
                "wipe" => st.wipes += 1,
                "maxply" => st.maxply += 1,
                _ => {}
            }
            // Team 0 is the north seat, which holds `x`: `a` in the first game
            // of a pair and `b` in the swapped one.
            let a_is_north = !swap;
            match r.winner {
                Some(0) => {
                    if a_is_north {
                        st.a_wins += 1
                    } else {
                        st.b_wins += 1
                    }
                }
                Some(_) => {
                    if a_is_north {
                        st.b_wins += 1
                    } else {
                        st.a_wins += 1
                    }
                }
                None => st.draws += 1,
            }
            if swap {
                st.ms_a += r.ms_b;
                st.ms_b += r.ms_a;
            } else {
                st.ms_a += r.ms_a;
                st.ms_b += r.ms_b;
            }
            done += 1;
        }
        pair += 1;
    }
    st.ms_a /= st.games as f64;
    st.ms_b /= st.games as f64;
    st
}
