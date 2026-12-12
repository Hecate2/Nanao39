//! Head to head games, used for benchmarks and for training.

use std::sync::Arc;
use std::time::Instant;

use junqi_core::*;

use crate::bot::Bot;

pub struct GameResult {
    pub winner: Option<u8>,
    pub plies: u32,
    pub ms_a: f64,
    pub ms_b: f64,
}

/// One game between two bots on seat 0 (north) and seat 2 (south).
pub fn play_game(
    a: &mut dyn Bot,
    b: &mut dyn Bot,
    map: MapKind,
    vis: Visibility,
    seed: u64,
    max_ply: u32,
) -> GameResult {
    let board = Arc::new(Board::new(map));
    let mut rng = Rng::new(seed);
    let mut g = Game::with_seats(board.clone(), vis, [true, false, true, false]);
    let la = a.layout(&board, 0, &mut rng);
    let lb = b.layout(&board, 2, &mut rng);
    for (n, c) in la {
        g.force_place(0, n, c);
    }
    for (n, c) in lb {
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
    }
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
    let mut rng = Rng::new(seed);
    let mut g = Game::with_seats(board.clone(), vis, [true; 4]);
    let mut bots: [&mut dyn Bot; 4] = [s0, s1, s2, s3];
    for p in 0..4usize {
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
}

impl MatchStats {
    pub fn score_a(&self) -> f32 {
        if self.games == 0 {
            return 0.5;
        }
        (self.a_wins as f32 + 0.5 * self.draws as f32) / self.games as f32
    }
}

/// Play `games` games, alternating seats.
pub fn match_bots(
    a: &mut dyn Bot,
    b: &mut dyn Bot,
    map: MapKind,
    vis: Visibility,
    games: u32,
    seed: u64,
    max_ply: u32,
) -> MatchStats {
    let mut st = MatchStats::default();
    for i in 0..games {
        let swap = i % 2 == 1;
        let r = if !swap {
            play_game(a, b, map, vis, seed + i as u64 * 7919, max_ply)
        } else {
            play_game(b, a, map, vis, seed + i as u64 * 7919, max_ply)
        };
        st.games += 1;
        st.plies += r.plies;
        match r.winner {
            Some(0) => {
                if swap {
                    st.b_wins += 1
                } else {
                    st.a_wins += 1
                }
            }
            Some(_) => {
                if swap {
                    st.a_wins += 1
                } else {
                    st.b_wins += 1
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
    }
    if st.games > 0 {
        st.ms_a /= st.games as f64;
        st.ms_b /= st.games as f64;
    }
    st
}
