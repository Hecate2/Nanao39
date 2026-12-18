//! Board-level belief samples for the DeepJunqi-style Transformer.
//!
//! The per-piece model in `belief.rs` reads one hidden piece at a time, so it
//! cannot reason "only one of these two squares can be the commander". DeepJunqi
//! runs a Transformer over the whole board plus recent public events and reads
//! every square jointly. This module produces the fixed-size board tensor and
//! the per-square labels needed to train that model; the network itself lives in
//! `junqi-burn` (Burn + wgpu), inference in the bot stays on the cheap per-piece
//! model unless the board model proves stronger.

use junqi_core::*;

use crate::bot::{Bot, PimcBot};
use crate::eval::Weights;
use crate::learn::{attach_layout, LearnCfg};

/// Features per square token.
///
/// 0..4   owner relative to the viewer: self, right, across, left, empty
/// 5..17  piece code one-hot, all zero when the square is hidden
/// 18     hidden from the viewer
/// 19..22 node kind: road, rail, camp, hq
/// 23,24  row / 6, col / 5
/// 25..29 home camp: none, self, right, across, left
/// 30     this piece has moved at least once (public: the viewer saw it)
/// 31     plies since this square last changed, clamped to 20 / 20
/// 32     within two moves of a flag that is not the viewer's
/// 33     within two moves of the viewer's own flag
/// 34..82 the same 48 public behaviour features the per-piece model reads
///        (fight record, railway turns, distance walked, ...), zero when the
///        square is empty. Without these the board model cannot see *why* a
///        piece looks like a commander, only that it moved.
pub const BTOK: usize = 34 + crate::belief::NFEAT;

/// Relative seat index used by the token features.
fn rel_seat(g: &Game, viewer: u8, owner: u8) -> usize {
    if owner == NOBODY {
        return 4;
    }
    if owner == viewer {
        return 0;
    }
    let vt = g.teams[viewer as usize];
    if g.teams[owner as usize] == vt {
        // The two-player map has no ally seat; four-player allies sit across.
        return 2;
    }
    let d = (owner as i8 - viewer as i8).rem_euclid(4);
    match d {
        1 => 1,
        3 => 3,
        _ => 2,
    }
}

/// One board tensor from `viewer`'s information set.
pub fn board_tokens(g: &Game, viewer: u8) -> Vec<f32> {
    let n = g.b.n;
    let mut t = vec![0.0f32; n * BTOK];
    // Public move history: which squares have ever hosted a move, and when.
    let mut moved = vec![false; n];
    let mut age = vec![usize::MAX; n];
    for (k, h) in g.history.iter().enumerate() {
        let a = g.ply as usize - k - 1;
        for sq in [h.from as usize, h.to as usize] {
            moved[sq] = true;
            age[sq] = a;
        }
    }
    for i in 0..n {
        let base = i * BTOK;
        let owner = g.owner[i];
        let rel = rel_seat(g, viewer, owner);
        t[base + rel] = 1.0;
        let vis = g.visible(viewer, i);
        if vis != EMPTY {
            t[base + 5 + vis as usize] = 1.0;
        } else if owner != NOBODY {
            t[base + 18] = 1.0;
        }
        match g.b.nk[i] {
            NodeKind::Camp => t[base + 21] = 1.0,
            NodeKind::Hq => t[base + 22] = 1.0,
            NodeKind::Post => {
                if g.b.rail[i].is_empty() {
                    t[base + 19] = 1.0;
                } else {
                    t[base + 20] = 1.0;
                }
            }
        }
        t[base + 23] = g.b.local_row(i as u32) as f32 / 6.0;
        t[base + 24] = (i % 5) as f32 / 5.0;
        let h = g.b.home[i];
        if h >= 0 {
            let m = rel_seat(g, viewer, h as u8) as usize;
            t[base + 25 + m] = 1.0;
        } else {
            t[base + 25] = 1.0;
        }
        if moved[i] {
            t[base + 30] = 1.0;
            let a = age[i];
            t[base + 31] = if a == usize::MAX { 1.0 } else { (a as f32).min(20.0) / 20.0 };
        }
        t[base + 32] = near_flag(g, viewer, i as u32, false);
        t[base + 33] = near_flag(g, viewer, i as u32, true);
        if owner != NOBODY {
            let f = crate::belief::features(g, owner, i as u32);
            t[base + 34..base + 34 + crate::belief::NFEAT].copy_from_slice(&f);
        }
    }
    t
}

/// 1 when `node` is within two steps of any flag not owned by the viewer's team
/// (`own = true` flips it to the viewer's own flag).
fn near_flag(g: &Game, viewer: u8, node: u32, own: bool) -> f32 {
    let vt = g.teams[viewer as usize];
    for i in 0..g.b.n {
        if g.code[i] != FLAG || g.owner[i] == NOBODY {
            continue;
        }
        let is_own = g.teams[g.owner[i] as usize] == vt;
        if is_own != own {
            continue;
        }
        let ord = g.b.hq_of[i];
        if ord < 0 {
            continue;
        }
        let d = g.b.hq_dist[ord as usize][node as usize];
        if (0..=2).contains(&d) {
            return 1.0;
        }
    }
    0.0
}

/// One training position: board tokens plus per-square labels.
pub struct BoardSample {
    pub tok: Vec<f32>,
    /// True code for squares hidden from the viewer, -1 elsewhere.
    pub label: Vec<i16>,
    /// Candidate mask per square (13 bytes, 1 = allowed).
    pub mask: Vec<u8>,
    /// Owner seat per square (`NOBODY` on empty squares).
    pub owner: Vec<u8>,
    /// Pieces of each code each seat can still be hiding: the full pool minus
    /// everything the viewer has already seen revealed. This is the count
    /// constraint a joint (board-level) posterior should respect, and it is
    /// what `balance_counts` in the per-piece bot uses for the same purpose.
    pub pool: Vec<[u16; NUM_CODES]>,
    pub n: usize,
}

/// Self-play positions with board tensors, for the board Transformer.
///
/// Every `cfg.every` plies, and for every seat that is not on the moving team
/// (a seat cannot learn about its own pieces), one sample is taken.
///
/// Games are independent and each one draws only from its own seed, so the
/// generator is split over every core. Every epoch regenerates its positions;
/// generation is a small part of an epoch (0.1-0.2 s for 1200 games) but it is
/// free to parallelise and keeps that true as the batches grow.
pub fn collect_board(cfg: &LearnCfg, from: u32, to: u32) -> Vec<BoardSample> {
    let games = to.saturating_sub(from);
    if games == 0 {
        return Vec::new();
    }
    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(4)
        .min(games as usize);
    if threads <= 1 {
        return collect_range(cfg, from, to);
    }
    let per = (games as usize).div_ceil(threads);
    let mut parts: Vec<Vec<BoardSample>> = Vec::new();
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|k| {
                let a = from + (k * per) as u32;
                let b = (a + per as u32).min(to);
                s.spawn(move || collect_range(cfg, a, b))
            })
            .collect();
        for h in handles {
            parts.push(h.join().expect("collect_board worker"));
        }
    });
    // Keep the sample order independent of the thread count so a run stays
    // reproducible: parts are contiguous game ranges in game order.
    let mut out = Vec::new();
    for p in parts {
        out.extend(p);
    }
    out
}

fn collect_range(cfg: &LearnCfg, from: u32, to: u32) -> Vec<BoardSample> {
    let w = Weights::default();
    let board = std::sync::Arc::new(Board::new(cfg.map));
    let seats: [bool; 4] = if cfg.map == MapKind::Two {
        [true, false, true, false]
    } else {
        [true; 4]
    };
    let seat_list: &[u8] = if cfg.map == MapKind::Two {
        &[0, 2]
    } else {
        &[0, 1, 2, 3]
    };
    let mut out = Vec::new();
    for gi in from..to {
        let mut g = Game::with_seats(board.clone(), Visibility::Dark, seats);
        let mut rng = Rng::new(cfg.seed ^ (gi as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut bots: Vec<PimcBot> = (0..seat_list.len())
            .map(|i| {
                let mut b = PimcBot::new(cfg.seed + gi as u64 * 8 + i as u64, w.clone(), cfg.depth, cfg.samples);
                b.threads = 1;
                attach_layout(cfg, &mut b, &mut rng);
                b
            })
            .collect();
        for (k, &s) in seat_list.iter().enumerate() {
            for (n, c) in bots[k].layout(&board, s, &mut rng) {
                g.force_place(s, n, c);
            }
        }
        let every = cfg.every.max(1);
        let mut ply = 0u32;
        while g.status == Status::Playing && ply < cfg.max_ply {
            if ply % every == 0 {
                for &seat in seat_list {
                    out.push(sample_for(&g, seat));
                }
            }
            let seat = g.turn;
            let bi = seat_list.iter().position(|&s| s == seat).unwrap_or(0);
            match bots[bi].choose(&g, seat) {
                Some(m) => {
                    g.apply(m);
                }
                None => break,
            }
            ply += 1;
        }
        // Terminal position too: the belief is hardest when few pieces remain.
        if g.status != Status::Playing {
            for &seat in seat_list {
                out.push(sample_for(&g, seat));
            }
        }
    }
    out
}

fn sample_for(g: &Game, viewer: u8) -> BoardSample {
    let n = g.b.n;
    let mut label = vec![-1i16; n];
    let mut mask = vec![0u8; n * NUM_CODES];
    for i in 0..n {
        let owner = g.owner[i];
        if owner == NOBODY {
            continue;
        }
        if g.teams[owner as usize] == g.teams[viewer as usize] {
            continue;
        }
        if g.visible(viewer, i) != EMPTY {
            continue;
        }
        label[i] = g.code[i] as i16;
        let f = crate::belief::features(g, owner, i as u32);
        let m = crate::belief::candidate_mask(g, &f, i as u32);
        for c in 0..NUM_CODES {
            mask[i * NUM_CODES + c] = ((m >> c) & 1) as u8;
        }
    }
    let mut pool = vec![[0u16; NUM_CODES]; 4];
    for seat in 0..4u8 {
        for c in 1..NUM_CODES {
            pool[seat as usize][c] = code_count(c as u8) as u16;
        }
        for i in 0..n {
            if g.owner[i] != seat {
                continue;
            }
            let v = g.visible(viewer, i);
            if v != EMPTY {
                pool[seat as usize][v as usize] =
                    pool[seat as usize][v as usize].saturating_sub(1);
            }
        }
    }
    BoardSample {
        tok: board_tokens(g, viewer),
        label,
        mask,
        owner: g.owner[..n].to_vec(),
        pool,
        n,
    }
}
