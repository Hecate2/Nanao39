//! Self play data for the value network.
//!
//! Every position is labelled with how the game ended for that seat. No human
//! games and no hand written value targets are used.

use std::sync::mpsc;
use std::sync::Arc;

use junqi_core::*;

use crate::bot::{Bot, PimcBot};
use crate::eval::Weights;
use crate::features::encode;

pub struct Sample {
    pub x: Vec<f32>,
    pub y: f32,
}

/// Play one game and label every position that the seat to move saw.
/// The label is the result for that seat's team: +1 win, -1 loss, 0 draw.
pub fn play_one(
    map: MapKind,
    w: &Weights,
    depth: u32,
    samples: u32,
    seed: u64,
    max_ply: u32,
) -> Vec<Sample> {
    let board = Arc::new(Board::new(map));
    let mut rng = Rng::new(seed);
    let mut g = Game::with_seats(board.clone(), Visibility::Dark, [true, false, true, false]);
    let mut a = PimcBot::new(seed ^ 0x5f5e, w.clone(), depth, samples);
    let mut b = PimcBot::new(seed ^ 0xa11c, w.clone(), depth, samples);
    for (n, c) in a.layout(&board, 0, &mut rng) {
        g.force_place(0, n, c);
    }
    for (n, c) in b.layout(&board, 2, &mut rng) {
        g.force_place(2, n, c);
    }
    let mut rows: Vec<(Vec<f32>, u8)> = Vec::new();
    while g.status == Status::Playing && g.ply < max_ply {
        let seat = g.turn;
        let mv = match if seat == 0 {
            a.choose(&g, 0)
        } else {
            b.choose(&g, 2)
        } {
            Some(m) => m,
            None => break,
        };
        rows.push((encode(&g, g.teams[seat as usize]).to_vec(), g.teams[seat as usize]));
        g.apply(mv);
    }
    let score = |team: u8| -> f32 {
        match g.status {
            Status::Finished { winner } => {
                if winner == team {
                    1.0
                } else {
                    -1.0
                }
            }
            _ => 0.0,
        }
    };
    rows.into_iter()
        .map(|(x, team)| Sample {
            x,
            y: score(team),
        })
        .collect()
}

/// Number of cores this machine gives us. Default for every parallel job.
pub fn cores() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}

/// Play `games` games on `threads` threads and return all samples.
pub fn generate(
    map: MapKind,
    w: &Weights,
    depth: u32,
    samples: u32,
    games: u32,
    threads: usize,
    seed: u64,
    max_ply: u32,
) -> Vec<Sample> {
    generate_with(map, w, depth, samples, games, threads, seed, max_ply, |_| {})
}

/// Same, but calls `tick()` after every finished game so a caller can draw
/// progress.
pub fn generate_with(
    map: MapKind,
    w: &Weights,
    depth: u32,
    samples: u32,
    games: u32,
    threads: usize,
    seed: u64,
    max_ply: u32,
    mut tick: impl FnMut(usize),
) -> Vec<Sample> {
    let threads = threads.max(1);
    let (tx, rx) = mpsc::channel::<Vec<Sample>>();
    let mut handles = Vec::new();
    for t in 0..threads {
        let tx = tx.clone();
        let w = w.clone();
        let per = games / threads as u32 + if (t as u32) < games % threads as u32 { 1 } else { 0 };
        handles.push(std::thread::spawn(move || {
            for k in 0..per {
                let s = seed.wrapping_add((t as u64) * 1_000_003 + k as u64);
                let data = play_one(map, &w, depth, samples, s, max_ply);
                if tx.send(data).is_err() {
                    return;
                }
            }
        }));
    }
    drop(tx);
    let mut all = Vec::new();
    while let Ok(batch) = rx.recv() {
        all.extend(batch);
        tick(1);
    }
    for h in handles {
        let _ = h.join();
    }
    all
}
