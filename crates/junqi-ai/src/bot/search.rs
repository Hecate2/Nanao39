use super::*;

/// Perfect-information Monte-Carlo: sample a full position consistent with
/// what this seat sees, search every root move, average the scores.
/// How to combine per-sample scores into one decision.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Decide {
    /// Average the scores (standard PIMC).
    Mean,
    /// Pick the move that is best in the most samples ("plurality").
    Vote,
    /// Pick the move with the best average within-sample rank.
    Rank,
    /// Average only the best `k` sample scores for each move. This is
    /// optimistic under hidden-state uncertainty, compensating for a known
    /// bias: the search lets the opponent see our hidden pieces, so the mean
    /// over worlds is systematically too pessimistic. Measured: raising the
    /// sample count from 4 to 16 *loses* 0.41 (240 paired games, more draws
    /// and longer games), which is the signature of that bias.
    Optimistic(u32),
    /// Average sample scores after clamping each sample to `[-cap, cap]`
    /// evaluation points. A single sampled world's terminal `±1e6` score
    /// otherwise dominates all other worlds (post-game audit exposed this as
    /// "sample outlier" decisions). Default off: measured in four-player dark
    /// team play, caps 1000/2000/4000 scored 0.27/0.28/0.30 against the
    /// canonical mean (32 games each).
    ClippedMean(u32),
}

impl Decide {
    /// Score used in the per-move sample sum. Only `ClippedMean` changes it.
    pub(super) fn sample_score(self, score: f32) -> f32 {
        match self {
            Decide::ClippedMean(cap) => {
                let c = cap as f32;
                score.clamp(-c, c)
            }
            _ => score,
        }
    }
}


/// Score one root move in one sampled world. Pure in its inputs, so it can run
/// on any thread. `apply_silent` avoids a history allocation: the search never
/// reads the move log of its own position. Every root move gets a full window:
/// averaging *bounds* over samples misranks moves; PVS stays inside the tree.
/// No shuffle penalty here: a determinized clone has no move log, and depth>=1
/// search already values repeating a move correctly (measured: the penalty is
/// harmful, 0.47 over 240 paired games — see docs/AI.md).
fn score_move(
    det: &Game,
    seat: u8,
    team: u8,
    mv: Mv,
    w: &Weights,
    tbl: &PosTable,
    depth: u32,
    quiet: bool,
    pools: &Pools,
    lmr: bool,
) -> f32 {
    let mut c = det.clone_light();
    c.turn = seat;
    c.apply_silent(mv);
    if depth <= 1 {
        eval_t(&c, team, w, tbl)
    } else {
        search_t(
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
        )
    }
}

/// Score every root move in one sampled world.
#[allow(clippy::too_many_arguments)]
fn score_sample(
    det: &Game,
    seat: u8,
    team: u8,
    moves: &[Mv],
    w: &Weights,
    tbl: &PosTable,
    depth: u32,
    quiet: bool,
    pools: &Pools,
    lmr: bool,
) -> Vec<f32> {
    moves
        .iter()
        .map(|&mv| score_move(det, seat, team, mv, w, tbl, depth, quiet, pools, lmr))
        .collect()
}

/// Score a set of independent determinizations, optionally in parallel.
///
/// Every (sample, root move) pair is an independent job: the samples are
/// independent worlds and the root moves are scored with one full-window
/// search each. Spreading these pairs over all threads uses every core even
/// when there are fewer samples than cores, and the work queue balances the
/// uneven cost of different root moves. Results do not depend on the order
/// the jobs run in; the returned vector is aligned with `dets`.
#[allow(clippy::too_many_arguments)]
pub(super) fn score_samples(
    dets: &[Game],
    seat: u8,
    team: u8,
    moves: &[Mv],
    w: &Weights,
    tbl: &PosTable,
    depth: u32,
    quiet: bool,
    threads: usize,
    pools: &Pools,
    lmr: bool,
) -> Vec<Vec<f32>> {
    if dets.is_empty() {
        return Vec::new();
    }
    let nm = moves.len();
    let total = dets.len() * nm;
    // One thread per sampled world is the baseline concurrency. Spawning more
    // threads than samples only helps balance work inside a world, and for
    // short decisions the extra thread start-up costs more than it saves (and
    // on hybrid or busy CPUs it oversubscribes). The dynamic queue below still
    // balances the root moves within each thread count.
    let nth = threads.clamp(1, dets.len().max(1));
    if nth <= 1 || total == 0 {
        return dets
            .iter()
            .map(|d| score_sample(d, seat, team, moves, w, tbl, depth, quiet, pools, lmr))
            .collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done: Vec<(usize, usize, f32)> = std::thread::scope(|sc| {
        let mut hs = Vec::with_capacity(nth);
        for _ in 0..nth {
            let next = &next;
            hs.push(sc.spawn(move || {
                let mut local = Vec::new();
                loop {
                    let task = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if task >= total {
                        break;
                    }
                    let s = task / nm;
                    let m = task % nm;
                    let v = score_move(
                        &dets[s],
                        seat,
                        team,
                        moves[m],
                        w,
                        tbl,
                        depth,
                        quiet,
                        pools,
                        lmr,
                    );
                    local.push((s, m, v));
                }
                local
            }));
        }
        let mut merged = Vec::with_capacity(total);
        for h in hs {
            merged.extend(h.join().expect("sample thread"));
        }
        merged
    });
    let mut out = vec![vec![0.0f32; nm]; dets.len()];
    for (s, m, v) in done {
        out[s][m] = v;
    }
    out
}

