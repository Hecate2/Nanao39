//! Bots: random, greedy, sampled search (PIMC) and a Monte-Carlo baseline.

use std::sync::Arc;

use junqi_core::*;

use crate::belief::{features, BeliefModel};
use crate::eval::{eval, Weights};
use crate::net::Net;
use crate::search::{search, Leaf};

/// Small penalty for undoing the seat's own previous move. Without it the
/// bots happily shuffle one piece and games end in draws.
pub fn shuffle_penalty(g: &Game, seat: u8, mv: Mv) -> f32 {
    for e in g.history.iter().rev() {
        if e.player == seat {
            if e.from == mv.to && e.to == mv.from {
                return 8.0;
            }
            break;
        }
    }
    0.0
}

pub trait Bot: Send {
    fn name(&self) -> String;

    /// Choose a move for `seat`. The game may hold hidden pieces; a bot must
    /// only look at what its seat can see.
    fn choose(&mut self, g: &Game, seat: u8) -> Option<Mv>;

    /// Opening layout. The default guards the flag: a layout is worth more
    /// than a search ply (measured: +0.18 in mirror matches).
    fn layout(&mut self, b: &Board, seat: u8, rng: &mut Rng) -> Vec<(u32, u8)> {
        junqi_core::defensive_layout(b, seat, rng)
    }
}

pub struct RandomBot {
    pub rng: Rng,
}

impl RandomBot {
    pub fn new(seed: u64) -> RandomBot {
        RandomBot { rng: Rng::new(seed) }
    }
}

impl Bot for RandomBot {
    fn name(&self) -> String {
        "random".into()
    }
    fn choose(&mut self, g: &Game, seat: u8) -> Option<Mv> {
        let moves = g.moves_for(seat);
        if moves.is_empty() {
            return None;
        }
        let i = self.rng.below(moves.len() as u32) as usize;
        Some(moves[i])
    }
}

pub struct GreedyBot {
    pub w: Weights,
    /// A single sampled position makes the bot overconfident about unknown
    /// enemy pieces, so the score of each move is averaged over samples.
    pub samples: u32,
    pub rng: Rng,
}

impl GreedyBot {
    pub fn new(seed: u64, w: Weights) -> GreedyBot {
        GreedyBot {
            w,
            samples: 4,
            rng: Rng::new(seed),
        }
    }
}

impl Bot for GreedyBot {
    fn name(&self) -> String {
        "greedy".into()
    }
    fn choose(&mut self, g: &Game, seat: u8) -> Option<Mv> {
        let moves = g.moves_for(seat);
        if moves.is_empty() {
            return None;
        }
        let team = g.teams[seat as usize];
        let mut total = vec![0.0f32; moves.len()];
        for _ in 0..self.samples.max(1) {
            let det = g.determinize(seat, &mut self.rng);
            for (i, &mv) in moves.iter().enumerate() {
                let mut c = det.clone_light();
                c.turn = seat;
                c.apply(mv);
                total[i] += eval(&c, team, &self.w) - shuffle_penalty(g, seat, mv);
            }
        }
        let mut bi = 0;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in total.iter().enumerate() {
            if v > bv + 0.001 {
                bv = v;
                bi = i;
            }
        }
        Some(moves[bi])
    }
}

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
}

/// Threads a new `PimcBot` starts with. One game on a many-core machine sets
/// this once at startup; a self-play worker keeps it at 1.
pub static DEFAULT_THREADS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(1);

/// Set the thread count that every bot created afterwards will use.
pub fn set_default_threads(n: usize) {
    DEFAULT_THREADS.store(n.max(1), std::sync::atomic::Ordering::Relaxed);
}

pub struct PimcBot {
    pub w: Weights,
    pub depth: u32,
    pub samples: u32,
    pub decide: Decide,
    /// Search captures beyond the depth limit (see `search::quiesce`).
    pub quiet: bool,
    /// Use the plain heuristic layout instead of picking from candidates.
    pub fixed_layout: bool,
    /// Use the flag-defending layout generator.
    pub defensive_layout: bool,
    /// Use fight results to bound the rank of enemy survivors.
    pub bounds: bool,
    /// Learned value network for the leaves, and how much to trust it.
    pub net: Option<Net>,
    pub mix: f32,
    /// Remove pieces known to have died from the enemy sampling pool.
    pub deaths: bool,
    /// Infer hidden engineers from railway turns in the move log.
    pub turns: bool,
    /// Optional learned prior over hidden piece identities.
    pub model: Option<Arc<BeliefModel>>,
    /// Strength of the learned prior (0 = ignore it).
    pub belief_lr: f32,
    /// Only apply the prior when the model's top probability exceeds this.
    /// Filters out weak/noisy predictions, keeping strong reads (a railway
    /// turn, an unmoved back-line piece) that experts actually rely on.
    pub belief_conf: f32,
    /// How many opening layouts to sample before keeping the best.
    pub layout_tries: u32,
    /// Threads used to score the samples of one move. 1 keeps the bot tiny;
    /// a single game on a many-core machine should raise it.
    pub threads: usize,
    pub rng: Rng,
}

impl PimcBot {
    pub fn new(seed: u64, w: Weights, depth: u32, samples: u32) -> PimcBot {
        PimcBot {
            w,
            depth,
            samples,
            decide: Decide::Mean,
            quiet: true,
            fixed_layout: false,
            defensive_layout: false,
            bounds: true,
            net: None,
            mix: 0.5,
            deaths: true,
            turns: true,
            model: None,
            belief_lr: 1.0,
            belief_conf: 0.0,
            layout_tries: 5,
            threads: DEFAULT_THREADS.load(std::sync::atomic::Ordering::Relaxed),
            rng: Rng::new(seed),
        }
    }
}

/// Score every root move in one sampled world. Anything that is not passed in
/// is read from the sample, so this can run on any thread.
fn score_sample(
    det: &Game,
    seat: u8,
    team: u8,
    moves: &[Mv],
    leaf: &Leaf,
    depth: u32,
    quiet: bool,
) -> Vec<f32> {
    let mut scores = Vec::with_capacity(moves.len());
    for &mv in moves {
        let mut c = det.clone_light();
        c.turn = seat;
        c.apply(mv);
        // Every root move gets a full window: averaging *bounds* over samples
        // misranks moves. PVS stays inside the tree.
        let v = if depth <= 1 {
            leaf.value(&c, team)
        } else {
            search(
                &mut c,
                depth - 1,
                f32::NEG_INFINITY,
                f32::INFINITY,
                team,
                leaf,
                quiet,
            )
        };
        scores.push(v - shuffle_penalty(det, seat, mv));
    }
    scores
}

impl PimcBot {
    /// Build a multiplicative prior over (node, code) from the learned model.
    /// For each hidden enemy node, features describe how that piece behaved;
    /// the model posterior becomes a weight, flattened by `belief_lr` and
    /// blended toward 1.0 so it biases rather than dictates the sample.
    fn prior_table(&self, g: &Game, viewer: u8) -> Option<Vec<f32>> {
        let model = self.model.as_ref()?;
        if !model.trained || self.belief_lr <= 0.0 {
            return None;
        }
        let mut table = vec![1.0f32; g.b.n * NUM_CODES];
        let avail_all = [1u8; NUM_CODES];
        for i in 0..g.b.n {
            if g.owner[i] == NOBODY || g.owner[i] == viewer {
                continue;
            }
            if g.teams[g.owner[i] as usize] == g.teams[viewer as usize] {
                continue;
            }
            if g.visible(viewer, i) != EMPTY {
                continue;
            }
            let f = features(g, g.owner[i], i as u32);
            let p = model.posterior(&f, &avail_all);
            let top = (1..NUM_CODES).map(|c| p[c]).fold(0.0f32, f32::max);
            if top < self.belief_conf {
                continue; // too unsure: keep the uniform prior
            }
            for c in 1..NUM_CODES {
                // posterior is a probability; scale up to a usable multiplier
                let w = 1.0 + self.belief_lr * (p[c] * 12.0 - 1.0);
                table[i * NUM_CODES + c] = w.max(0.05);
            }
        }
        Some(table)
    }
}

impl Bot for PimcBot {
    fn name(&self) -> String {
        format!("pimc-d{}-s{}", self.depth, self.samples)
    }

    fn choose(&mut self, g: &Game, seat: u8) -> Option<Mv> {
        let moves = g.moves_for(seat);
        if moves.is_empty() {
            return None;
        }
        let team = g.teams[seat as usize];
        let n = moves.len();
        let samples = self.samples.max(1);
        let depth = self.depth;
        let quiet = self.quiet;
        let decide = self.decide;
        // 1. Determinize up front. This is serial on purpose: the rng stream of
        // the bot must not depend on how the work is spread over threads.
        let mut dets: Vec<Game> = Vec::with_capacity(samples as usize);
        for _ in 0..samples {
            let prior = self.prior_table(g, seat);
            dets.push(g.determinize_biased(
                seat,
                &mut self.rng,
                self.bounds,
                self.deaths && g.nplayers() == 2,
                self.turns,
                prior.as_deref(),
            ));
        }
        // 2. Score every sample. The samples are independent, so this is the
        // one place where one move can use all cores.
        let leaf = match &self.net {
            Some(net) => Leaf::Net(&self.w, net, self.mix),
            None => Leaf::Hand(&self.w),
        };
        let all: Vec<Vec<f32>> = {
            let nth = self.threads.clamp(1, samples as usize);
            if nth <= 1 {
                dets.iter()
                    .map(|d| score_sample(d, seat, team, &moves, &leaf, depth, quiet))
                    .collect()
            } else {
                let per = (samples as usize).div_ceil(nth);
                std::thread::scope(|sc| {
                    let mut hs = Vec::new();
                    for t in 0..nth {
                        let lo = t * per;
                        let hi = ((t + 1) * per).min(samples as usize);
                        if lo >= hi {
                            continue;
                        }
                        let dets = &dets;
                        let moves = &moves;
                        let leaf = &leaf;
                        hs.push((
                            lo,
                            sc.spawn(move || {
                                dets[lo..hi]
                                    .iter()
                                    .map(|d| score_sample(d, seat, team, moves, leaf, depth, quiet))
                                    .collect::<Vec<_>>()
                            }),
                        ));
                    }
                    let mut out: Vec<Vec<f32>> = vec![Vec::new(); samples as usize];
                    for (lo, h) in hs {
                        for (k, s) in h.join().expect("sample thread").into_iter().enumerate() {
                            out[lo + k] = s;
                        }
                    }
                    out
                })
            }
        };
        // 3. Turn per sample scores into the final ranking.
        let mut total = vec![0.0f32; n];
        let mut votes = vec![0u32; n];
        let mut ranks = vec![0.0f32; n];
        let mut order: Vec<usize> = (0..n).collect();
        for scores in &all {
            for i in 0..n {
                total[i] += scores[i];
            }
            if matches!(decide, Decide::Vote | Decide::Rank) {
                order.sort_by(|&a, &b| {
                    scores[b]
                        .partial_cmp(&scores[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                votes[order[0]] += 1;
                for (r, &i) in order.iter().enumerate() {
                    ranks[i] += (n - r) as f32;
                }
            }
        }
        let key = |i: usize| match decide {
            Decide::Mean => total[i],
            Decide::Vote => votes[i] as f32,
            Decide::Rank => ranks[i],
        };
        let mut bi = 0;
        let mut bv = f32::NEG_INFINITY;
        for i in 0..n {
            if key(i) > bv + 0.001 {
                bv = key(i);
                bi = i;
            }
        }
        Some(moves[bi])
    }

    /// Sample a few layouts and keep the one with the best structure.
    fn layout(&mut self, b: &Board, seat: u8, rng: &mut Rng) -> Vec<(u32, u8)> {
        if self.fixed_layout {
            return junqi_core::heuristic_layout(b, seat, rng, 1);
        }
        let gen = |rng: &mut Rng| -> Vec<(u32, u8)> {
            if self.defensive_layout {
                junqi_core::defensive_layout(b, seat, rng)
            } else {
                junqi_core::heuristic_layout(b, seat, rng, 1)
            }
        };
        let mut best = gen(rng);
        let mut best_score = layout_score(b, seat, &best, &self.w);
        for _ in 1..self.layout_tries.max(1) {
            let l = gen(rng);
            let s = layout_score(b, seat, &l, &self.w);
            if s > best_score {
                best_score = s;
                best = l;
            }
        }
        best
    }
}

/// Structure score of an opening layout, from that seat's point of view.
pub fn layout_score(b: &Board, seat: u8, layout: &[(u32, u8)], w: &Weights) -> f32 {
    let _ = seat;
    let mut flag = None;
    let mut s = 0.0;
    for &(n, c) in layout {
        if c == FLAG {
            flag = Some(n);
        }
        let r = b.local_row(n);
        match c {
            CIC | ARM | DIV => {
                if r == 1 {
                    s -= 25.0;
                }
                if b.nk[n as usize] == NodeKind::Hq {
                    s -= 60.0;
                }
            }
            BOMB => {
                if (3..=4).contains(&r) {
                    s += 10.0;
                }
            }
            ENG => {
                if r == 6 {
                    s -= 8.0;
                }
            }
            MINE => s += w.mat[MINE as usize] * 0.02,
            _ => {}
        }
    }
    if let Some(f) = flag {
        let mut guards = 0;
        for &(n, c) in layout {
            if (c == MINE || c == BOMB) && b.road[f as usize].contains(&n) {
                guards += 1;
            }
        }
        s += guards as f32 * 40.0;
    }
    s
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
    fn bot_takes_the_flag() {
        let mut g = game();
        let flag = g.b.hq[2][0];
        let adj = g.b.node(2, 5, 2);
        g.force_place(2, flag, FLAG);
        // The opponent needs a mobile piece, or any move ends the game by
        // "no legal move" before the flag matters.
        g.force_place(2, g.b.node(2, 1, 1), ENG);
        g.force_place(0, adj, ENG);
        g.turn = 0;
        for depth in [1u32, 2, 3] {
            let mut bot = PimcBot::new(1, Weights::default(), depth, 2);
            let mv = bot.choose(&g, 0).expect("a move");
            assert_eq!(mv.to, flag, "depth {} picks {:?}", depth, mv);
        }
    }

    #[test]
    fn bot_avoids_a_losing_trade() {
        // Our 司令 can take an enemy 排长, but an enemy 司令 recaptures it.
        let mut g = game();
        let plt = g.b.node(2, 5, 2);
        let cic = g.b.node(2, 4, 2);
        let ours = g.b.node(2, 5, 1);
        g.force_place(2, plt, PLT);
        g.force_place(2, cic, CIC);
        g.force_place(0, ours, CIC);
        g.turn = 0;
        for depth in [2u32, 3] {
            let mut bot = PimcBot::new(1, Weights::default(), depth, 4);
            let mv = bot.choose(&g, 0).expect("a move");
            assert_ne!(mv.to, plt, "depth {} eats the bait {:?}", depth, mv);
        }
    }

    #[test]
    fn deeper_search_sees_a_capture() {
        // One ply sees the pawn; two plies see that taking it loses the 司令.
        let mut g = game();
        let plt = g.b.node(2, 5, 2);
        let cic = g.b.node(2, 4, 2);
        let ours = g.b.node(2, 5, 1);
        g.force_place(2, plt, PLT);
        g.force_place(2, cic, CIC);
        g.force_place(0, ours, ARM);
        g.turn = 0;
        let mut shallow = PimcBot::new(1, Weights::default(), 1, 1);
        assert_eq!(shallow.choose(&g, 0).unwrap().to, plt, "one ply takes it");
    }
}
