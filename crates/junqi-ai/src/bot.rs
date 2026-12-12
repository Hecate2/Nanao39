//! Bots: random, greedy, sampled search (PIMC) and a Monte-Carlo baseline.

use junqi_core::*;

use crate::eval::{eval, Weights};
use crate::search::search;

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

    /// Opening layout. The default is the heuristic generator.
    fn layout(&mut self, b: &Board, seat: u8, rng: &mut Rng) -> Vec<(u32, u8)> {
        junqi_core::heuristic_layout(b, seat, rng, 1)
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
pub struct PimcBot {
    pub w: Weights,
    pub depth: u32,
    pub samples: u32,
    /// Use the move log to rule out mines and flags for pieces that moved.
    pub use_belief: bool,
    pub rng: Rng,
}

impl PimcBot {
    pub fn new(seed: u64, w: Weights, depth: u32, samples: u32) -> PimcBot {
        PimcBot {
            w,
            depth,
            samples,
            use_belief: true,
            rng: Rng::new(seed),
        }
    }

    /// Same bot without the belief update (experiment baseline).
    pub fn plain(seed: u64, w: Weights, depth: u32, samples: u32) -> PimcBot {
        let mut b = PimcBot::new(seed, w, depth, samples);
        b.use_belief = false;
        b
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
        let mut total = vec![0.0f32; moves.len()];
        let samples = self.samples.max(1);
        for _ in 0..samples {
            let det = if self.use_belief {
                g.determinize(seat, &mut self.rng)
            } else {
                g.determinize_plain(seat, &mut self.rng)
            };
            for (i, &mv) in moves.iter().enumerate() {
                if self.depth == 1 {
                    let mut c = det.clone_light();
                    c.turn = seat;
                    c.apply(mv);
                    total[i] += eval(&c, team, &self.w);
                } else {
                    let mut c = det.clone_light();
                    c.turn = seat;
                    c.apply(mv);
                    total[i] += search(
                        &mut c,
                        self.depth - 1,
                        f32::NEG_INFINITY,
                        f32::INFINITY,
                        team,
                        &self.w,
                    );
                }
                total[i] -= shuffle_penalty(g, seat, mv);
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

    /// Sample a few layouts and keep the one with the best structure.
    fn layout(&mut self, b: &Board, seat: u8, rng: &mut Rng) -> Vec<(u32, u8)> {
        let mut best = junqi_core::heuristic_layout(b, seat, rng, 1);
        let mut best_score = layout_score(b, seat, &best, &self.w);
        for _ in 0..5 {
            let style = rng.below(3) as u8;
            let l = junqi_core::heuristic_layout(b, seat, rng, style);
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
            if c == MINE && b.road[f as usize].contains(&n) {
                guards += 1;
            }
        }
        s += guards as f32 * 30.0;
    }
    s
}

/// Flat Monte-Carlo with UCB over the root moves and random playouts.
pub struct MctsBot {
    pub iters: u32,
    pub w: Weights,
    pub rng: Rng,
}

impl MctsBot {
    pub fn new(seed: u64, iters: u32, w: Weights) -> MctsBot {
        MctsBot {
            iters,
            w,
            rng: Rng::new(seed),
        }
    }
}

impl Bot for MctsBot {
    fn name(&self) -> String {
        format!("mcts-{}", self.iters)
    }

    fn choose(&mut self, g: &Game, seat: u8) -> Option<Mv> {
        let moves = g.moves_for(seat);
        if moves.is_empty() {
            return None;
        }
        let team = g.teams[seat as usize];
        let det = g.determinize(seat, &mut self.rng);
        let n = moves.len();
        let mut visits = vec![0u32; n];
        let mut wins = vec![0.0f32; n];
        let mut total = 0u32;
        for it in 0..self.iters.max(n as u32) {
            let i = if (it as usize) < n {
                it as usize
            } else {
                let mut bi = 0;
                let mut bv = f32::NEG_INFINITY;
                let ln = ((total as f32) + 1.0).ln();
                for k in 0..n {
                    if visits[k] == 0 {
                        bi = k;
                        break;
                    }
                    let mean = wins[k] / visits[k] as f32;
                    let v = mean + 0.7 * (ln / visits[k] as f32).sqrt();
                    if v > bv {
                        bv = v;
                        bi = k;
                    }
                }
                bi
            };
            let mut c = det.clone_light();
            c.turn = seat;
            c.apply(moves[i]);
            let r = rollout(&mut c, team, &mut self.rng, &self.w);
            visits[i] += 1;
            wins[i] += r;
            total += 1;
        }
        let mut bi = 0;
        let mut bv = f32::NEG_INFINITY;
        for k in 0..n {
            let mean = if visits[k] == 0 {
                f32::NEG_INFINITY
            } else {
                wins[k] / visits[k] as f32
            };
            if mean > bv {
                bv = mean;
                bi = k;
            }
        }
        Some(moves[bi])
    }
}

fn rollout(g: &mut Game, team: u8, rng: &mut Rng, w: &Weights) -> f32 {
    let mut buf = Vec::with_capacity(64);
    let mut ply = 0;
    while g.status == Status::Playing && ply < 120 {
        g.gen_moves(&mut buf);
        if buf.is_empty() {
            break;
        }
        let mv = buf[rng.below(buf.len() as u32) as usize];
        g.apply(mv);
        ply += 1;
    }
    match g.status {
        Status::Finished { winner } => {
            if winner == team {
                1.0
            } else {
                0.0
            }
        }
        Status::Draw => 0.5,
        _ => {
            let v = eval(g, team, w);
            if v > 300.0 {
                1.0
            } else if v < -300.0 {
                0.0
            } else {
                0.5 + v / 600.0
            }
        }
    }
}
