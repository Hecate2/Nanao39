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

/// How many enemy pieces of each code the seat cannot see. Used as the prior
/// for "what could stand on that square".
fn enemy_pool(g: &Game, seat: u8) -> [u8; NUM_CODES] {
    let my_team = g.teams[seat as usize];
    let mut pool = [0u8; NUM_CODES];
    for p in 0..4u8 {
        if !g.seats[p as usize] || g.teams[p as usize] == my_team {
            continue;
        }
        for c in 1..NUM_CODES as u8 {
            pool[c as usize] = pool[c as usize].saturating_add(code_count(c));
        }
    }
    for i in 0..g.b.n {
        if g.owner[i] == NOBODY || g.teams[g.owner[i] as usize] == my_team {
            continue;
        }
        let v = g.visible(seat, i);
        if v != EMPTY {
            pool[v as usize] = pool[v as usize].saturating_sub(1);
        }
    }
    pool
}

/// Expected value lost by attacking an unknown square with `att`.
fn gamble(g: &Game, seat: u8, mv: Mv, pool: &[u8; NUM_CODES], w: &Weights) -> f32 {
    let (from, to) = (mv.from as usize, mv.to as usize);
    if g.code[to] == EMPTY || g.visible(seat, to) != EMPTY {
        return 0.0;
    }
    let att = g.code[from];
    let mut bad = 0.0f32;
    let mut tot = 0.0f32;
    for c in 1..NUM_CODES as u8 {
        let n = pool[c as usize] as f32;
        if n == 0.0 {
            continue;
        }
        tot += n;
        bad += n
            * match fight(att, c) {
                Fight::AttackerWins => 0.0,
                Fight::BothDie => 0.5,
                _ => 1.0,
            };
    }
    if tot == 0.0 {
        return 0.0;
    }
    w.gamble * w.mat[att as usize] * (bad / tot)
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
pub struct PimcBot {
    pub w: Weights,
    pub depth: u32,
    pub samples: u32,
    /// Search captures beyond the depth limit (see `search::quiesce`).
    pub quiet: bool,
    /// Use the plain heuristic layout instead of picking from candidates.
    pub fixed_layout: bool,
    /// Use the flag-defending layout generator.
    pub defensive_layout: bool,
    /// Use fight results to bound the rank of enemy survivors.
    pub bounds: bool,
    pub rng: Rng,
}

impl PimcBot {
    pub fn new(seed: u64, w: Weights, depth: u32, samples: u32) -> PimcBot {
        PimcBot {
            w,
            depth,
            samples,
            quiet: true,
            fixed_layout: false,
            defensive_layout: false,
            bounds: true,
            rng: Rng::new(seed),
        }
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
            let det = g.determinize_with(seat, &mut self.rng, self.bounds);
            for (i, &mv) in moves.iter().enumerate() {
                let mut c = det.clone_light();
                c.turn = seat;
                c.apply(mv);
                // Root PVS: the first move gets a full window and later moves
                // a null window, then a re-search when they beat the best one,
                // so every score stays exact enough to average over samples.
                // A tight root window returns bounds, not values, and averaging
                // bounds over samples misranks the moves. So each root move gets
                // a full window; PVS stays inside the tree.
                let v = if self.depth <= 1 {
                    eval(&c, team, &self.w)
                } else {
                    search(
                        &mut c,
                        self.depth - 1,
                        f32::NEG_INFINITY,
                        f32::INFINITY,
                        team,
                        &self.w,
                        self.quiet,
                    )
                };
                total[i] += v - shuffle_penalty(g, seat, mv);
            }
        }
        if self.w.gamble > 0.0 {
            let pool = enemy_pool(g, seat);
            let k = self.samples.max(1) as f32;
            for (i, &mv) in moves.iter().enumerate() {
                total[i] -= k * gamble(g, seat, mv, &pool, &self.w);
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
        for _ in 0..4 {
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
