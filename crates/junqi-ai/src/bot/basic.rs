use super::*;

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

    /// The latest decision as the bot itself scored it, if the bot records
    /// one. Used only for post-game attribution; never by the game rules.
    fn decision_report(&self) -> Option<DecisionReport> {
        None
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
        let tbl = PosTable::new(&g.b, &self.w);
        let mut total = vec![0.0f32; moves.len()];
        for _ in 0..self.samples.max(1) {
            let det = g.determinize(seat, &mut self.rng);
            for (i, &mv) in moves.iter().enumerate() {
                let mut c = det.clone_light();
                c.turn = seat;
                c.apply_silent(mv);
                total[i] += eval_t(&c, team, &self.w, &tbl) - shuffle_penalty(g, seat, mv);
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

