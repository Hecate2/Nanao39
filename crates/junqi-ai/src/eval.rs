use junqi_core::*;

/// Static values and positional weights. Hill climbing (see `train.rs`)
/// tunes these from self play.
#[derive(Clone, Debug, PartialEq)]
pub struct Weights {
    /// Value of one piece code.
    pub mat: [f32; NUM_CODES],
    /// Bonus for a piece standing closer to the enemy back line.
    pub advance: f32,
    /// Bonus for standing on a railway point.
    pub rail: f32,
    /// Bonus for standing in a camp.
    pub camp: f32,
    /// Bonus for standing in the shared centre (four-country map).
    pub center: f32,
    /// Bonus for each mine that guards the own flag.
    pub hq_guard: f32,
}

impl Default for Weights {
    fn default() -> Self {
        Weights {
            mat: [
                0.0, 4000.0, 70.0, 110.0, 30.0, 40.0, 55.0, 75.0, 95.0, 120.0, 150.0, 200.0, 280.0,
            ],
            advance: 3.0,
            rail: 4.0,
            camp: 8.0,
            center: 12.0,
            hq_guard: 20.0,
        }
    }
}

impl Weights {
    /// Weights kept after a short hill-climbing run (see docs/AI.md).
    pub fn tuned() -> Self {
        Weights {
            mat: [
                0.0, 4000.0, 70.0, 103.6, 30.0, 48.6, 48.2, 75.0, 82.2, 132.2, 182.2, 230.9, 263.8,
            ],
            advance: 3.24,
            rail: 4.15,
            camp: 8.65,
            center: 12.0,
            hq_guard: 17.9,
        }
    }

    /// Named knobs that hill climbing is allowed to change.
    pub const KNOBS: usize = 14;

    pub fn knob(&self, i: usize) -> f32 {
        match i {
            0 => self.mat[BOMB as usize],
            1 => self.mat[ENG as usize],
            2 => self.mat[PLT as usize],
            3 => self.mat[COY as usize],
            4 => self.mat[BAT as usize],
            5 => self.mat[REG as usize],
            6 => self.mat[BRG as usize],
            7 => self.mat[DIV as usize],
            8 => self.mat[ARM as usize],
            9 => self.mat[CIC as usize],
            10 => self.advance,
            11 => self.rail,
            12 => self.camp,
            _ => self.hq_guard,
        }
    }

    pub fn set_knob(&mut self, i: usize, v: f32) {
        let v = v.max(0.0);
        match i {
            0 => self.mat[BOMB as usize] = v,
            1 => self.mat[ENG as usize] = v,
            2 => self.mat[PLT as usize] = v,
            3 => self.mat[COY as usize] = v,
            4 => self.mat[BAT as usize] = v,
            5 => self.mat[REG as usize] = v,
            6 => self.mat[BRG as usize] = v,
            7 => self.mat[DIV as usize] = v,
            8 => self.mat[ARM as usize] = v,
            9 => self.mat[CIC as usize] = v,
            10 => self.advance = v,
            11 => self.rail = v,
            12 => self.camp = v,
            _ => self.hq_guard = v,
        }
    }
}

/// Simple value used for move ordering.
pub fn quick_value(code: u8) -> f32 {
    match code {
        EMPTY => 0.0,
        FLAG => 4000.0,
        MINE => 70.0,
        BOMB => 110.0,
        _ => 30.0 * rank(code) as f32,
    }
}

/// How far a piece has pushed forward: 0 at its own back line, about 6 at
/// its front line, more when it stands in the opposing half.
pub fn progress(g: &Game, owner: u8, node: usize) -> f32 {
    if g.b.nk[node] == NodeKind::Camp {
        return 0.0;
    }
    let h = g.b.home[node];
    if h < 0 {
        return 5.5;
    }
    let row = g.b.local_row(node as u32) as f32;
    if h as u8 == owner {
        6.0 - row
    } else if g.teams[h as usize] == g.teams[owner as usize] {
        2.0
    } else {
        6.0 + (6.0 - row) * 0.15
    }
}

/// Score of a position for one team (zero sum between the two teams).
pub fn eval(g: &Game, team: u8, w: &Weights) -> f32 {
    let mut s = 0.0;
    for i in 0..g.b.n {
        let c = g.code[i];
        if c == EMPTY {
            continue;
        }
        let own = g.teams[g.owner[i] as usize] == team;
        let mut v = w.mat[c as usize];
        if c != MINE && c != FLAG {
            v += w.advance * progress(g, g.owner[i], i);
            if g.b.on_rail(i as u32) {
                v += w.rail;
            }
            if g.b.nk[i as usize] == NodeKind::Camp {
                v += w.camp;
            }
        }
        if g.b.home[i as usize] < 0 {
            v += w.center;
        }
        if own {
            s += v;
        } else {
            s -= v;
        }
    }
    // Mines that stand next to a flag are worth more, for both sides, so the
    // score stays zero sum.
    if w.hq_guard != 0.0 {
        for p in 0..4u8 {
            if !g.seats[p as usize] || !g.alive[p as usize] {
                continue;
            }
            let sign = if g.teams[p as usize] == team { 1.0 } else { -1.0 };
            for i in 0..g.b.n {
                if g.owner[i] == p && g.code[i] == FLAG {
                    let mut guard = 0.0;
                    for &nb in &g.b.road[i] {
                        if g.owner[nb as usize] == p && g.code[nb as usize] == MINE {
                            guard += 1.0;
                        }
                    }
                    s += sign * w.hq_guard * guard;
                }
            }
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn eval_is_zero_sum_from_start() {
        let b = Arc::new(Board::new(MapKind::Two));
        let mut rng = Rng::new(4);
        let l0 = random_layout(&b, 0, &mut rng);
        let l2 = random_layout(&b, 2, &mut rng);
        let mut g = Game::with_seats(b, Visibility::Dark, [true, false, true, false]);
        for (n, c) in l0 {
            g.force_place(0, n, c);
        }
        for (n, c) in l2 {
            g.force_place(2, n, c);
        }
        let w = Weights::default();
        let a = eval(&g, 0, &w);
        let b2 = eval(&g, 1, &w);
        assert!((a + b2).abs() < 1.0, "{} {}", a, b2);
        assert!(a.abs() < 500.0, "roughly balanced start: {}", a);
    }
}
