use junqi_core::*;

/// Static values and positional weights. These hand-tuned numbers are the
/// evaluation used by the search (parameter tuning was tried and removed;
/// see docs/AI.md).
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
    /// Penalty (a fraction of the piece value) for standing where an enemy
    /// can reach it in one step and no friendly piece can answer.
    pub hanging: f32,
    /// Penalty when an enemy stands next to a flag.
    pub flag_danger: f32,
    /// Extra value for an engineer per enemy mine it can clear.
    pub eng: f32,
    /// Extra value for a bomb per enemy high-rank piece it can trade for.
    pub bomb_big: f32,
    /// Extra value for 司令 once the enemy has no bomb left to kill it.
    pub cic_safe: f32,
    /// Extra value for a mine once the enemy can no longer clear mines.
    pub mine_lock: f32,
    /// Scale of the flag-race term: material that can reach a flag within
    /// three moves. 0 disables it. A 2-ply search only notices a raider once
    /// it is already adjacent, while more than 80% of games end by flag
    /// capture, so this is the one strategic feature the search cannot see.
    pub race: f32,
    /// Double-engineer (双工兵/双飞) threat: for each flag, when at least two
    /// enemy engineers can reach it within three moves, the flag is in danger
    /// because one engineer can clear a mine and the second can fly in before
    /// the defender gets two answers. 0 disables it.
    pub double_eng: f32,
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
            hanging: 0.0,
            flag_danger: 0.0,
            eng: 0.0,
            bomb_big: 0.0,
            cic_safe: 0.0,
            mine_lock: 0.0,
            race: 0.0,
            double_eng: 0.0,
        }
    }
}

impl Weights {
    /// Named knobs, kept for weight-inspection tooling.
    pub const KNOBS: usize = 21;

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
            13 => self.hq_guard,
            14 => self.hanging,
            15 => self.flag_danger,
            16 => self.eng,
            17 => self.bomb_big,
            18 => self.cic_safe,
            19 => self.mine_lock,
            _ => self.double_eng,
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
            13 => self.hq_guard = v,
            14 => self.hanging = v,
            15 => self.flag_danger = v,
            16 => self.eng = v,
            17 => self.bomb_big = v,
            18 => self.cic_safe = v,
            19 => self.mine_lock = v,
            _ => self.double_eng = v,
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

/// How far a piece has pushed forward: 0 at its own back line, 5 at its own
/// front line, up to about 12 on the far back line of the enemy.
#[inline]
pub fn progress(g: &Game, owner: u8, node: usize) -> f32 {
    if g.b.nk[node] == NodeKind::Camp {
        return 0.0;
    }
    let h = g.b.home[node];
    if h < 0 {
        return 6.0;
    }
    let row = g.b.row[node] as f32;
    let h = h as u8;
    if h == owner {
        6.0 - row
    } else if g.teams[h as usize] == g.teams[owner as usize] {
        2.0
    } else {
        5.0 + row
    }
}

/// Which owners have a piece one step away, by road or along a clear railway.
fn neighbours(g: &Game) -> [u8; MAX_NODES] {
    let mut near = [0u8; MAX_NODES];
    for line in &g.b.lines {
        let mut prev = usize::MAX;
        for &id in line {
            let i = id as usize;
            if g.code[i] == EMPTY {
                continue;
            }
            if prev != usize::MAX {
                near[i] |= 1 << g.owner[prev];
                near[prev] |= 1 << g.owner[i];
            }
            prev = i;
        }
    }
    for i in 0..g.b.n {
        if g.code[i] == EMPTY {
            continue;
        }
        for &nb in &g.b.road[i] {
            let j = nb as usize;
            if g.code[j] != EMPTY {
                near[i] |= 1 << g.owner[j];
            }
        }
    }
    near
}

/// How dangerous the enemy pieces that can actually reach `i` are.
/// 0 = nobody can take it, 1 = an enemy can win the fight, 0.5 = a bomb trades.
/// Unlike a plain "enemy nearby" test this never punishes a 司令 for standing
/// next to an 工兵 — the old version did, which is why the risk term tested
/// as harmful. Mines and flags are skipped here (flag defence is separate).
fn real_threats(g: &Game) -> [f32; MAX_NODES] {
    let mut out = [0.0f32; MAX_NODES];
    for i in 0..g.b.n {
        let c = g.code[i];
        if c == EMPTY || c == MINE || c == FLAG || g.b.nk[i] == NodeKind::Camp {
            continue;
        }
        let team = g.teams[g.owner[i] as usize];
        let mut worst = 0.0f32;
        let mut consider = |e: u8, eo: u8| {
            if g.teams[eo as usize] == team {
                return;
            }
            if !is_mobile(e) && e != BOMB {
                return; // mines and flags cannot chase a piece
            }
            let w = match fight(e, c) {
                Fight::AttackerWins => 1.0,
                Fight::BothDie => 0.5,
                _ => 0.0,
            };
            if w > worst {
                worst = w;
            }
        };
        for &nb in &g.b.road[i] {
            let j = nb as usize;
            if g.code[j] != EMPTY {
                consider(g.code[j], g.owner[j]);
            }
        }
        for &(li, pos) in &g.b.lines_of[i] {
            let line = &g.b.lines[li as usize];
            for k in (0..pos as usize).rev() {
                let j = line[k] as usize;
                if g.code[j] != EMPTY {
                    consider(g.code[j], g.owner[j]);
                    break;
                }
            }
            for k in (pos as usize + 1)..line.len() {
                let j = line[k] as usize;
                if g.code[j] != EMPTY {
                    consider(g.code[j], g.owner[j]);
                    break;
                }
            }
        }
        out[i] = worst;
    }
    out
}

/// The four parts of the score. `eval` is their sum; keeping them apart is
/// what lets the engine explain a move.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Terms {
    /// Piece values.
    pub material: f32,
    /// Forward progress, railways, camps and the centre.
    pub position: f32,
    /// Pieces standing where an enemy can take them.
    pub risk: f32,
    /// Flag safety: guards and enemy pressure.
    pub flag: f32,
    /// Hand-coordinated team tactics (four-player map). Zero on two-player
    /// boards because no weight enables it there by default.
    pub coop: f32,
}

impl Terms {
    pub fn total(&self) -> f32 {
        self.material + self.position + self.risk + self.flag + self.coop
    }
}

/// Positional value of a mobile piece at each node for one `Weights`: the
/// advance, railway and camp terms, split by the piece's relation to the node
/// (own camp, ally camp, enemy camp). It depends only on the board and the
/// weights, so a search builds it once instead of doing a multiply and a few
/// branches for every piece on every leaf.
#[derive(Clone)]
pub struct PosTable {
    pub own: [f32; MAX_NODES],
    pub ally: [f32; MAX_NODES],
    pub enemy: [f32; MAX_NODES],
}

impl PosTable {
    pub fn new(b: &Board, w: &Weights) -> PosTable {
        let mut own = [0.0f32; MAX_NODES];
        let mut ally = [0.0f32; MAX_NODES];
        let mut enemy = [0.0f32; MAX_NODES];
        for i in 0..b.n {
            let rail = b.rail_point[i];
            if b.nk[i] == NodeKind::Camp {
                // progress is 0 in a camp; no camp point is on a railway.
                let v = w.advance * 0.0;
                let v = v + if rail { w.rail } else { 0.0 };
                let v = v + w.camp;
                own[i] = v;
                ally[i] = v;
                enemy[i] = v;
                continue;
            }
            let build = |prog: f32| {
                let mut v = w.advance * prog;
                if rail {
                    v += w.rail;
                }
                v
            };
            if b.home[i] < 0 {
                let v = build(6.0);
                own[i] = v;
                ally[i] = v;
                enemy[i] = v;
            } else {
                let row = b.row[i] as f32;
                own[i] = build(6.0 - row);
                ally[i] = build(2.0);
                enemy[i] = build(5.0 + row);
            }
        }
        PosTable { own, ally, enemy }
    }
}

/// Score of a position for one team (zero sum between the two teams).
pub fn eval(g: &Game, team: u8, w: &Weights) -> f32 {
    terms(g, team, w).total()
}

/// Score using a precomputed `PosTable`.
pub fn eval_t(g: &Game, team: u8, w: &Weights, tbl: &PosTable) -> f32 {
    terms_t(g, team, w, tbl).total()
}

/// The same score, split into parts.
pub fn terms(g: &Game, team: u8, w: &Weights) -> Terms {
    let tbl = PosTable::new(&g.b, w);
    terms_t(g, team, w, &tbl)
}

/// `terms` with a precomputed positional table.
pub fn terms_t(g: &Game, team: u8, w: &Weights, tbl: &PosTable) -> Terms {
    let mut out = Terms::default();
    let near = if w.hanging > 0.0 || w.flag_danger > 0.0 {
        Some(neighbours(g))
    } else {
        None
    };
    let threats = if w.hanging > 0.0 {
        Some(real_threats(g))
    } else {
        None
    };
    let dyn_cnt =
        w.eng > 0.0 || w.bomb_big > 0.0 || w.cic_safe > 0.0 || w.mine_lock > 0.0;
    // Piece counts per team, for value that depends on the phase of the game.
    // A 工兵 is worth little once the mines are gone; a 炸弹 is worth little
    // once the big pieces are gone; a 地雷 is unbeatable once nobody can clear
    // it. Static values get all of these wrong in the endgame.
    let mut cnt = [[0u32; NUM_CODES]; 2];
    if dyn_cnt {
        for i in 0..g.b.n {
            let c = g.code[i];
            if c != EMPTY && g.owner[i] != NOBODY {
                cnt[g.teams[g.owner[i] as usize] as usize][c as usize] += 1;
            }
        }
    }
    let b = &*g.b;
    let code = &g.code;
    let owner = &g.owner;
    let teams = &g.teams;
    let mut material = 0.0f32;
    let mut position = 0.0f32;
    let mut risk_total = 0.0f32;
    if !dyn_cnt && near.is_none() {
        // Common case (the default weights): only material and position.
        let mat = &w.mat;
        let center = w.center;
        let mut occ = g.pieces[0];
        for p in 1..4usize {
            occ = occ.or(g.pieces[p]);
        }
        for i in occ.iter() {
            let c = code[i];
            let p = owner[i];
            let mine_team = teams[p as usize];
            let h = b.home[i];
            let mut pos = 0.0f32;
            // Codes above MINE are the mobile pieces; only they get the
            // advance/rail/camp terms (the same test as != MINE && != FLAG).
            if c > MINE {
                pos += if h < 0 || h == p as i8 {
                    tbl.own[i]
                } else if teams[h as usize] == mine_team {
                    tbl.ally[i]
                } else {
                    tbl.enemy[i]
                };
            }
            if h < 0 {
                pos += center;
            }
            let m = mat[c as usize];
            if mine_team == team {
                material += m;
                position += pos;
            } else {
                material -= m;
                position -= pos;
            }
        }
    } else {
        let mut occ = g.pieces[0];
        for p in 1..4usize {
            occ = occ.or(g.pieces[p]);
        }
        for i in occ.iter() {
            let c = code[i];
            let p = owner[i];
            let mine_team = teams[p as usize];
            let own = mine_team == team;
            let sign = if own { 1.0 } else { -1.0 };
            let mut pos = 0.0f32;
            let mut risk = 0.0f32;
            let h = b.home[i];
            if c > MINE {
                pos += if h < 0 || h == p as i8 {
                    tbl.own[i]
                } else if teams[h as usize] == mine_team {
                    tbl.ally[i]
                } else {
                    tbl.enemy[i]
                };
                let et = 1 - mine_team as usize;
                if c == ENG && w.eng > 0.0 {
                    pos += w.eng * cnt[et][MINE as usize] as f32;
                }
                if c == BOMB && w.bomb_big > 0.0 {
                    let big = cnt[et][CIC as usize]
                        + cnt[et][ARM as usize]
                        + cnt[et][DIV as usize]
                        + cnt[et][BRG as usize];
                    pos += w.bomb_big * big as f32;
                }
                if c == CIC && w.cic_safe > 0.0 && cnt[et][BOMB as usize] == 0 {
                    pos += w.cic_safe;
                }
                if let Some(near) = &near {
                    let mut friend = false;
                    let mut enemy = false;
                    for o in 0..4u8 {
                        if near[i] & (1 << o) != 0 {
                            if teams[o as usize] == mine_team {
                                friend = true;
                            } else {
                                enemy = true;
                            }
                        }
                    }
                    if enemy {
                        let danger = threats.map(|t| t[i]).unwrap_or(0.0);
                        if danger > 0.0 {
                            let scale = if friend { 0.25 } else { 0.8 };
                            risk -= w.hanging * w.mat[c as usize] * danger * scale;
                        }
                    }
                }
            }
            if h < 0 {
                pos += w.center;
            }
            if c == MINE && w.mine_lock > 0.0 {
                let et = 1 - mine_team as usize;
                if cnt[et][ENG as usize] == 0 && cnt[et][BOMB as usize] == 0 {
                    pos += w.mine_lock;
                }
            }
            material += sign * w.mat[c as usize];
            position += sign * pos;
            risk_total += sign * risk;
        }
    }
    out.material = material;
    out.position = position;
    out.risk = risk_total;
    // How well the flag is screened. One pass over the board, not one per seat:
    // the old loop walked every node four times and was a large share of `eval`.
    if w.hq_guard != 0.0 || w.flag_danger != 0.0 {
        // Flags never leave a headquarters (and `hqs` is in ascending node
        // order, the same order a full board scan would visit them in).
        for &node in &b.hqs {
            let i = node as usize;
            if g.code[i] != FLAG {
                continue;
            }
            let p = g.owner[i];
            if p == NOBODY || !g.seats[p as usize] || !g.alive[p as usize] {
                continue;
            }
            let sign = if g.teams[p as usize] == team { 1.0 } else { -1.0 };
            if w.hq_guard != 0.0 {
                let mut guard = 0.0;
                for &nb in &g.b.road[i] {
                    if g.owner[nb as usize] == p && g.code[nb as usize] == MINE {
                        guard += 1.0;
                    }
                }
                out.flag += sign * w.hq_guard * guard;
            }
            if w.flag_danger > 0.0 {
                if let Some(near) = &near {
                    let mut threat = false;
                    for o in 0..4u8 {
                        if near[i] & (1 << o) != 0 && g.teams[o as usize] != g.teams[p as usize] {
                            threat = true;
                        }
                    }
                    if threat {
                        out.flag -= sign * w.flag_danger;
                    }
                }
            }
        }
    }
    // Flag race: worth of the material that can reach a flag within three
    // moves. The search is too shallow to see a raid forming, and the static
    // position term rewards advancing without knowing *where* the flags are.
    if w.race > 0.0 {
        for &node in &b.hqs {
            let i = node as usize;
            if g.code[i] != FLAG || g.owner[i] == NOBODY {
                continue;
            }
            let p = g.owner[i];
            let ord = g.b.hq_of[i];
            if ord < 0 {
                continue;
            }
            let mut press = 0.0;
            for &j in &g.b.hq_zone[ord as usize] {
                let j = j as usize;
                let c = g.code[j];
                if c == EMPTY || c == FLAG || c == MINE || g.owner[j] == NOBODY {
                    continue;
                }
                if g.teams[g.owner[j] as usize] == g.teams[p as usize] {
                    continue;
                }
                let d = g.b.hq_dist[ord as usize][j] as f32;
                press += w.mat[c as usize] * (4.0 - d) * w.race;
            }
            if g.teams[p as usize] == team {
                out.flag -= press;
            } else {
                out.flag += press;
            }
        }
    }
    // Double-engineer threat (双工兵/双飞): two or more enemy engineers within
    // three moves of a flag are worth more than the sum of their 30-point
    // material once a mine screen is present -- one clears a mine, the second
    // flies in, and the defender cannot answer both in time. The sign is
    // always from the evaluated team's point of view, so the term is
    // zero-sum and works for both attacking and defensive coordination.
    if w.double_eng != 0.0 {
        let mut press = 0.0f32;
        for &f in &b.hqs {
            let fi = f as usize;
            if code[fi] != FLAG {
                continue;
            }
            let fp = owner[fi];
            if fp == NOBODY {
                continue;
            }
            let ft = teams[fp as usize];
            let ord = b.hq_of[fi];
            if ord < 0 {
                continue;
            }
            let dist = &b.hq_dist[ord as usize];
            let mut guards = 0u32;
            for &nb in &b.road[fi] {
                let ni = nb as usize;
                if owner[ni] == fp && code[ni] == MINE {
                    guards += 1;
                }
            }
            let mut engs = 0u32;
            let mut prox = 0.0f32;
            for &j in &b.hq_zone[ord as usize] {
                let ji = j as usize;
                if code[ji] != ENG {
                    continue;
                }
                let o = owner[ji];
                if o == NOBODY || teams[o as usize] == ft {
                    continue;
                }
                let d = dist[ji];
                if d <= 3 {
                    engs += 1;
                    prox += 4.0 - d as f32;
                }
            }
            if engs >= 2 {
                // Without a mine screen any piece can already take the flag;
                // the extra engineer pair matters most while mines remain.
                let scale = if guards > 0 { 1.0 } else { 0.35 };
                let threat = prox * (engs - 1) as f32 * scale;
                if ft == team {
                    press -= threat;
                } else {
                    press += threat;
                }
            }
        }
        out.coop = w.double_eng * press;
    }
    out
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

    #[test]
    fn double_engineer_threat_needs_two_engineers_and_is_zero_sum() {
        let b = Arc::new(Board::new(MapKind::Four));
        let mut g = Game::with_seats(b, Visibility::All, [true; 4]);
        let flag_node = g.b.hq[1][0];
        g.force_place(1, flag_node, FLAG);
        let guard = g.b.road[flag_node as usize]
            .iter()
            .copied()
            .find(|&n| g.code[n as usize] == EMPTY)
            .expect("a road neighbour for the mine");
        g.force_place(1, guard, MINE);
        let ord = g.b.hq_of[flag_node as usize] as usize;
        let cand: Vec<u32> = g.b.hq_zone[ord]
            .iter()
            .copied()
            .filter(|&n| {
                n != flag_node && n != guard && g.code[n as usize] == EMPTY
            })
            .take(2)
            .collect();
        assert_eq!(cand.len(), 2, "zone needs two free nodes");
        let w = Weights {
            double_eng: 10.0,
            ..Weights::default()
        };
        g.force_place(0, cand[0], ENG);
        assert_eq!(terms(&g, 0, &w).coop, 0.0, "one engineer is not a double threat");
        g.force_place(0, cand[1], ENG);
        let a = terms(&g, 0, &w);
        let d = terms(&g, 1, &w);
        assert!(a.coop > 0.0, "attackers see the double-engineer threat: {}", a.coop);
        assert!((a.coop + d.coop).abs() < 1e-3);
        assert_eq!(terms(&g, 0, &Weights::default()).coop, 0.0);
    }

    #[test]
    fn hanging_pieces_cost_more() {
        let b = Arc::new(Board::new(MapKind::Two));
        let mut g = Game::with_seats(b.clone(), Visibility::All, [true, false, true, false]);
        let w = Weights::default();
        // Our 军长 stands alone in the open, an enemy 排长 can reach it.
        let spot = g.b.node(2, 3, 3);
        g.force_place(0, spot, ARM);
        let before = eval(&g, 0, &w) - eval(&g, 1, &w);
        let enemy = g.b.road[spot as usize][0];
        g.force_place(2, enemy, PLT);
        let after = eval(&g, 0, &w) - eval(&g, 1, &w);
        assert!(after < before, "exposed big piece is worth less: {} vs {}", after, before);
    }
}
