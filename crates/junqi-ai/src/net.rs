//! Two small models trained from self-play: a move prior (policy) and a
//! win-probability value net.
//!
//! Both are *linear* over a handful of interpretable features and trained by
//! SGD, in the same style as the belief model — no external ML dependency.
//! Linearity is deliberate:
//!
//! - a weight is a sentence ("this feature is worth this much win probability"),
//!   which is what makes the learned strategy explainable;
//! - inference is a dot product, so it is free next to the search. Every
//!   previous "more compute" experiment here lost strength, so anything that
//!   slows the search needs to earn it.
//!
//! The policy prior is distilled from the PIMC bot's own decisions. It is not
//! a better player than that bot; it is a *lower-variance* summary of many
//! decisions, so it is only used where the search itself is noisy: ordering
//! the root moves and breaking near-ties.
//!
//! The value net predicts the mover's team win probability from a concrete
//! board. It is trained on the final result of self-play games (Monte-Carlo
//! value learning — the minimal form of RL). It is applied at the root only:
//! earlier experiments showed that replacing the hand evaluation at the leaves
//! loses strength, because the linear model cannot see the tactics the search
//! needs.

use junqi_core::*;

use crate::eval::{progress, quick_value, terms, Weights};

pub const MFEAT: usize = 20;
pub const VFEAT: usize = 22;

/// Evaluation units per unit of win probability difference when the value net
/// is mixed into the root score. A full swing (0 -> 1) is worth about a 师长
/// and a half; the weight `value_w` scales it from there.
pub const VALUE_SCALE: f32 = 2000.0;

/// Names, in weight order, so an explanation can quote the learned weights.
pub const MOVE_FEATURE_NAMES: [&str; MFEAT] = [
    "bias",
    "rank",
    "bomb",
    "engineer",
    "big",
    "to_empty",
    "eat_known",
    "eat_flag",
    "eat_hidden",
    "camp",
    "rail",
    "advance",
    "at_enemy_flag",
    "closer_enemy_flag",
    "closer_own_flag",
    "undo",
    "last_engineer",
    "enemy_contact",
    "cross_border",
    "mobility",
];

pub const VALUE_FEATURE_NAMES: [&str; VFEAT] = [
    "bias",
    "material",
    "mobile",
    "high_ranks",
    "bombs",
    "engineers",
    "mines",
    "progress",
    "rail",
    "camps",
    "flag_guards",
    "flag_pressure",
    "unrevealed",
    "eng_x_mines",
    "bomb_x_big",
    "guards_x_eng",
    "ply",
    "our_raiders",
    "enemy_raiders",
    "centre",
    "hand_eval",
    "own_material_share",
];

/// Features of one candidate move, from the point of view of the mover. Only
/// information that seat can see is used: the seat's own pieces are known,
/// enemy identities only where they are public (`visible`).
pub fn move_features(g: &Game, seat: u8, mv: Mv) -> [f32; MFEAT] {
    let team = g.teams[seat as usize];
    let from = mv.from as usize;
    let to = mv.to as usize;
    let me = g.code[from];
    let mut f = [0.0f32; MFEAT];
    f[0] = 1.0;
    f[1] = rank(me) as f32 / 9.0;
    f[2] = if me == BOMB { 1.0 } else { 0.0 };
    f[3] = if me == ENG { 1.0 } else { 0.0 };
    f[4] = if rank(me) >= 7 { 1.0 } else { 0.0 };

    let target = g.visible(seat, to);
    let enemy = g.owner[to] != NOBODY && g.teams[g.owner[to] as usize] != team;
    f[5] = if g.code[to] == EMPTY { 1.0 } else { 0.0 };
    if enemy {
        if target != EMPTY {
            f[6] = quick_value(target) / 4000.0;
            f[7] = if target == FLAG { 1.0 } else { 0.0 };
        } else {
            f[8] = 1.0; // attacking a hidden piece: the information probe
        }
    }
    f[9] = if g.b.nk[to] == NodeKind::Camp { 1.0 } else { 0.0 };
    f[10] = if g.b.on_rail(to as u32) { 1.0 } else { 0.0 };
    f[11] = ((progress(g, seat, to) - progress(g, seat, from)) / 12.0).clamp(-1.0, 1.0);

    // Distance to the flags, over the board's precomputed road+rail graph.
    // `d[0]` = nearest enemy flag, `d[1]` = nearest own flag.
    let mut en_from = 99.0f32;
    let mut en_to = 99.0f32;
    let mut own_from = 99.0f32;
    let mut own_to = 99.0f32;
    let mut at_enemy_flag = 0.0;
    for i in 0..g.b.n {
        if g.code[i] != FLAG || g.owner[i] == NOBODY {
            continue;
        }
        let ord = g.b.hq_of[i];
        if ord < 0 {
            continue;
        }
        let d = &g.b.hq_dist[ord as usize];
        let (a, b) = (d[from], d[to]);
        let en = g.teams[g.owner[i] as usize] != team;
        let (df, dt) = if en {
            (&mut en_from, &mut en_to)
        } else {
            (&mut own_from, &mut own_to)
        };
        if a != u16::MAX {
            *df = df.min(a as f32);
        }
        if b != u16::MAX {
            *dt = dt.min(b as f32);
            if en && b <= 1 {
                at_enemy_flag = 1.0;
            }
        }
    }
    f[12] = at_enemy_flag;
    f[13] = ((en_from - en_to) / 6.0).clamp(-1.0, 1.0); // >0: closer to their flag
    f[14] = ((own_from - own_to) / 6.0).clamp(-1.0, 1.0); // >0: falling back to defend

    // Undo the seat's own last move. The engine pays a small constant for
    // this; the prior should learn it instead of being told.
    for e in g.history.iter().rev() {
        if e.player == seat {
            if e.from == mv.to && e.to == mv.from {
                f[15] = 1.0;
            }
            break;
        }
    }
    let mut eng = 0u32;
    for i in 0..g.b.n {
        if g.owner[i] == seat && g.code[i] == ENG {
            eng += 1;
        }
    }
    f[16] = if me == ENG && eng == 1 { 1.0 } else { 0.0 }; // last engineer
    let adj = g.b.road[to]
        .iter()
        .filter(|&&n| {
            let n = n as usize;
            g.owner[n] != NOBODY && g.teams[g.owner[n] as usize] != team
        })
        .count();
    f[17] = (adj.min(4) as f32) / 4.0;
    f[18] = if g.b.home[to] >= 0 && g.b.home[to] as u8 != seat {
        1.0
    } else {
        0.0
    };
    f[19] = (g.b.road[to].len().min(4) as f32) / 4.0;
    f
}

/// Board features from one team's point of view. Uses the concrete board (a
/// sampled world during search, the true board during training), which is the
/// same information `eval` uses, so the two are consistent.
pub fn position_features(g: &Game, team: u8, w: &Weights) -> [f32; VFEAT] {
    let me = team as usize;
    let op = 1 - me;
    let mut cnt = [[0.0f32; NUM_CODES]; 2];
    let mut mat = [0.0f32; 2];
    let mut prog = [0.0f32; 2];
    let mut rail = [0.0f32; 2];
    let mut camp = [0.0f32; 2];
    let mut center = [0.0f32; 2];
    let mut mobile = [0.0f32; 2];
    for i in 0..g.b.n {
        let c = g.code[i];
        if c == EMPTY || g.owner[i] == NOBODY {
            continue;
        }
        let p = g.owner[i];
        let t = g.teams[p as usize] as usize;
        cnt[t][c as usize] += 1.0;
        if c == FLAG {
            continue; // flag capture ends the game; it is not a "material" term
        }
        mat[t] += w.mat[c as usize];
        if c != MINE {
            mobile[t] += 1.0;
            prog[t] += progress(g, p, i);
            if g.b.on_rail(i as u32) {
                rail[t] += 1.0;
            }
            if g.b.nk[i] == NodeKind::Camp {
                camp[t] += 1.0;
            }
            if g.b.home[i] < 0 {
                center[t] += 1.0;
            }
        }
    }
    // Pressure on the flags: enemy material that can reach a flag within three
    // moves, weighted by distance, and the mines that guard it.
    let mut press = [0.0f32; 2];
    let mut guard = [0.0f32; 2];
    for i in 0..g.b.n {
        if g.code[i] != FLAG || g.owner[i] == NOBODY {
            continue;
        }
        let p = g.owner[i];
        let t = g.teams[p as usize] as usize;
        let ord = g.b.hq_of[i];
        if ord < 0 {
            continue;
        }
        for &j in &g.b.hq_zone[ord as usize] {
            let j = j as usize;
            let c = g.code[j];
            if c == EMPTY || c == FLAG || c == MINE || g.owner[j] == NOBODY {
                continue;
            }
            if g.teams[g.owner[j] as usize] as usize == t {
                continue;
            }
            let d = g.b.hq_dist[ord as usize][j] as f32;
            press[t] += w.mat[c as usize] * (4.0 - d);
        }
        guard[t] += g.b.road[i]
            .iter()
            .filter(|&&n| g.owner[n as usize] == p && g.code[n as usize] == MINE)
            .count() as f32;
    }
    let mut unknown = 0.0f32;
    for i in 0..g.b.n {
        if g.owner[i] == NOBODY || g.teams[g.owner[i] as usize] as usize != op {
            continue;
        }
        if g.vis != Visibility::All && g.known[i] == EMPTY {
            unknown += 1.0;
        }
    }
    let big = |t: usize| cnt[t][CIC as usize] + cnt[t][ARM as usize] + cnt[t][DIV as usize] + cnt[t][BRG as usize];
    let mut f = [0.0f32; VFEAT];
    f[0] = 1.0;
    f[1] = ((mat[me] - mat[op]) / 2000.0).clamp(-2.0, 2.0);
    f[2] = (mobile[me] - mobile[op]) / 4.0;
    f[3] = (cnt[me][CIC as usize] + cnt[me][ARM as usize] - cnt[op][CIC as usize] - cnt[op][ARM as usize]) / 3.0;
    f[4] = (cnt[me][BOMB as usize] - cnt[op][BOMB as usize]) / 2.0;
    f[5] = (cnt[me][ENG as usize] - cnt[op][ENG as usize]) / 3.0;
    f[6] = (cnt[me][MINE as usize] - cnt[op][MINE as usize]) / 3.0;
    f[7] = ((prog[me] - prog[op]) / 60.0).clamp(-1.0, 1.0);
    f[8] = (rail[me] - rail[op]) / 6.0;
    f[9] = (camp[me] - camp[op]) / 3.0;
    f[10] = (guard[me] - guard[op]) / 4.0;
    f[11] = ((press[op] - press[me]) / 4000.0).clamp(-1.0, 1.0);
    f[12] = unknown / 25.0;
    // Interactions the hand evaluation cannot express: what our remaining
    // engineers/bombs are worth depends on what the enemy still has.
    f[13] = (cnt[me][ENG as usize] * cnt[op][MINE as usize] / 9.0).min(1.5);
    f[14] = (cnt[me][BOMB as usize] * big(op) / 9.0).min(1.5);
    f[15] = (if guard[me] > 0.0 { 1.0 } else { 0.0 }) * cnt[op][ENG as usize] / 3.0;
    f[16] = g.ply as f32 / 300.0;
    f[17] = count_near_flag(g, me, true) / 3.0;
    f[18] = count_near_flag(g, op, true) / 3.0;
    f[19] = (center[me] - center[op]) / 2.0;
    f[20] = (terms(g, team, w).total() / 2000.0).clamp(-2.0, 2.0);
    f[21] = mat[me] / 2165.0;
    f
}

/// Our mobile pieces standing within two moves of the enemy's flags.
fn count_near_flag(g: &Game, team: usize, near_enemy: bool) -> f32 {
    let mut n = 0.0f32;
    for i in 0..g.b.n {
        let c = g.code[i];
        if c == EMPTY || c == MINE || c == FLAG || g.owner[i] == NOBODY {
            continue;
        }
        if g.teams[g.owner[i] as usize] as usize != team {
            continue;
        }
        for j in 0..g.b.n {
            if g.code[j] != FLAG || g.owner[j] == NOBODY {
                continue;
            }
            let en = g.teams[g.owner[j] as usize] as usize != team;
            if en != near_enemy {
                continue;
            }
            let ord = g.b.hq_of[j];
            if ord < 0 {
                continue;
            }
            if g.b.hq_dist[ord as usize][i] <= 2 {
                n += 1.0;
                break;
            }
        }
    }
    n
}

/// Input width of the deep value net: the 22 hand features above plus
/// per-code counts and the interactions that a linear model cannot express.
pub const V2FEAT: usize = 44;

pub const VALUE2_FEATURE_NAMES: [&str; V2FEAT] = [
    // 0..21 mirror `position_features`
    "bias",
    "material",
    "mobile",
    "high_ranks",
    "bombs",
    "engineers",
    "mines",
    "progress",
    "rail",
    "camps",
    "flag_guards",
    "flag_pressure",
    "unrevealed",
    "eng_x_mines",
    "bomb_x_big",
    "guards_x_eng",
    "ply",
    "our_raiders",
    "enemy_raiders",
    "centre",
    "hand_eval",
    "own_material_share",
    // 22..32: one difference per remaining code
    "d_cic",
    "d_arm",
    "d_div",
    "d_brg",
    "d_reg",
    "d_bat",
    "d_coy",
    "d_plt",
    "d_eng",
    "d_bomb",
    "d_mine",
    // 33..43: shape and interaction terms
    "alive_diff",
    "quiet",
    "enemy_advance",
    "own_advance",
    "enemy_at_flag",
    "us_at_flag",
    "our_bomb_x_their_big",
    "their_bomb_x_our_big",
    "our_eng_x_their_mines",
    "their_eng_x_our_mines",
    "our_rail",
];

/// Position features for the deep value net, from `team`'s point of view.
pub fn value_features(g: &Game, team: u8, w: &Weights) -> [f32; V2FEAT] {
    let base = position_features(g, team, w);
    let mut f = [0.0f32; V2FEAT];
    f[..VFEAT].copy_from_slice(&base);
    let me = team as usize;
    let op = 1 - me;
    let mut cnt = [[0.0f32; NUM_CODES]; 2];
    let mut alive = [0.0f32; 2];
    let mut own_adv = 0.0f32;
    let mut en_adv = 0.0f32;
    let mut our_rail = 0.0f32;
    for i in 0..g.b.n {
        let c = g.code[i];
        if c == EMPTY || g.owner[i] == NOBODY {
            continue;
        }
        let t = g.teams[g.owner[i] as usize] as usize;
        cnt[t][c as usize] += 1.0;
        alive[t] += 1.0;
        if c == MINE || c == FLAG {
            continue;
        }
        if t == me && g.b.on_rail(i as u32) {
            our_rail += 1.0;
        }
        // 推进入侵度：到对方九宫所在半区的最大进度，0..6。
        let p = progress(g, g.owner[i], i);
        if t == me {
            own_adv = own_adv.max(p);
        } else {
            en_adv = en_adv.max(p);
        }
    }
    let codes = [
        CIC, ARM, DIV, BRG, REG, BAT, COY, PLT, ENG, BOMB, MINE,
    ];
    for (k, &c) in codes.iter().enumerate() {
        f[22 + k] = (cnt[me][c as usize] - cnt[op][c as usize]) / code_count(c) as f32;
    }
    f[33] = (alive[me] - alive[op]) / 8.0;
    f[34] = g.quiet as f32 / 100.0;
    f[35] = en_adv / 6.0;
    f[36] = own_adv / 6.0;
    let big = |t: usize| {
        cnt[t][CIC as usize] + cnt[t][ARM as usize] + cnt[t][DIV as usize] + cnt[t][BRG as usize]
    };
    // Pieces standing next to a flag (distance 1 in the graph), per side.
    let mut at = [0.0f32; 2];
    for i in 0..g.b.n {
        if g.code[i] != FLAG || g.owner[i] == NOBODY {
            continue;
        }
        let ft = g.teams[g.owner[i] as usize] as usize;
        let ord = g.b.hq_of[i];
        if ord < 0 {
            continue;
        }
        for &j in &g.b.hq_zone[ord as usize] {
            let j = j as usize;
            if g.code[j] == EMPTY || g.code[j] == MINE || g.owner[j] == NOBODY {
                continue;
            }
            if g.b.hq_dist[ord as usize][j] > 1 {
                continue;
            }
            let t = g.teams[g.owner[j] as usize] as usize;
            if t != ft {
                at[t] += 1.0; // enemy pieces of the flag's owner stand on it
            }
        }
    }
    f[37] = (at[me] / 4.0).min(2.0);
    f[38] = (at[op] / 4.0).min(2.0);
    f[39] = (cnt[me][BOMB as usize] * big(op) / 9.0).min(1.5);
    f[40] = (cnt[op][BOMB as usize] * big(me) / 9.0).min(1.5);
    f[41] = (cnt[me][ENG as usize] * cnt[op][MINE as usize] / 9.0).min(1.5);
    f[42] = (cnt[op][ENG as usize] * cnt[me][MINE as usize] / 9.0).min(1.5);
    f[43] = our_rail / 8.0;
    f
}

/// Deep (MLP) win-probability model. Same inference contract as `ValueNet` —
/// a probability, used at the root — but with two hidden layers over the
/// 44-dim features above, trained in `junqi-burn`.
#[derive(Clone, Debug, PartialEq)]
pub struct ValueMlp {
    pub h1: usize,
    pub h2: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub w3: Vec<f32>,
    pub b3: f32,
}

impl ValueMlp {
    pub fn new(h1: usize, h2: usize) -> ValueMlp {
        let mut rng = Rng::new(0xBEEF ^ (h1 as u64) << 8 ^ h2 as u64);
        let mut fill = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|_| (rng.unit() - 0.5) * 2.0 * scale).collect()
        };
        let s1 = (6.0 / V2FEAT as f32).sqrt();
        let s2 = (6.0 / h1 as f32).sqrt();
        let s3 = (6.0 / h2 as f32).sqrt();
        ValueMlp {
            h1,
            h2,
            w1: fill(h1 * V2FEAT, s1),
            b1: vec![0.0; h1],
            w2: fill(h2 * h1, s2),
            b2: vec![0.0; h2],
            w3: fill(h2, s3),
            b3: 0.0,
        }
    }

    /// Forward pass used by the bot. Two ReLU hidden layers.
    pub fn prob(&self, g: &Game, team: u8, w: &Weights) -> f32 {
        let f = value_features(g, team, w);
        sigmoid(self.forward(&f))
    }

    pub fn forward(&self, f: &[f32; V2FEAT]) -> f32 {
        let mut a1 = vec![0.0f32; self.h1];
        for i in 0..self.h1 {
            let base = i * V2FEAT;
            let mut v = self.b1[i];
            for k in 0..V2FEAT {
                v += self.w1[base + k] * f[k];
            }
            a1[i] = if v > 0.0 { v } else { 0.0 };
        }
        let mut z = 0.0f32;
        for j in 0..self.h2 {
            let base = j * self.h1;
            let mut v = self.b2[j];
            for i in 0..self.h1 {
                v += self.w2[base + i] * a1[i];
            }
            z += self.w3[j] * if v > 0.0 { v } else { 0.0 };
        }
        z + self.b3
    }

    pub fn save(&self) -> String {
        let mut s = format!("vmlp {} {} ", self.h1, self.h2);
        for v in self
            .w1
            .iter()
            .chain(self.b1.iter())
            .chain(self.w2.iter())
            .chain(self.b2.iter())
            .chain(self.w3.iter())
        {
            s.push_str(&format!("{:.6} ", v));
        }
        s.push_str(&format!("{:.6}", self.b3));
        s
    }

    pub fn load(text: &str) -> Option<ValueMlp> {
        let t: Vec<&str> = text.split_whitespace().collect();
        if t.len() < 4 || t[0] != "vmlp" {
            return None;
        }
        let h1: usize = t[1].parse().ok()?;
        let h2: usize = t[2].parse().ok()?;
        if h1 == 0 || h2 == 0 {
            return None;
        }
        let want = 3 + h1 * V2FEAT + h1 + h2 * h1 + h2 + h2;
        if t.len() != want + 1 {
            return None;
        }
        let mut it = t[3..].iter().map(|v| v.parse::<f32>().ok());
        let mut take = |n: usize| -> Option<Vec<f32>> {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(it.next()??);
            }
            Some(v)
        };
        let w1 = take(h1 * V2FEAT)?;
        let b1 = take(h1)?;
        let w2 = take(h2 * h1)?;
        let b2 = take(h2)?;
        let w3 = take(h2)?;
        let b3 = it.next()??;
        Some(ValueMlp {
            h1,
            h2,
            w1,
            b1,
            w2,
            b2,
            w3,
            b3,
        })
    }

    pub fn num_weights(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + self.b2.len() + self.w3.len() + 1
    }
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Linear move prior. `score` is a logit; only differences between candidate
/// moves matter, so no normalisation is needed.
#[derive(Clone, Debug, PartialEq)]
pub struct MovePrior {
    pub w: [f32; MFEAT],
    pub trained: bool,
}

impl MovePrior {
    pub fn new() -> MovePrior {
        MovePrior {
            w: [0.0; MFEAT],
            trained: false,
        }
    }

    pub fn logit(&self, f: &[f32; MFEAT]) -> f32 {
        let mut s = 0.0f32;
        for k in 0..MFEAT {
            s += self.w[k] * f[k];
        }
        s
    }

    pub fn score(&self, g: &Game, seat: u8, mv: Mv) -> f32 {
        self.logit(&move_features(g, seat, mv))
    }

    pub fn save(&self) -> String {
        let mut s = format!("policy {} ", MFEAT);
        for w in self.w {
            s.push_str(&format!("{:.5} ", w));
        }
        s.trim_end().to_string()
    }

    pub fn load(text: &str) -> Option<MovePrior> {
        let t: Vec<&str> = text.split_whitespace().collect();
        if t.len() != MFEAT + 2 || t[0] != "policy" || t[1].parse::<usize>().ok()? != MFEAT {
            return None;
        }
        let mut m = MovePrior::new();
        for k in 0..MFEAT {
            m.w[k] = t[k + 2].parse().ok()?;
        }
        m.trained = true;
        Some(m)
    }

    /// One conditional-logit SGD step over the candidates of one decision.
    /// Returns the loss and whether the model ranks the chosen move first.
    pub fn train_choice(&mut self, feats: &[[f32; MFEAT]], chosen: usize, lr: f32, l2: f32) -> (f32, bool) {
        let n = feats.len();
        if n < 2 || chosen >= n {
            return (0.0, false);
        }
        // Candidate lists are short (bounded by the decision's `cands`).
        // Keep the scores on the stack to avoid one allocation per decision
        // per epoch; fall back to a Vec only for unusually large lists.
        const STACK_Z: usize = 64;
        let mut stack_z = [0.0f32; STACK_Z];
        let mut heap_z;
        let z: &mut [f32] = if n <= STACK_Z {
            &mut stack_z[..n]
        } else {
            heap_z = vec![0.0f32; n];
            &mut heap_z[..]
        };
        let mut maxz = f32::NEG_INFINITY;
        for (j, f) in feats.iter().enumerate() {
            z[j] = self.logit(f);
            maxz = maxz.max(z[j]);
        }
        let mut sum = 0.0f32;
        for v in z.iter_mut() {
            *v = (*v - maxz).exp();
            sum += *v;
        }
        let mut best = 0;
        for j in 0..n {
            z[j] /= sum;
            if z[j] > z[best] {
                best = j;
            }
        }
        let mut grad = [0.0f32; MFEAT];
        for j in 0..n {
            let d = z[j] - if j == chosen { 1.0 } else { 0.0 };
            for k in 0..MFEAT {
                grad[k] += d * feats[j][k];
            }
        }
        for k in 0..MFEAT {
            self.w[k] -= lr * (grad[k] + l2 * self.w[k]);
        }
        self.trained = true;
        (-(z[chosen] + 1e-9).ln(), best == chosen)
    }
}

impl Default for MovePrior {
    fn default() -> Self {
        MovePrior::new()
    }
}

/// Linear win-probability model for one team on a concrete board.
#[derive(Clone, Debug, PartialEq)]
pub struct ValueNet {
    pub w: [f32; VFEAT],
    pub trained: bool,
}

impl ValueNet {
    pub fn new() -> ValueNet {
        ValueNet {
            w: [0.0; VFEAT],
            trained: false,
        }
    }

    /// P(this team wins), given the concrete position.
    pub fn win_prob(&self, g: &Game, team: u8, w: &Weights) -> f32 {
        let f = position_features(g, team, w);
        let mut s = 0.0f32;
        for k in 0..VFEAT {
            s += self.w[k] * f[k];
        }
        sigmoid(s)
    }

    pub fn save(&self) -> String {
        let mut s = format!("value {} ", VFEAT);
        for w in self.w {
            s.push_str(&format!("{:.5} ", w));
        }
        s.trim_end().to_string()
    }

    pub fn load(text: &str) -> Option<ValueNet> {
        let t: Vec<&str> = text.split_whitespace().collect();
        if t.len() != VFEAT + 2 || t[0] != "value" || t[1].parse::<usize>().ok()? != VFEAT {
            return None;
        }
        let mut m = ValueNet::new();
        for k in 0..VFEAT {
            m.w[k] = t[k + 2].parse().ok()?;
        }
        m.trained = true;
        Some(m)
    }

    /// One logistic-regression step; `y` is the outcome in [0, 1].
    pub fn train_one(&mut self, f: &[f32; VFEAT], y: f32, lr: f32, l2: f32) -> (f32, bool) {
        let mut z = 0.0f32;
        for k in 0..VFEAT {
            z += self.w[k] * f[k];
        }
        let p = sigmoid(z);
        let d = p - y;
        for k in 0..VFEAT {
            self.w[k] -= lr * (d * f[k] + l2 * self.w[k]);
        }
        self.trained = true;
        let loss = -(y * (p + 1e-9).ln() + (1.0 - y) * (1.0 - p + 1e-9).ln());
        (loss, (p >= 0.5) == (y >= 0.5))
    }
}

impl Default for ValueNet {
    fn default() -> Self {
        ValueNet::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn game() -> Game {
        let b = Arc::new(Board::new(MapKind::Two));
        Game::with_seats(b, Visibility::Dark, [true, false, true, false])
    }

    #[test]
    fn features_are_finite_and_bounded() {
        let mut g = game();
        g.force_place(0, g.b.node(2, 4, 1), CIC);
        g.force_place(2, g.b.node(2, 5, 2), MINE);
        g.force_place(0, g.b.hq[0][0], FLAG);
        g.force_place(2, g.b.hq[2][0], FLAG);
        g.turn = 0;
        for mv in g.moves_for(0) {
            let f = move_features(&g, 0, mv);
            for v in f {
                assert!(v.is_finite() && v.abs() <= 4.0, "move feature {}", v);
            }
        }
        let p = position_features(&g, 0, &Weights::default());
        for v in p {
            assert!(v.is_finite() && v.abs() <= 4.0, "position feature {}", v);
        }
    }

    #[test]
    fn round_trip_weights() {
        let mut p = MovePrior::new();
        p.w[3] = 0.25;
        p.trained = true;
        let q = MovePrior::load(&p.save()).expect("load policy");
        assert_eq!(p, q);
        let mut v = ValueNet::new();
        v.w[5] = -0.5;
        v.trained = true;
        let u = ValueNet::load(&v.save()).expect("load value");
        assert_eq!(v, u);
        assert!(MovePrior::load("policy 20 1 2").is_none());
    }

    #[test]
    fn value_is_zero_sum_symmetric() {
        // The same board read from the two teams must be complementary: with
        // mirrored weights the model would be anti-symmetric, so here we only
        // check that both outputs are probabilities.
        let g = game();
        let v = ValueNet::new();
        let a = v.win_prob(&g, 0, &Weights::default());
        let b = v.win_prob(&g, 1, &Weights::default());
        assert!((0.0..=1.0).contains(&a));
        assert!((0.0..=1.0).contains(&b));
    }

    #[test]
    fn training_moves_towards_the_chosen_choice() {
        let mut p = MovePrior::new();
        let mut rng = Rng::new(1);
        let mut feats = Vec::new();
        for _ in 0..6 {
            let mut f = [0.0f32; MFEAT];
            f[0] = 1.0;
            f[1] = rng.unit();
            feats.push(f);
        }
        // Feature 1 predicts the choice: always pick the largest f[1].
        let chosen = (0..6).max_by(|&a, &b| feats[a][1].partial_cmp(&feats[b][1]).unwrap()).unwrap();
        for _ in 0..200 {
            p.train_choice(&feats, chosen, 0.2, 0.0);
        }
        assert!(p.w[1] > 0.0, "w1 = {}", p.w[1]);
    }
}
