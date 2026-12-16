//! Learned beliefs about hidden enemy pieces.
//!
//! Human experts read a hidden piece from *how it behaved*: a piece that
//! turned on the railway must be an engineer; one that charged to the front
//! early is often a big piece or a bomb; one that never left the back rows is
//! likely a mine. This module learns that mapping from self-play instead of
//! hand-coding every rule.
//!
//! No external ML library: a small linear or one-hidden-layer softmax model
//! (leaky ReLU) trained by SGD. Training data comes from self-play where the
//! engine knows the true identity of every piece; features are built only from
//! public signals (position, movement, fight results) — never from a hidden
//! code. The trained weights bias the sampling prior in `determinize`.

use junqi_core::*;

use crate::eval::progress;

/// Number of features fed to the belief model.
pub const NFEAT: usize = 48;
/// Maximum hidden width accepted by the MLP models.
pub const MAX_HIDDEN: usize = 512;

fn manhattan(g: &Game, a: u32, b: u32) -> f32 {
    let (ax, ay) = (g.b.x[a as usize] as i32, g.b.y[a as usize] as i32);
    let (bx, by) = (g.b.x[b as usize] as i32, g.b.y[b as usize] as i32);
    ((ax - bx).abs() + (ay - by).abs()) as f32
}

/// Distance along a straight railway line if both points share one, else
/// Manhattan distance.
fn hop_len(g: &Game, from: u32, to: u32) -> f32 {
    let mut best = manhattan(g, from, to);
    for &(la, pa) in &g.b.lines_of[from as usize] {
        for &(lb, pb) in &g.b.lines_of[to as usize] {
            if la == lb {
                let d = (pa as i32 - pb as i32).abs() as f32;
                if d > best {
                    best = d;
                }
            }
        }
    }
    best
}

fn local_col(b: &Board, node: u32) -> usize {
    let h = b.home[node as usize];
    if h < 0 {
        0
    } else {
        (((node as i32 - b.camp_base[h as usize]) % 5) + 1) as usize
    }
}

/// Publicly observable features of one piece from its owner's point of view.
///
/// The move log is replayed as a *trail*: the old version only looked at
/// moves out of the current square, so a piece that zig-zagged earlier looked
/// as if it had never moved. The trail gives total moves, start square,
/// retreats, visited rows/camps, long railway hops and fights survived, which
/// is what human readers use to guess a hidden rank.
pub fn features(g: &Game, owner: u8, node: u32) -> [f32; NFEAT] {
    // Find where this piece started by walking its arrivals backwards. Only
    // the public move log is used (positions, turn order and fight outcome).
    let mut start = node;
    let mut limit = g.history.len();
    loop {
        let mut prev = None;
        for idx in (0..limit).rev() {
            let h = &g.history[idx];
            if h.player == owner
                && h.to == start
                && h.from != start
                && matches!(h.fight, Fight::Moved | Fight::AttackerWins)
            {
                prev = Some((h.from, idx));
                break;
            }
        }
        match prev {
            Some((from, idx)) => {
                start = from;
                limit = idx;
            }
            None => break,
        }
    }

    // Replay the log forward, following the piece from `start` to `node`.
    let mut pos = start;
    let mut moves = 0u32;
    let mut wins = 0u32;
    let mut survived = 0u32;
    let mut turned = false;
    let mut first_ply = 0u32;
    let mut last_ply = 0u32;
    let mut recent = 0u32;
    let mut max_prog = progress(g, owner, start as usize);
    let mut visited_rows = 0u8;
    visited_rows |= 1 << g.b.local_row(start);
    let mut visited_center = g.b.home[start as usize] < 0;
    let mut visited_camps = if g.b.nk[start as usize] == NodeKind::Camp {
        1u32
    } else {
        0
    };
    let mut retreated = false;
    let mut last_dist = 0.0f32;
    let mut max_dist = 0.0f32;
    let mut last_delta = 0.0f32;
    let mut dir_changes = 0u32;
    let mut last_vec: Option<(i32, i32)> = None;
    // Extra trail statistics for the 48-feature model.
    let mut rail_moves = 0u32;
    let mut max_hop = 0.0f32;
    let mut enemy_land_moves = 0u32;
    let mut backtracks = 0u32;
    let mut center_moves = 0u32;
    let mut camp_moves = 0u32;
    let mut fought = false;
    let mut last_fight_ply = 0u32;
    let mut last_was_capture = false;
    for (idx, h) in g.history.iter().enumerate() {
        if h.player == owner && h.from == pos && h.from != h.to {
            match h.fight {
                Fight::Moved | Fight::AttackerWins => {
                    let ply = (idx + 1) as u32;
                    moves += 1;
                    if moves == 1 {
                        first_ply = ply;
                    }
                    last_ply = ply;
                    if idx + 8 >= g.history.len() {
                        recent += 1;
                    }
                    if h.fight == Fight::AttackerWins {
                        wins += 1;
                        fought = true;
                        last_fight_ply = ply;
                    }
                    last_was_capture = h.fight == Fight::AttackerWins;
                    if g.b.is_engineer_only_move(h.from, h.to) {
                        turned = true;
                    }
                    if g.b.on_rail(h.from) || g.b.on_rail(h.to) {
                        rail_moves += 1;
                    }
                    let hop = hop_len(g, h.from, h.to);
                    if hop > max_hop {
                        max_hop = hop;
                    }
                    let pr_from = progress(g, owner, h.from as usize);
                    let pr_to = progress(g, owner, h.to as usize);
                    let delta = pr_to - pr_from;
                    if delta < -0.01 {
                        retreated = true;
                        backtracks += 1;
                    }
                    last_delta = delta;
                    if pr_to > max_prog {
                        max_prog = pr_to;
                    }
                    let to_home = g.b.home[h.to as usize];
                    if to_home >= 0 && g.teams[to_home as usize] != g.teams[owner as usize] {
                        enemy_land_moves += 1;
                    }
                    let rr = g.b.local_row(h.to);
                    visited_rows |= 1 << rr;
                    if to_home < 0 {
                        visited_center = true;
                        center_moves += 1;
                    }
                    if g.b.nk[h.to as usize] == NodeKind::Camp {
                        visited_camps += 1;
                        camp_moves += 1;
                    }
                    let d = manhattan(g, h.from, h.to);
                    last_dist = d;
                    if d > max_dist {
                        max_dist = d;
                    }
                    let vec = (
                        g.b.x[h.to as usize] as i32 - g.b.x[h.from as usize] as i32,
                        g.b.y[h.to as usize] as i32 - g.b.y[h.from as usize] as i32,
                    );
                    if let Some(v) = last_vec {
                        if v != vec {
                            dir_changes += 1;
                        }
                    }
                    last_vec = Some(vec);
                    pos = h.to;
                }
                // The tracked piece cannot die and still be on the board;
                // ignore contradictory events instead of corrupting stats.
                _ => break,
            }
        } else if h.player != owner
            && h.to == pos
            && h.def_owner == owner
            && g.teams[h.player as usize] != g.teams[owner as usize]
        {
            if h.fight == Fight::DefenderWins {
                survived += 1;
                fought = true;
                last_fight_ply = (idx + 1) as u32;
            } else if matches!(h.fight, Fight::BothDie | Fight::AttackerWins) {
                break;
            }
        }
    }
    let i = node as usize;
    let row = g.b.local_row(node) as f32; // 1 = own front .. 6 = own back, 0 = centre
    let start_row = g.b.local_row(start) as f32;
    let mut f = [0.0f32; NFEAT];
    f[0] = 1.0;
    f[1] = row / 6.0;
    f[2] = if g.b.on_rail(node) { 1.0 } else { 0.0 };
    f[3] = if g.b.nk[i] == NodeKind::Camp { 1.0 } else { 0.0 };
    f[4] = (moves.min(8) as f32) / 8.0;
    f[5] = if moves > 0 { 1.0 } else { 0.0 };
    f[6] = (wins.min(4) as f32) / 4.0;
    f[7] = (survived.min(4) as f32) / 4.0;
    f[8] = if turned { 1.0 } else { 0.0 };
    f[9] = (progress(g, owner, i) / 12.0).clamp(0.0, 1.0);
    f[10] = if g.b.home[i] < 0 { 1.0 } else { 0.0 };
    f[11] = if g.history.last().map(|h| h.to == node && h.player == owner).unwrap_or(false) {
        1.0
    } else {
        0.0
    };
    f[12] = if moves > 0 {
        last_ply as f32 / g.ply.max(1) as f32
    } else {
        0.0
    };
    f[13] = if g.b.nk[i] == NodeKind::Hq { 1.0 } else { 0.0 };
    f[14] = if row > 0.0 && row <= 1.5 { 1.0 } else { 0.0 };
    f[15] = if row >= 5.0 { 1.0 } else { 0.0 };
    f[16] = start_row / 6.0;
    f[17] = if start_row >= 5.0 { 1.0 } else { 0.0 };
    f[18] = if retreated { 1.0 } else { 0.0 };
    f[19] = (max_prog / 12.0).clamp(0.0, 1.0);
    f[20] = (visited_rows.count_ones() as f32) / 6.0;
    f[21] = if visited_center { 1.0 } else { 0.0 };
    f[22] = if max_prog > 6.0 { 1.0 } else { 0.0 };
    f[23] = (last_dist / 8.0).min(1.0);
    f[24] = if max_dist > 2.0 { 1.0 } else { 0.0 };
    f[25] = (dir_changes.min(4) as f32) / 4.0;
    f[26] = (recent.min(4) as f32) / 4.0;
    f[27] = if moves > 0 {
        first_ply as f32 / g.ply.max(1) as f32
    } else {
        0.0
    };
    f[28] = (visited_camps.min(4) as f32) / 4.0;
    f[29] = (last_delta / 12.0).clamp(-1.0, 1.0);
    f[30] = ((progress(g, owner, i) - progress(g, owner, start as usize)) / 12.0).clamp(-1.0, 1.0);
    f[31] = (max_dist / 12.0).min(1.0);
    // 32..47: extra public trail/geometry features.
    let cur_col = local_col(&g.b, node);
    let start_col = local_col(&g.b, start);
    let start_on_rail = g.b.on_rail(start) as u8;
    let start_hq = (g.b.nk[start as usize] == NodeKind::Hq) as u8;
    f[32] = (rail_moves.min(8) as f32) / 8.0;
    f[33] = (max_hop.min(8.0)) / 8.0;
    f[34] = (enemy_land_moves.min(4) as f32) / 4.0;
    f[35] = (backtracks.min(4) as f32) / 4.0;
    f[36] = (center_moves.min(4) as f32) / 4.0;
    f[37] = (camp_moves.min(4) as f32) / 4.0;
    f[38] = start_hq as f32;
    f[39] = start_on_rail as f32;
    f[40] = matches!(cur_col, 1 | 5) as u8 as f32;
    f[41] = matches!(start_col, 1 | 5) as u8 as f32;
    f[42] = (cur_col == 3) as u8 as f32;
    f[43] = if fought && last_fight_ply > 0 {
        (g.ply.saturating_sub(last_fight_ply)) as f32 / g.ply.max(1) as f32
    } else {
        0.0
    };
    f[44] = if fought { 1.0 } else { 0.0 };
    f[45] = if last_was_capture { 1.0 } else { 0.0 };
    f[46] = (g.ply as f32 / 100.0).min(1.0);
    f[47] = if moves > 0 {
        (manhattan(g, start, node) / (moves as f32 * 4.0)).min(1.0)
    } else {
        0.0
    };
    f
}

/// Bitmask with every real piece code allowed (bits 1..NUM_CODES).
pub const ALL_CODES_MASK: u16 = (((1u32 << NUM_CODES) - 1) & !1) as u16;

/// Public hard constraints on the code of the piece at `node`. Mirrors the
/// sampler's placement/history rules: an unmoved piece cannot be a mine or
/// flag, a mine sits only in the back two rows, an unmoved front-row piece
/// cannot be a bomb, a flag sits only in an own headquarters, and a piece
/// that made an engineer-only railway turn is an engineer. `f` must be
/// `features(g, owner, node)` for the same piece. Bit `c` is set when code
/// `c` is a legal candidate.
pub fn candidate_mask(g: &Game, f: &[f32; NFEAT], node: u32) -> u16 {
    let moved = f[5] > 0.5;
    let turned = f[8] > 0.5;
    let row = g.b.local_row(node);
    let is_hq = g.b.nk[node as usize] == NodeKind::Hq;
    let mut mask = 0u16;
    for c in 1..NUM_CODES {
        let ok = !(moved && (c == MINE as usize || c == FLAG as usize))
            && !(c == MINE as usize && row < 5)
            && !(c == BOMB as usize && !moved && row == 1)
            && !(c == FLAG as usize && !is_hq)
            && !(turned && c != ENG as usize);
        if ok {
            mask |= 1 << c;
        }
    }
    mask
}

/// Convert a candidate bitmask into the `avail` array `posterior` expects.
pub fn mask_avail(mask: u16) -> [u8; NUM_CODES] {
    let mut a = [0u8; NUM_CODES];
    for c in 1..NUM_CODES {
        a[c] = ((mask >> c) & 1) as u8;
    }
    a
}

/// Linear, one-hidden-layer, or two-hidden-layer multinomial logistic model
/// over the piece codes.
///
/// Linear (`hidden == 0`): `w[code * NFEAT + k]`.
/// One hidden layer (`hidden > 0, hidden2 == 0`): leaky-ReLU hidden layer
/// `w1[j * NFEAT + k]`, `b1[j]`, output `w2[c * hidden + j]`, `b2[c]`.
/// Two hidden layers (`hidden2 > 0`): ReLU layers `w1/b1`, `w2/b2`, then
/// output `w3[c * hidden2 + j]`, `b3[c]`.
#[derive(Clone)]
pub struct BeliefModel {
    pub w: Vec<f32>,
    pub hidden: usize,
    pub hidden2: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub w3: Vec<f32>,
    pub b3: Vec<f32>,
    pub trained: bool,
}

impl BeliefModel {
    pub fn new() -> BeliefModel {
        BeliefModel {
            w: vec![0.0; NUM_CODES * NFEAT],
            hidden: 0,
            hidden2: 0,
            w1: Vec::new(),
            b1: Vec::new(),
            w2: Vec::new(),
            b2: Vec::new(),
            w3: Vec::new(),
            b3: Vec::new(),
            trained: false,
        }
    }

    /// One hidden layer with deterministic Xavier-style random init.
    pub fn new_mlp(hidden: usize, seed: u64) -> BeliefModel {
        let h = hidden.clamp(1, MAX_HIDDEN);
        let mut rng = Rng::new(seed);
        let s1 = 0.7 / (NFEAT as f32).sqrt();
        let s2 = 0.7 / (h as f32).sqrt();
        let w1: Vec<f32> = (0..h * NFEAT).map(|_| (rng.unit() * 2.0 - 1.0) * s1).collect();
        let b1 = vec![0.0f32; h];
        let w2: Vec<f32> = (0..NUM_CODES * h).map(|_| (rng.unit() * 2.0 - 1.0) * s2).collect();
        let b2 = vec![0.0f32; NUM_CODES];
        BeliefModel {
            w: Vec::new(),
            hidden: h,
            hidden2: 0,
            w1,
            b1,
            w2,
            b2,
            w3: Vec::new(),
            b3: Vec::new(),
            trained: false,
        }
    }

    pub fn num_weights(&self) -> usize {
        if self.hidden == 0 {
            self.w.len()
        } else if self.hidden2 == 0 {
            self.w1.len() + self.b1.len() + self.w2.len() + self.b2.len()
        } else {
            self.w1.len()
                + self.b1.len()
                + self.w2.len()
                + self.b2.len()
                + self.w3.len()
                + self.b3.len()
        }
    }

    /// Logits for a feature vector, one per code (index 0 unused/empty).
    fn logits(&self, f: &[f32; NFEAT]) -> [f32; NUM_CODES] {
        let mut out = [0.0f32; NUM_CODES];
        if self.hidden == 0 {
            for c in 1..NUM_CODES {
                let base = c * NFEAT;
                let mut s = 0.0f32;
                for k in 0..NFEAT {
                    s += self.w[base + k] * f[k];
                }
                out[c] = s;
            }
            return out;
        }
        let h = self.hidden.min(MAX_HIDDEN);
        let mut act = [0.0f32; MAX_HIDDEN];
        if self.hidden2 > 0 {
            let h2 = self.hidden2.min(MAX_HIDDEN);
            for j in 0..h {
                let base = j * NFEAT;
                let mut s = self.b1[j];
                for k in 0..NFEAT {
                    s += self.w1[base + k] * f[k];
                }
                act[j] = s.max(0.0);
            }
            let mut act2 = [0.0f32; MAX_HIDDEN];
            for j in 0..h2 {
                let base = j * h;
                let mut s = self.b2[j];
                for i in 0..h {
                    s += self.w2[base + i] * act[i];
                }
                act2[j] = s.max(0.0);
            }
            for c in 1..NUM_CODES {
                let base = c * h2;
                let mut s = self.b3[c];
                for j in 0..h2 {
                    s += self.w3[base + j] * act2[j];
                }
                out[c] = s;
            }
            return out;
        }
        for j in 0..h {
            let base = j * NFEAT;
            let mut s = self.b1[j];
            for k in 0..NFEAT {
                s += self.w1[base + k] * f[k];
            }
            act[j] = if s > 0.0 { s } else { 0.01 * s };
        }
        for c in 1..NUM_CODES {
            let base = c * h;
            let mut s = self.b2[c];
            for j in 0..h {
                s += self.w2[base + j] * act[j];
            }
            out[c] = s;
        }
        out
    }

    /// Posterior probability over codes, multiplied by a base prior from the
    /// remaining piece counts. `avail[c]` is how many of code c are still
    /// unassigned; zero means impossible.
    pub fn posterior(&self, f: &[f32; NFEAT], avail: &[u8; NUM_CODES]) -> [f32; NUM_CODES] {
        let logits = self.logits(f);
        let mut out = [0.0f32; NUM_CODES];
        if !self.trained {
            for c in 1..NUM_CODES {
                out[c] = avail[c] as f32;
            }
            return out;
        }
        let mut maxl = f32::NEG_INFINITY;
        for c in 1..NUM_CODES {
            if avail[c] > 0 {
                maxl = maxl.max(logits[c]);
            }
        }
        let mut sum = 0.0f32;
        for c in 1..NUM_CODES {
            if avail[c] > 0 {
                out[c] = (logits[c] - maxl).exp();
                sum += out[c];
            }
        }
        if sum > 0.0 {
            for c in 1..NUM_CODES {
                out[c] /= sum;
            }
        }
        out
    }

    /// Conditional posterior: softmax normalised only over the codes allowed
    /// by the candidate mask. This is the deployment view of a hidden piece:
    /// hard constraints exclude the other codes before probabilities are
    /// compared.
    pub fn posterior_mask(&self, f: &[f32; NFEAT], mask: u16) -> [f32; NUM_CODES] {
        self.posterior(f, &mask_avail(mask))
    }

    /// Serialize weights as whitespace-separated floats.
    /// Linear: `1`; one hidden layer: `2 <hidden>`; two hidden layers:
    /// `3 <hidden> <hidden2>`.
    pub fn save(&self) -> String {
        let mut s = String::new();
        if self.hidden == 0 {
            s.push_str("1 ");
            for &w in &self.w {
                s.push_str(&format!("{:.5} ", w));
            }
        } else if self.hidden2 == 0 {
            s.push_str(&format!("2 {} ", self.hidden));
            for v in [&self.w1, &self.b1, &self.w2, &self.b2] {
                for &w in v.iter() {
                    s.push_str(&format!("{:.5} ", w));
                }
            }
        } else {
            s.push_str(&format!("3 {} {} ", self.hidden, self.hidden2));
            for v in [&self.w1, &self.b1, &self.w2, &self.b2, &self.w3, &self.b3] {
                for &w in v.iter() {
                    s.push_str(&format!("{:.5} ", w));
                }
            }
        }
        s.trim_end().to_string()
    }

    /// Load weights produced by `save`.
    pub fn load(text: &str) -> Option<BeliefModel> {
        let nums: Vec<f32> = text.split_whitespace().filter_map(|t| t.parse().ok()).collect();
        if nums.is_empty() {
            return None;
        }
        if nums[0] == 1.0 {
            if nums.len() != NUM_CODES * NFEAT + 1 {
                return None;
            }
            return Some(BeliefModel {
                w: nums[1..].to_vec(),
                hidden: 0,
                hidden2: 0,
                w1: Vec::new(),
                b1: Vec::new(),
                w2: Vec::new(),
                b2: Vec::new(),
                w3: Vec::new(),
                b3: Vec::new(),
                trained: true,
            });
        }
        if nums[0] == 2.0 && nums.len() >= 2 {
            let hidden = nums[1] as usize;
            if hidden == 0 || hidden > MAX_HIDDEN {
                return None;
            }
            let n1 = hidden * NFEAT;
            let n2 = NUM_CODES * hidden;
            if nums.len() != 2 + n1 + hidden + n2 + NUM_CODES {
                return None;
            }
            let mut at = 2;
            let w1 = nums[at..at + n1].to_vec();
            at += n1;
            let b1 = nums[at..at + hidden].to_vec();
            at += hidden;
            let w2 = nums[at..at + n2].to_vec();
            at += n2;
            let b2 = nums[at..at + NUM_CODES].to_vec();
            return Some(BeliefModel {
                w: Vec::new(),
                hidden,
                hidden2: 0,
                w1,
                b1,
                w2,
                b2,
                w3: Vec::new(),
                b3: Vec::new(),
                trained: true,
            });
        }
        if nums[0] == 3.0 && nums.len() >= 3 {
            let hidden = nums[1] as usize;
            let hidden2 = nums[2] as usize;
            if hidden == 0
                || hidden2 == 0
                || hidden > MAX_HIDDEN
                || hidden2 > MAX_HIDDEN
            {
                return None;
            }
            let n1 = hidden * NFEAT;
            let n2 = hidden2 * hidden;
            let n3 = NUM_CODES * hidden2;
            if nums.len() != 3 + n1 + hidden + n2 + hidden2 + n3 + NUM_CODES {
                return None;
            }
            let mut at = 3;
            let w1 = nums[at..at + n1].to_vec();
            at += n1;
            let b1 = nums[at..at + hidden].to_vec();
            at += hidden;
            let w2 = nums[at..at + n2].to_vec();
            at += n2;
            let b2 = nums[at..at + hidden2].to_vec();
            at += hidden2;
            let w3 = nums[at..at + n3].to_vec();
            at += n3;
            let b3 = nums[at..at + NUM_CODES].to_vec();
            return Some(BeliefModel {
                w: Vec::new(),
                hidden,
                hidden2,
                w1,
                b1,
                w2,
                b2,
                w3,
                b3,
                trained: true,
            });
        }
        None
    }

    /// One SGD step on a batch of labeled samples. Returns mean loss.
    /// `labels` holds the true code (1..NUM_CODES) for each sample.
    pub fn train_step(&mut self, xs: &[[f32; NFEAT]], labels: &[u8], lr: f32) -> f32 {
        let masks = vec![ALL_CODES_MASK; xs.len().min(labels.len())];
        self.train_step_masked(xs, labels, &masks, lr)
    }

    /// As `train_step`, but each sample carries a candidate-code bitmask.
    /// The softmax is over the candidates only (conditional softmax), matching
    /// deployment where public hard constraints exclude the other codes.
    pub fn train_step_masked(
        &mut self,
        xs: &[[f32; NFEAT]],
        labels: &[u8],
        masks: &[u16],
        lr: f32,
    ) -> f32 {
        if self.hidden2 > 0 {
            return self.train_step_mlp2(xs, labels, masks, lr);
        }
        if self.hidden > 0 {
            return self.train_step_mlp(xs, labels, masks, lr);
        }
        let mut loss = 0.0f32;
        let n = xs.len().min(labels.len()).max(1);
        for (i, (f, &label)) in xs.iter().zip(labels.iter()).enumerate() {
            if label == 0 || label as usize >= NUM_CODES {
                continue;
            }
            let mut mask = masks.get(i).copied().unwrap_or(ALL_CODES_MASK);
            if mask & (1 << label) == 0 {
                mask = ALL_CODES_MASK;
            }
            let logits = self.logits(f);
            let mut maxl = f32::NEG_INFINITY;
            for c in 1..NUM_CODES {
                if mask & (1 << c) != 0 {
                    maxl = maxl.max(logits[c]);
                }
            }
            let mut sum = 0.0f32;
            let mut probs = [0.0f32; NUM_CODES];
            for c in 1..NUM_CODES {
                if mask & (1 << c) != 0 {
                    probs[c] = (logits[c] - maxl).exp();
                    sum += probs[c];
                }
            }
            for c in 1..NUM_CODES {
                if mask & (1 << c) != 0 && sum > 0.0 {
                    probs[c] /= sum;
                }
            }
            loss -= (probs[label as usize] + 1e-9).ln();
            for c in 1..NUM_CODES {
                let d = probs[c] - if c == label as usize { 1.0 } else { 0.0 };
                if d == 0.0 {
                    continue;
                }
                let base = c * NFEAT;
                for k in 0..NFEAT {
                    self.w[base + k] -= lr * d * f[k] / n as f32;
                }
            }
        }
        self.trained = true;
        loss / n as f32
    }

    fn train_step_mlp(&mut self, xs: &[[f32; NFEAT]], labels: &[u8], masks: &[u16], lr: f32) -> f32 {
        let mut loss = 0.0f32;
        let n = xs.len().min(labels.len()).max(1);
        let scale = lr / n as f32;
        let h = self.hidden.min(MAX_HIDDEN);
        let mut pre = [0.0f32; MAX_HIDDEN];
        let mut act = [0.0f32; MAX_HIDDEN];
        let mut dh = [0.0f32; MAX_HIDDEN];
        for (i, (f, &label)) in xs.iter().zip(labels.iter()).enumerate() {
            if label == 0 || label as usize >= NUM_CODES {
                continue;
            }
            let mut mask = masks.get(i).copied().unwrap_or(ALL_CODES_MASK);
            if mask & (1 << label) == 0 {
                mask = ALL_CODES_MASK;
            }
            for j in 0..h {
                let base = j * NFEAT;
                let mut s = self.b1[j];
                for k in 0..NFEAT {
                    s += self.w1[base + k] * f[k];
                }
                pre[j] = s;
                act[j] = if s > 0.0 { s } else { 0.01 * s };
            }
            let mut maxl = f32::NEG_INFINITY;
            let mut logits = [0.0f32; NUM_CODES];
            for c in 1..NUM_CODES {
                let base = c * h;
                let mut s = self.b2[c];
                for j in 0..h {
                    s += self.w2[base + j] * act[j];
                }
                logits[c] = s;
                if mask & (1 << c) != 0 {
                    maxl = maxl.max(s);
                }
            }
            let mut sum = 0.0f32;
            let mut probs = [0.0f32; NUM_CODES];
            for c in 1..NUM_CODES {
                if mask & (1 << c) != 0 {
                    probs[c] = (logits[c] - maxl).exp();
                    sum += probs[c];
                }
            }
            for c in 1..NUM_CODES {
                if mask & (1 << c) != 0 && sum > 0.0 {
                    probs[c] /= sum;
                }
            }
            loss -= (probs[label as usize] + 1e-9).ln();
            for j in 0..h {
                dh[j] = 0.0;
            }
            for c in 1..NUM_CODES {
                let d = probs[c] - if c == label as usize { 1.0 } else { 0.0 };
                if d == 0.0 {
                    continue;
                }
                self.b2[c] -= scale * d;
                let base = c * h;
                for j in 0..h {
                    let wj = self.w2[base + j];
                    dh[j] += wj * d;
                    self.w2[base + j] = wj - scale * d * act[j];
                }
            }
            for j in 0..h {
                if pre[j] > 0.0 || dh[j] != 0.0 {
                    let dj = dh[j] * if pre[j] > 0.0 { 1.0 } else { 0.01 };
                    self.b1[j] -= scale * dj;
                    let base = j * NFEAT;
                    for k in 0..NFEAT {
                        self.w1[base + k] -= scale * dj * f[k];
                    }
                }
            }
        }
        self.trained = true;
        loss / n as f32
    }

    fn train_step_mlp2(&mut self, xs: &[[f32; NFEAT]], labels: &[u8], masks: &[u16], lr: f32) -> f32 {
        let mut loss = 0.0f32;
        let n = xs.len().min(labels.len()).max(1);
        let scale = lr / n as f32;
        let h = self.hidden.min(MAX_HIDDEN);
        let h2 = self.hidden2.min(MAX_HIDDEN);
        let mut act1 = [0.0f32; MAX_HIDDEN];
        let mut act2 = [0.0f32; MAX_HIDDEN];
        let mut dh1 = [0.0f32; MAX_HIDDEN];
        let mut dh2 = [0.0f32; MAX_HIDDEN];
        for (i, (f, &label)) in xs.iter().zip(labels.iter()).enumerate() {
            if label == 0 || label as usize >= NUM_CODES {
                continue;
            }
            let mut mask = masks.get(i).copied().unwrap_or(ALL_CODES_MASK);
            if mask & (1 << label) == 0 {
                mask = ALL_CODES_MASK;
            }
            for j in 0..h {
                let base = j * NFEAT;
                let mut s = self.b1[j];
                for k in 0..NFEAT {
                    s += self.w1[base + k] * f[k];
                }
                act1[j] = s.max(0.0);
            }
            for j in 0..h2 {
                let base = j * h;
                let mut s = self.b2[j];
                for i in 0..h {
                    s += self.w2[base + i] * act1[i];
                }
                act2[j] = s.max(0.0);
            }
            let mut logits = [0.0f32; NUM_CODES];
            let mut maxl = f32::NEG_INFINITY;
            for c in 1..NUM_CODES {
                let base = c * h2;
                let mut s = self.b3[c];
                for j in 0..h2 {
                    s += self.w3[base + j] * act2[j];
                }
                logits[c] = s;
                if mask & (1 << c) != 0 {
                    maxl = maxl.max(s);
                }
            }
            let mut sum = 0.0f32;
            let mut probs = [0.0f32; NUM_CODES];
            for c in 1..NUM_CODES {
                if mask & (1 << c) != 0 {
                    probs[c] = (logits[c] - maxl).exp();
                    sum += probs[c];
                }
            }
            for c in 1..NUM_CODES {
                if mask & (1 << c) != 0 && sum > 0.0 {
                    probs[c] /= sum;
                }
            }
            loss -= (probs[label as usize] + 1e-9).ln();
            for j in 0..h2 {
                dh2[j] = 0.0;
            }
            for c in 1..NUM_CODES {
                let d = probs[c] - if c == label as usize { 1.0 } else { 0.0 };
                if d == 0.0 {
                    continue;
                }
                self.b3[c] -= scale * d;
                let base = c * h2;
                for j in 0..h2 {
                    let wj = self.w3[base + j];
                    dh2[j] += wj * d;
                    self.w3[base + j] = wj - scale * d * act2[j];
                }
            }
            for j in 0..h {
                dh1[j] = 0.0;
            }
            for j in 0..h2 {
                // ReLU derivative; act2 is zero at the kink, matching logits.
                let d = if act2[j] > 0.0 { dh2[j] } else { 0.0 };
                if d != 0.0 {
                    self.b2[j] -= scale * d;
                    let base = j * h;
                    for i in 0..h {
                        dh1[i] += self.w2[base + i] * d;
                        self.w2[base + i] -= scale * d * act1[i];
                    }
                }
            }
            for j in 0..h {
                let d = if act1[j] > 0.0 { dh1[j] } else { 0.0 };
                if d != 0.0 {
                    self.b1[j] -= scale * d;
                    let base = j * NFEAT;
                    for k in 0..NFEAT {
                        self.w1[base + k] -= scale * d * f[k];
                    }
                }
            }
        }
        self.trained = true;
        loss / n as f32
    }
}

/// A collected training sample: features from public signals + true code,
/// plus the public candidate-code mask at the time of collection.
pub struct Sample {
    pub f: [f32; NFEAT],
    pub label: u8,
    /// Bit `c` set means code `c` is a legal candidate from public hard rules.
    pub mask: u16,
}

/// Collect labeled samples for every piece currently on the board. Features
/// use only public move history; the label is the true piece code.
pub fn collect_present_samples(g: &Game, out: &mut Vec<Sample>) {
    for p in 0..4u8 {
        if !g.seats[p as usize] {
            continue;
        }
        for i in 0..g.b.n {
            if g.owner[i] != p {
                continue;
            }
            let code = g.code[i];
            if code == EMPTY || code == FLAG {
                continue; // flag position is public; not interesting to predict
            }
            let f = features(g, p, i as u32);
            let mut mask = candidate_mask(g, &f, i as u32);
            if mask & (1 << code) == 0 {
                // Never mask out the true label (defensive; legal histories
                // should always keep it).
                mask = ALL_CODES_MASK;
            }
            out.push(Sample { f, label: code, mask });
        }
    }
}

/// Collect labeled samples from one finished game. For every piece that is
/// still on the board at the end, its true identity is known to the engine;
/// features are the public signals available at that moment.
pub fn collect_samples(g: &Game, out: &mut Vec<Sample>) {
    if g.status == Status::Playing {
        return;
    }
    collect_present_samples(g, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn candidate_mask_excludes_impossible_codes() {
        let b = Arc::new(Board::new(MapKind::Two));
        let g = Game::with_seats(b, Visibility::Dark, [true, false, true, false]);
        // Unmoved front-row node: no mine, no flag, no bomb.
        let front = g.b.node(0, 1, 1);
        let f = features(&g, 0, front);
        let m = candidate_mask(&g, &f, front);
        assert_eq!(m & (1 << MINE), 0);
        assert_eq!(m & (1 << FLAG), 0);
        assert_eq!(m & (1 << BOMB), 0);
        assert_ne!(m & (1 << ENG), 0);
        // Unmoved headquarters node: flag allowed; flag never outside HQ.
        let hq = (0..g.b.n)
            .find(|&i| g.b.nk[i] == NodeKind::Hq && g.b.home[i] == 0)
            .unwrap() as u32;
        let fh = features(&g, 0, hq);
        let mh = candidate_mask(&g, &fh, hq);
        assert_ne!(mh & (1 << FLAG), 0);
        let non_hq = g.b.node(0, 2, 1);
        let fnq = features(&g, 0, non_hq);
        assert_eq!(candidate_mask(&g, &fnq, non_hq) & (1 << FLAG), 0);
    }

    #[test]
    fn masked_softmax_trains_and_zeroes_impossible_codes() {
        let mut m = BeliefModel::new_mlp(8, 3);
        let mut f = [0.0f32; NFEAT];
        f[0] = 1.0;
        let mask = (1 << ENG) | (1 << PLT);
        let xs = vec![f; 16];
        let ys = vec![ENG; 16];
        let masks = vec![mask; 16];
        for _ in 0..60 {
            m.train_step_masked(&xs, &ys, &masks, 0.5);
        }
        let p = m.posterior_mask(&f, mask);
        assert_eq!(p[MINE as usize], 0.0);
        assert_eq!(p[CIC as usize], 0.0);
        assert!(p[ENG as usize] > 0.9, "masked target should dominate");
        // A mask that excludes the label falls back to full softmax (finite).
        let bad = (1 << MINE) as u16;
        let masks = vec![bad; 4];
        let l = m.train_step_masked(&xs[..4], &ys[..4], &masks, 0.5);
        assert!(l.is_finite());
    }

    #[test]
    fn feature_shape() {
        let b = Arc::new(Board::new(MapKind::Two));
        let g = Game::with_seats(b, Visibility::Dark, [true, false, true, false]);
        let f = features(&g, 0, g.b.node(0, 3, 1));
        assert_eq!(f.len(), NFEAT);
        assert_eq!(f[0], 1.0);
        assert!(f.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn model_learns_a_simple_signal() {
        // Feature 8 marks a railway turn => engineer (code ENG). Train a model
        // on such samples and check it assigns high probability to ENG.
        let mut m = BeliefModel::new();
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for _ in 0..200 {
            let mut f = [0.0f32; NFEAT];
            f[0] = 1.0;
            f[8] = 1.0;
            xs.push(f);
            ys.push(ENG);
        }
        for _ in 0..300 {
            m.train_step(&xs, &ys, 0.5);
        }
        let mut f = [0.0f32; NFEAT];
        f[0] = 1.0;
        f[8] = 1.0;
        let avail = [0u8, 1, 3, 2, 3, 3, 3, 2, 2, 2, 2, 1, 1];
        let p = m.posterior(&f, &avail);
        assert!(p[ENG as usize] > p[CIC as usize], "learned turn=>engineer");
    }

    #[test]
    fn two_layer_save_load_and_learn() {
        let m = BeliefModel {
            w: Vec::new(),
            hidden: 8,
            hidden2: 6,
            w1: (0..8 * NFEAT).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect(),
            b1: vec![0.1; 8],
            w2: (0..6 * 8).map(|i| ((i % 5) as f32 - 2.0) * 0.04).collect(),
            b2: vec![-0.1; 6],
            w3: vec![0.0; NUM_CODES * 6],
            b3: vec![0.0; NUM_CODES],
            trained: true,
        };
        let text = m.save();
        let mut m2 = BeliefModel::load(&text).expect("two-layer roundtrip");
        let f = [0.1f32; NFEAT];
        let avail = [1u8; NUM_CODES];
        let p = m.posterior(&f, &avail);
        let p2 = m2.posterior(&f, &avail);
        for c in 0..NUM_CODES {
            assert!((p[c] - p2[c]).abs() < 1e-4);
        }
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for _ in 0..100 {
            let mut f = [0.0f32; NFEAT];
            f[0] = 1.0;
            f[8] = 1.0;
            xs.push(f);
            ys.push(ENG);
        }
        for _ in 0..150 {
            m2.train_step(&xs, &ys, 0.5);
        }
        let mut g = [0.0f32; NFEAT];
        g[0] = 1.0;
        g[8] = 1.0;
        let p = m2.posterior(&g, &avail);
        assert!(p[ENG as usize] > p[CIC as usize], "two-layer trains");
        assert!(m2.hidden2 == 6);
    }

    #[test]
    fn mlp_save_load_and_learn() {
        let mut m = BeliefModel::new_mlp(12, 7);
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for _ in 0..120 {
            let mut f = [0.0f32; NFEAT];
            f[0] = 1.0;
            f[8] = 1.0;
            xs.push(f);
            ys.push(ENG);
        }
        for _ in 0..200 {
            m.train_step(&xs, &ys, 0.5);
        }
        let text = m.save();
        let m2 = BeliefModel::load(&text).expect("roundtrip");
        assert_eq!(m2.hidden, 12);
        let f = xs[0];
        let avail = [0u8, 1, 3, 2, 3, 3, 3, 2, 2, 2, 2, 1, 1];
        let p = m.posterior(&f, &avail);
        let p2 = m2.posterior(&f, &avail);
        for c in 0..NUM_CODES {
            assert!((p[c] - p2[c]).abs() < 1e-4, "posterior changed after save/load");
        }
        assert!(p[ENG as usize] > p[CIC as usize]);
    }
}
