//! Learned beliefs about hidden enemy pieces.
//!
//! Human experts read a hidden piece from *how it behaved*: a piece that
//! turned on the railway must be an engineer; one that charged to the front
//! early is often a big piece or a bomb; one that never left the back rows is
//! likely a mine. This module learns that mapping from self-play instead of
//! hand-coding every rule.
//!
//! No external ML library: a small multinomial logistic regression trained by
//! SGD. Training data comes from self-play where the engine knows the true
//! identity of every piece; features are built only from public signals
//! (position, movement, fight results) — never from a hidden code. The trained
//! weights bias the sampling prior in `determinize`.

use junqi_core::*;

use crate::eval::progress;

/// Number of features fed to the logistic model.
pub const NFEAT: usize = 32;

fn manhattan(g: &Game, a: u32, b: u32) -> f32 {
    let (ax, ay) = (g.b.x[a as usize] as i32, g.b.y[a as usize] as i32);
    let (bx, by) = (g.b.x[b as usize] as i32, g.b.y[b as usize] as i32);
    ((ax - bx).abs() + (ay - by).abs()) as f32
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
    let mut visited_camps = if g.b.nk[start as usize] == NodeKind::Camp { 1u32 } else { 0 };
    let mut retreated = false;
    let mut last_dist = 0.0f32;
    let mut max_dist = 0.0f32;
    let mut last_delta = 0.0f32;
    let mut dir_changes = 0u32;
    let mut last_vec: Option<(i32, i32)> = None;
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
                    }
                    if g.b.is_engineer_only_move(h.from, h.to) {
                        turned = true;
                    }
                    let pr_from = progress(g, owner, h.from as usize);
                    let pr_to = progress(g, owner, h.to as usize);
                    let delta = pr_to - pr_from;
                    if delta < -0.01 {
                        retreated = true;
                    }
                    last_delta = delta;
                    if pr_to > max_prog {
                        max_prog = pr_to;
                    }
                    let rr = g.b.local_row(h.to);
                    visited_rows |= 1 << rr;
                    if g.b.home[h.to as usize] < 0 {
                        visited_center = true;
                    }
                    if g.b.nk[h.to as usize] == NodeKind::Camp {
                        visited_camps += 1;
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
    f
}

/// Multinomial logistic regression over the 12 piece codes.
/// `w[code * NFEAT + k]` is the weight of feature k for that code.
#[derive(Clone)]
pub struct BeliefModel {
    pub w: Vec<f32>,
    pub trained: bool,
}

impl BeliefModel {
    pub fn new() -> BeliefModel {
        BeliefModel {
            w: vec![0.0; NUM_CODES * NFEAT],
            trained: false,
        }
    }

    /// Logits for a feature vector, one per code (index 0 unused/empty).
    fn logits(&self, f: &[f32; NFEAT]) -> [f32; NUM_CODES] {
        let mut out = [0.0f32; NUM_CODES];
        for c in 1..NUM_CODES {
            let base = c * NFEAT;
            let mut s = 0.0f32;
            for k in 0..NFEAT {
                s += self.w[base + k] * f[k];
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

    /// Serialize weights as whitespace-separated floats (first token = 1).
    pub fn save(&self) -> String {
        let mut s = String::new();
        s.push_str("1 ");
        for &w in &self.w {
            s.push_str(&format!("{:.5} ", w));
        }
        s.trim_end().to_string()
    }

    /// Load weights produced by `save`.
    pub fn load(text: &str) -> Option<BeliefModel> {
        let nums: Vec<f32> = text.split_whitespace().filter_map(|t| t.parse().ok()).collect();
        if nums.len() != NUM_CODES * NFEAT + 1 || nums[0] != 1.0 {
            return None;
        }
        Some(BeliefModel {
            w: nums[1..].to_vec(),
            trained: true,
        })
    }

    /// One SGD step on a batch of labeled samples. Returns mean loss.
    /// `labels` holds the true code (1..NUM_CODES) for each sample.
    pub fn train_step(&mut self, xs: &[[f32; NFEAT]], labels: &[u8], lr: f32) -> f32 {
        let mut loss = 0.0f32;
        let n = xs.len().min(labels.len()).max(1);
        for (f, &label) in xs.iter().zip(labels.iter()) {
            if label == 0 || label as usize >= NUM_CODES {
                continue;
            }
            let logits = self.logits(f);
            let mut maxl = f32::NEG_INFINITY;
            for c in 1..NUM_CODES {
                maxl = maxl.max(logits[c]);
            }
            let mut sum = 0.0f32;
            let mut probs = [0.0f32; NUM_CODES];
            for c in 1..NUM_CODES {
                probs[c] = (logits[c] - maxl).exp();
                sum += probs[c];
            }
            for c in 1..NUM_CODES {
                probs[c] /= sum;
            }
            loss -= (probs[label as usize] + 1e-9).ln();
            for c in 1..NUM_CODES {
                let d = probs[c] - if c == label as usize { 1.0 } else { 0.0 };
                let base = c * NFEAT;
                for k in 0..NFEAT {
                    self.w[base + k] -= lr * d * f[k] / n as f32;
                }
            }
        }
        self.trained = true;
        loss / n as f32
    }
}

/// A collected training sample: features from public signals + true code.
pub struct Sample {
    pub f: [f32; NFEAT],
    pub label: u8,
}

/// Collect labeled samples from one finished game. For every piece that is
/// still on the board at the end, its true identity is known to the engine;
/// features are the public signals available at that moment.
pub fn collect_samples(g: &Game, out: &mut Vec<Sample>) {
    if g.status == Status::Playing {
        return;
    }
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
            out.push(Sample {
                f: features(g, p, i as u32),
                label: code,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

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
}
