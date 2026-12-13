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
pub const NFEAT: usize = 16;

/// Publicly observable features of one piece from its owner's point of view.
pub fn features(g: &Game, owner: u8, node: u32) -> [f32; NFEAT] {
    let mut f = [0.0f32; NFEAT];
    let i = node as usize;
    let row = g.b.local_row(node) as f32; // 1 = own front .. 6 = own back, 0 = centre
    f[0] = 1.0; // bias
    f[1] = row / 6.0; // how far back it sits
    f[2] = if g.b.on_rail(node) { 1.0 } else { 0.0 };
    f[3] = if g.b.nk[i] == NodeKind::Camp { 1.0 } else { 0.0 };

    let mut moves_out = 0u32;
    let mut moved_here = false;
    let mut fights_won = 0u32;
    let mut fights_lost = 0u32;
    let mut last_ply = 0u32;
    let mut turned = false;
    for h in &g.history {
        if h.player != owner {
            continue;
        }
        if h.from == node {
            moves_out += 1;
            last_ply = g.ply.max(last_ply);
            if g.b.is_engineer_only_move(h.from, h.to) {
                turned = true;
            }
        }
        if h.to == node {
            moved_here = true;
            if h.fight == Fight::AttackerWins {
                fights_won += 1;
            } else if h.fight == Fight::DefenderWins || h.fight == Fight::BothDie {
                fights_lost += 1;
            }
        }
    }
    f[4] = (moves_out.min(8) as f32) / 8.0;
    f[5] = if moved_here { 1.0 } else { 0.0 };
    f[6] = (fights_won.min(4) as f32) / 4.0;
    f[7] = (fights_lost.min(4) as f32) / 4.0;
    f[8] = if turned { 1.0 } else { 0.0 }; // railway turn => engineer
    f[9] = (progress(g, owner, i) / 12.0).clamp(0.0, 1.0); // depth into enemy land
    f[10] = if g.b.home[i] < 0 { 1.0 } else { 0.0 }; // shared centre
    f[11] = if g.history.last().map(|h| h.to == node).unwrap_or(false) {
        1.0
    } else {
        0.0
    };
    f[12] = if last_ply > 0 {
        last_ply as f32 / g.ply.max(1) as f32
    } else {
        0.0
    };
    f[13] = if g.b.nk[i] == NodeKind::Hq { 1.0 } else { 0.0 }; // frozen in HQ
    f[14] = if row <= 1.5 { 1.0 } else { 0.0 }; // front line
    f[15] = if row >= 5.0 { 1.0 } else { 0.0 }; // back two rows (mines/flag zone)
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
