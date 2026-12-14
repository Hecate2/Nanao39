//! Learned prior over *where each hidden piece type starts*.
//!
//! The default determinizer spreads the remaining hidden pieces uniformly over
//! unknown squares. That throws away a real signal: a layout generator has
//! habits (mines in the back rows, big pieces in the middle, bombs screening
//! the flag, engineers spread forward). Opponents exploit such habits to read
//! our pieces, and Ataraxos/LBP work shows position priors meaningfully beat a
//! uniform guess.
//!
//! This module learns those habits by sampling many layouts from the very
//! generator the opponent uses, then turns them into a multiplicative prior
//! over (node, code) that `Game::determinize_biased` already accepts. It is a
//! tiny, dependency-free stand-in for a learned setup network: no gradients,
//! just counts. Because layouts are sampled once at startup, per-move cost is
//! one table lookup per square.

use junqi_core::*;

/// Position bucket: row 0..6 and four boolean flags (rail, camp, hq, front).
const NB: usize = 7 * 8;

#[inline]
fn bucket(b: &Board, node: u32) -> usize {
    let i = node as usize;
    let r = b.local_row(node).min(6);
    let mut flags = 0usize;
    if b.on_rail(node) {
        flags |= 1;
    }
    if b.nk[i] == NodeKind::Camp {
        flags |= 2;
    }
    if b.nk[i] == NodeKind::Hq {
        flags |= 4;
    }
    if r == 1 {
        flags |= 8; // front line
    }
    r * 8 + flags
}

/// Counts of each code at each position bucket, from sampled layouts.
pub struct SetupPrior {
    counts: Vec<u32>,
    totals: [u32; NUM_CODES],
    total: u32,
    strength: f32,
}

impl SetupPrior {
    /// Sample `games` layouts per seat from `gen` and count where each piece
    /// lands. All camps are sampled so the table covers the whole board.
    pub fn learn<F>(b: &Board, mut gen: F, games: u32, strength: f32) -> SetupPrior
    where
        F: FnMut(&Board, u8, &mut Rng) -> Vec<(u32, u8)>,
    {
        let mut counts = vec![0u32; NB * NUM_CODES];
        let mut totals = [0u32; NUM_CODES];
        let mut total = 0u32;
        let mut rng = Rng::new(0x5EED_1234);
        for p in 0..4u8 {
            if !b.camp_exists[p as usize] {
                continue;
            }
            for _ in 0..games {
                for (node, code) in gen(b, p, &mut rng) {
                    let k = bucket(b, node) * NUM_CODES + code as usize;
                    counts[k] = counts[k].saturating_add(1);
                    totals[code as usize] = totals[code as usize].saturating_add(1);
                    total = total.saturating_add(1);
                }
            }
        }
        SetupPrior {
            counts,
            totals,
            total,
            strength,
        }
    }

    /// How predictable a layout is under the learned positional habits.
    /// Mean log-enrichment: higher = the pieces sit where they "usually" do
    /// (easy for an opponent to guess), lower = unconventional (good
    /// deception). 0 means indistinguishable from a uniform guess.
    pub fn predictability(&self, b: &Board, layout: &[(u32, u8)]) -> f32 {
        let t = self.table(b);
        let mut sum = 0.0f32;
        let mut n = 0;
        for &(node, code) in layout {
            if code == FLAG || code == MINE {
                continue; // flag position and mines are heavily rule-constrained
            }
            let q = t[node as usize * NUM_CODES + code as usize];
            sum += q.ln();
            n += 1;
        }
        if n == 0 { 0.0 } else { sum / n as f32 }
    }

    /// Multiplicative prior in the flat layout `node * NUM_CODES + code`.
    /// A value of 1.0 means "no opinion"; >1 enriches, <1 suppresses.
    pub fn table(&self, b: &Board) -> Vec<f32> {
        let mut t = vec![1.0f32; b.n * NUM_CODES];
        if self.total == 0 || self.strength <= 0.0 {
            return t;
        }
        for node in 0..b.n {
            let bk = bucket(b, node as u32);
            let base = bk * NUM_CODES;
            let bucket_total: u32 = (1..NUM_CODES).map(|c| self.counts[base + c]).sum();
            if bucket_total == 0 {
                continue;
            }
            for c in 1..NUM_CODES {
                if self.totals[c] == 0 {
                    continue;
                }
                let p_given = self.counts[base + c] as f32 / bucket_total as f32;
                let p_global = self.totals[c] as f32 / self.total as f32;
                let enrich = p_given / p_global.max(1e-6);
                let q = 1.0 + self.strength * (enrich - 1.0);
                t[node * NUM_CODES + c] = q.clamp(0.05, 4.0);
            }
        }
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn learns_back_row_mines() {
        let b = Arc::new(Board::new(MapKind::Two));
        let prior = SetupPrior::learn(&b, |bd, p, r| junqi_core::heuristic_layout(bd, p, r, 1), 40, 1.0);
        // A back-row non-HQ square should favour mines/flag over front pieces.
        let back = b.node(0, 6, 2) as usize;
        let front = b.node(0, 1, 2) as usize;
        let table = prior.table(&b);
        let mine_back = table[back * NUM_CODES + MINE as usize];
        let mine_front = table[front * NUM_CODES + MINE as usize];
        assert!(
            mine_back > mine_front,
            "mines should concentrate in the back rows ({:.2} vs {:.2})",
            mine_back,
            mine_front
        );
    }
}
