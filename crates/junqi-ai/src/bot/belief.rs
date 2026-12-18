use super::*;

/// One hidden piece's posterior over the piece codes.
struct Posterior {
    node: usize,
    owner: u8,
    p: [f32; NUM_CODES],
}

/// Make the per-piece posteriors agree with the piece pool each seat can still
/// own. The model reads one piece at a time, so two pieces can both look like
/// the last 司令; nothing in the network knows there is only one. Iterative
/// proportional fitting (scale a code's column down to the remaining count,
/// renormalise the rows, repeat) is the cheapest global correction, and it is
/// what the sampler's without-replacement draw cannot do on its own: whichever
/// piece is drawn first eats the identity.
///
/// `cap` is an upper bound — pieces that died without being revealed cannot be
/// subtracted — so only *over*-use is corrected, never inflated. The cap is
/// also soft: the row renormalisation puts a little mass back, and the sampler
/// enforces the hard count constraint anyway.
fn balance_counts(g: &Game, viewer: u8, rows: &mut [Posterior]) {
    let mut cap = [[0.0f32; NUM_CODES]; 4];
    for p in 0..4u8 {
        for c in 1..NUM_CODES {
            cap[p as usize][c] = code_count(c as u8) as f32;
        }
        for i in 0..g.b.n {
            if g.owner[i] != p {
                continue;
            }
            let v = g.visible(viewer, i);
            if v != EMPTY {
                cap[p as usize][v as usize] -= 1.0;
            }
        }
        for c in 1..NUM_CODES {
            cap[p as usize][c] = cap[p as usize][c].max(0.0);
        }
    }
    for _ in 0..8 {
        let mut used = [[0.0f32; NUM_CODES]; 4];
        for r in rows.iter() {
            let seat = r.owner as usize;
            for c in 1..NUM_CODES {
                used[seat][c] += r.p[c];
            }
        }
        for r in rows.iter_mut() {
            let seat = r.owner as usize;
            let mut sum = 0.0f32;
            for c in 1..NUM_CODES {
                let u = used[seat][c];
                if u > cap[seat][c] && u > 0.0 {
                    r.p[c] *= cap[seat][c] / u;
                }
                sum += r.p[c];
            }
            if sum > 0.0 {
                for c in 1..NUM_CODES {
                    r.p[c] /= sum;
                }
            }
        }
    }
}

impl PimcBot {
    /// Map-specific model: the four-player board uses `model_four` when
    /// loaded, otherwise either map falls back to the shared `model`.
    pub(super) fn active_model(&self, g: &Game) -> Option<&BeliefModel> {
        let m = if g.b.kind == MapKind::Four {
            self.model_four.as_deref().or(self.model.as_deref())
        } else {
            self.model.as_deref()
        };
        m
    }

    /// Build a multiplicative prior over (node, code) from the learned model.
    /// For each hidden enemy node, features describe how that piece behaved;
    /// the model posterior becomes a weight, flattened by `belief_lr` and
    /// blended toward 1.0 so it biases rather than dictates the sample.
    fn prior_table(&self, g: &Game, viewer: u8) -> Option<Vec<f32>> {
        if self.belief_lr <= 0.0 {
            return None;
        }
        // Two sources: the whole-board Transformer (if a map-matching file is
        // loaded) and the per-piece model. `belief_mix` weights the per-piece
        // posterior inside the combination, so 0 = board only, 1 = per-piece
        // only, 0.5 = average. Either may be absent.
        let bm = if g.b.kind == MapKind::Four {
            self.board_four.as_deref().or(self.board.as_deref())
        } else {
            self.board.as_deref()
        };
        let bp = bm.filter(|m| m.n == g.b.n).map(|m| m.posterior(g, viewer));
        let model = self.active_model(g).filter(|m| m.trained);
        if bp.is_none() && model.is_none() {
            return None;
        }
        let avail_all = [1u8; NUM_CODES];
        let mut rows: Vec<Posterior> = Vec::new();
        for i in 0..g.b.n {
            if g.owner[i] == NOBODY || g.owner[i] == viewer {
                continue;
            }
            if !self.belief_ally
                && g.teams[g.owner[i] as usize] == g.teams[viewer as usize]
            {
                continue;
            }
            if g.visible(viewer, i) != EMPTY {
                continue;
            }
            let mut p = [0.0f32; NUM_CODES];
            let mut have = false;
            if let Some(bp) = &bp {
                for c in 1..NUM_CODES {
                    p[c] = bp[i * NUM_CODES + c] * (1.0 - self.belief_mix);
                }
                have = true;
            }
            if let Some(model) = model {
                let w = if have { self.belief_mix } else { 1.0 };
                // Board-only prior (belief_mix = 0): adding 0 * per-piece
                // posterior cannot change `p`, so skip the feature replay and
                // model forward for every hidden square.
                if w != 0.0 {
                    let f = features(g, g.owner[i], i as u32);
                    let cond = self.belief_cond
                        || (self.belief_cond_two && g.b.kind == MapKind::Two);
                    let pm = if cond {
                        let mask = candidate_mask(g, &f, i as u32);
                        model.posterior_mask(&f, mask)
                    } else {
                        model.posterior(&f, &avail_all)
                    };
                    for c in 1..NUM_CODES {
                        p[c] += pm[c] * w;
                    }
                }
                have = true;
            }
            if have {
                rows.push(Posterior {
                    node: i,
                    owner: g.owner[i],
                    p,
                });
            }
        }
        // Four-player only: with four seats and big pools the "two squares both
        // look like the commander" conflict is what costs the sampler, and the
        // correction measured +0.048 over 1600 team games. On the two-player
        // map the same pass measured 0.494, i.e. slightly negative, so it stays
        // off there.
        if self.belief_joint && g.b.kind == MapKind::Four {
            balance_counts(g, viewer, &mut rows);
        }
        let mut table = vec![1.0f32; g.b.n * NUM_CODES];
        for row in &rows {
            let p = row.p;
            let top = (1..NUM_CODES).map(|c| p[c]).fold(0.0f32, f32::max);
            if top < self.belief_conf {
                continue; // too unsure: keep the uniform prior
            }
            for c in 1..NUM_CODES {
                // posterior is a probability; scale up to a usable multiplier
                let w = if self.belief_pow > 0.0 {
                    p[c].max(0.0).powf(self.belief_pow).max(1.0e-6)
                } else {
                    (1.0 + self.belief_lr * (p[c] * 12.0 - 1.0)).max(0.05)
                };
                table[row.node * NUM_CODES + c] = w;
            }
        }
        Some(table)
    }

    /// How much this move reveals our own moved piece to an opponent running
    /// the belief model. We apply the move to the real game (our own pieces and
    /// the move log are known to us), then ask the model how confidently it
    /// could identify the piece now sitting on `mv.to` from public features.
    /// A sharp posterior = the piece is easy to read = high penalty.
    pub(super) fn conceal_penalty(&self, g: &Game, seat: u8, mv: Mv) -> f32 {
        let model = match self.active_model(g) {
            Some(m) if m.trained && self.conceal > 0.0 => m,
            _ => return 0.0,
        };
        // If the target holds an enemy piece the move is a capture: after it,
        // our piece (if it survived) sits there. Apply to find out.
        let mut c = g.clone_light();
        c.turn = seat;
        c.apply(mv);
        let to = mv.to as usize;
        if c.owner[to] != seat {
            return 0.0; // our piece died; nothing of ours is exposed
        }
        let code = c.code[to];
        if code == FLAG || code == MINE {
            return 0.0; // immobile pieces don't reveal via movement
        }
        let f = features(&c, seat, mv.to);
        let cond = self.belief_cond || (self.belief_cond_two && g.b.kind == MapKind::Two);
        let p = if cond {
            let mask = candidate_mask(&c, &f, mv.to);
            model.posterior_mask(&f, mask)
        } else {
            model.posterior(&f, &[1u8; NUM_CODES])
        };
        // Adversarial target: the probability the reader assigns to this
        // piece's TRUE identity. Penalize moves that make the reader right.
        // (Using the posterior peak instead was wrong: a sharp-but-wrong
        // posterior is good concealment, and the reader is only ~0.44 accurate.)
        let p_true = p[code as usize];
        self.conceal * p_true
    }

    /// Combine the learned belief prior with the setup-position prior into one
    /// multiplicative table. Either may be absent; both multiply to 1.0 there.
    pub(super) fn combined_prior(&self, g: &Game, seat: u8) -> Option<Vec<f32>> {
        let belief = self.prior_table(g, seat);
        let setup = self.setup_prior.as_ref().map(|p| p.table(&g.b));
        match (belief, setup) {
            (Some(mut a), Some(s)) => {
                for (i, v) in s.into_iter().enumerate() {
                    a[i] *= v;
                }
                Some(a)
            }
            (Some(a), None) => Some(a),
            (None, Some(s)) => Some(s),
            (None, None) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn blank_row(node: usize, owner: u8) -> Posterior {
        let mut p = [0.01f32; NUM_CODES];
        p[0] = 0.0;
        Posterior { node, owner, p }
    }

    #[test]
    fn balancing_caps_a_code_at_the_pool_size() {
        let b = Arc::new(Board::new(MapKind::Two));
        let mut g = Game::with_seats(b, Visibility::Dark, [true, false, true, false]);
        // Two hidden enemy pieces that both look like the 司令.
        let a = g.b.node(2, 5, 1);
        let c = g.b.node(2, 5, 3);
        g.force_place(2, a, PLT);
        g.force_place(2, c, COY);
        let mut rows: Vec<Posterior> = Vec::new();
        for (k, i) in [a as usize, c as usize].into_iter().enumerate() {
            let mut r = blank_row(i, 2);
            r.p[CIC as usize] = 0.9 - k as f32 * 0.1;
            rows.push(r);
        }
        let before: f32 = rows.iter().map(|r| r.p[CIC as usize]).sum();
        assert!(before > 1.5, "the unconstrained posteriors over-use it: {}", before);
        balance_counts(&g, 0, &mut rows);
        let after: f32 = rows.iter().map(|r| r.p[CIC as usize]).sum();
        assert!(
            after <= 1.05,
            "expected about one commander, got {}",
            after
        );
        for r in &rows {
            let sum: f32 = (1..NUM_CODES).map(|c| r.p[c]).sum();
            assert!((sum - 1.0).abs() < 1e-3, "rows stay normalised: {}", sum);
        }
    }
}

