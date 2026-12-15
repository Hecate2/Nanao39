use super::*;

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
        let model = self.active_model(g)?;
        if !model.trained || self.belief_lr <= 0.0 {
            return None;
        }
        let mut table = vec![1.0f32; g.b.n * NUM_CODES];
        let avail_all = [1u8; NUM_CODES];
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
            let f = features(g, g.owner[i], i as u32);
            let p = model.posterior(&f, &avail_all);
            let top = (1..NUM_CODES).map(|c| p[c]).fold(0.0f32, f32::max);
            if top < self.belief_conf {
                continue; // too unsure: keep the uniform prior
            }
            for c in 1..NUM_CODES {
                // posterior is a probability; scale up to a usable multiplier
                let w = 1.0 + self.belief_lr * (p[c] * 12.0 - 1.0);
                table[i * NUM_CODES + c] = w.max(0.05);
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
        let avail_all = [1u8; NUM_CODES];
        let p = model.posterior(&f, &avail_all);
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

