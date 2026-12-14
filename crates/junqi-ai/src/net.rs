//! A tiny value network: 84 inputs, one hidden layer, one output in [-1, 1].
//!
//! Trained on CPU with plain SGD. Small enough that a forward pass costs a few
//! thousand flops, which keeps a search with thousands of leaves affordable.

use junqi_core::Rng;

use crate::features::NIN;

pub const NHID: usize = 48;

#[derive(Clone)]
pub struct Net {
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: f32,
    pub hid: Vec<f32>,
}

impl Default for Net {
    fn default() -> Self {
        Net::new()
    }
}

impl Net {
    pub fn new() -> Net {
        let mut rng = Rng::new(12345);
        let mut scale = |n: usize| -> f32 { ((6.0 / n as f32).sqrt()) * (rng.unit() * 2.0 - 1.0) };
        let w1 = (0..NHID * NIN).map(|_| scale(NIN)).collect();
        let w2 = (0..NHID).map(|_| scale(NHID)).collect();
        Net {
            w1,
            b1: vec![0.0; NHID],
            w2,
            b2: 0.0,
            hid: vec![0.0; NHID],
        }
    }

    pub fn forward(&mut self, x: &[f32]) -> f32 {
        for h in 0..NHID {
            let row = &self.w1[h * NIN..(h + 1) * NIN];
            let mut s = self.b1[h];
            for i in 0..NIN {
                s += row[i] * x[i];
            }
            self.hid[h] = s.tanh();
        }
        let mut out = self.b2;
        for h in 0..NHID {
            out += self.w2[h] * self.hid[h];
        }
        out.tanh()
    }

    pub fn predict(&self, x: &[f32]) -> f32 {
        let mut out = self.b2;
        for h in 0..NHID {
            let row = &self.w1[h * NIN..(h + 1) * NIN];
            let mut s = self.b1[h];
            for i in 0..NIN {
                s += row[i] * x[i];
            }
            out += self.w2[h] * s.tanh();
        }
        out.tanh()
    }

    /// One gradient step on one sample. Returns the squared error.
    fn step(&mut self, x: &[f32], target: f32, lr: f32) -> f32 {
        let out = self.forward(x);
        let err = out - target;
        // d(out)/d(pre) for tanh on the output.
        let d = err * (1.0 - out * out);
        for h in 0..NHID {
            let dh = d * self.w2[h] * (1.0 - self.hid[h] * self.hid[h]);
            if dh == 0.0 {
                continue;
            }
            self.b1[h] -= lr * dh;
            let base = h * NIN;
            for i in 0..NIN {
                self.w1[base + i] -= lr * dh * x[i];
            }
        }
        for h in 0..NHID {
            self.w2[h] -= lr * d * self.hid[h];
        }
        self.b2 -= lr * d;
        err * err
    }

    pub fn fit(
        &mut self,
        data: &[(Vec<f32>, f32)],
        epochs: u32,
        lr: f32,
        lr_decay: f32,
        seed: u64,
    ) -> f32 {
        self.fit_with(data, epochs, lr, lr_decay, seed, |_, _| {})
    }

    /// Same, but calls `on_epoch(epoch, train_loss)` after every pass so the
    /// caller can draw progress and save a checkpoint.
    pub fn fit_with(
        &mut self,
        data: &[(Vec<f32>, f32)],
        epochs: u32,
        lr: f32,
        lr_decay: f32,
        seed: u64,
        mut on_epoch: impl FnMut(u32, f32),
    ) -> f32 {
        let mut rng = Rng::new(seed);
        let mut order: Vec<usize> = (0..data.len()).collect();
        let mut last = 0.0;
        let mut rate = lr;
        for e in 0..epochs {
            rng.shuffle(&mut order);
            let mut loss = 0.0;
            for &i in &order {
                let (x, y) = &data[i];
                loss += self.step(x, *y, rate);
            }
            last = loss / data.len().max(1) as f32;
            rate *= lr_decay;
            on_epoch(e, last);
        }
        last
    }

    /// Text form: hidden size, then all weights.
    pub fn save(&self) -> String {
        let mut s = format!("{}\n{} {}\n", NHID, self.b2, NIN);
        for v in &self.b1 {
            s.push_str(&format!("{:.6} ", v));
        }
        s.push('\n');
        for v in &self.w2 {
            s.push_str(&format!("{:.6} ", v));
        }
        s.push('\n');
        for v in &self.w1 {
            s.push_str(&format!("{:.6} ", v));
        }
        s.push('\n');
        s
    }

    pub fn load(text: &str) -> Option<Net> {
        let mut it = text.split_whitespace();
        let hid: usize = it.next()?.parse().ok()?;
        let b2: f32 = it.next()?.parse().ok()?;
        let nin: usize = it.next()?.parse().ok()?;
        if hid != NHID || nin != NIN {
            return None;
        }
        let mut take = |n: usize| -> Option<Vec<f32>> {
            (0..n).map(|_| it.next()?.parse().ok()).collect()
        };
        let b1 = take(NHID)?;
        let w2 = take(NHID)?;
        let w1 = take(NHID * NIN)?;
        Some(Net {
            w1,
            b1,
            w2,
            b2,
            hid: vec![0.0; NHID],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_a_simple_rule() {
        let mut net = Net::new();
        let mut rng = Rng::new(7);
        let data: Vec<(Vec<f32>, f32)> = (0..200)
            .map(|_| {
                let mut x = vec![0.0; NIN];
                let signal = if rng.below(2) == 0 { 1.0 } else { -1.0 };
                x[0] = signal;
                (x, signal)
            })
            .collect();
        let before = net.predict(&data[0].0);
        let loss = net.fit(&data, 40, 0.05, 1.0, 3);
        let after = net.predict(&data[0].0);
        assert!(loss < 0.2, "loss {}", loss);
        assert!((after - data[0].1).abs() < (before - data[0].1).abs());
    }

    #[test]
    fn save_and_load_round_trip() {
        let net = Net::new();
        let back = Net::load(&net.save()).expect("load");
        let x = vec![0.1f32; NIN];
        assert!((net.predict(&x) - back.predict(&x)).abs() < 1e-4);
    }
}
