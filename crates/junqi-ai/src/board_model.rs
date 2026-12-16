//! Plain-Rust inference for the board Transformer trained in `junqi-burn`.
//!
//! The belief prior inside the search must not depend on a GPU runtime, so the
//! trained encoder is exported to a flat text file and re-implemented here with
//! ordinary loops. `board_belief.rs` builds the tokens; this module reproduces
//! exactly the graph of `BoardNet` in `junqi-burn/src/bin/board.rs`:
//!
//!   relu(embed(tokens)) + learned position
//!   TransformerEncoder (Burn layout, post-norm by default)
//!   linear belief head, 13 codes per square
//!
//! Burn's `TransformerEncoderLayer` is not the textbook order, so the details
//! are repeated here: attention residual, `norm_1`, feed-forward residual,
//! `norm_2` at the end (or norm-first when the file says so). The trainer
//! verifies this implementation against its own forward pass and refuses to
//! write a file whose predictions disagree.

use junqi_core::*;

use crate::belief::{candidate_mask, features};

/// One encoder block.
struct Block {
    n1g: Vec<f32>,
    n1b: Vec<f32>,
    qw: Vec<f32>,
    qb: Vec<f32>,
    kw: Vec<f32>,
    kb: Vec<f32>,
    vw: Vec<f32>,
    vb: Vec<f32>,
    ow: Vec<f32>,
    ob: Vec<f32>,
    f1w: Vec<f32>,
    f1b: Vec<f32>,
    f2w: Vec<f32>,
    f2b: Vec<f32>,
    n2g: Vec<f32>,
    n2b: Vec<f32>,
}

/// Abramowitz & Stegun 7.1.26, |error| < 1.5e-7 — plenty for reproducing the
/// exact-erf GELU Burn uses (its default `gelu` is 0.5x(1 + erf(x/sqrt2))).
fn erf(x: f32) -> f32 {
    let s = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-x * x).exp();
    s * y
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// A loaded board Transformer.
pub struct BoardModel {
    pub n: usize,
    pub btok: usize,
    pub d: usize,
    pub heads: usize,
    pub d_ff: usize,
    pub layers: usize,
    pub norm_first: bool,
    pos: Vec<f32>,
    embed_w: Vec<f32>,
    embed_b: Vec<f32>,
    blocks: Vec<Block>,
    head_w: Vec<f32>,
    head_b: Vec<f32>,
}

struct Reader<'a> {
    it: std::str::SplitWhitespace<'a>,
}

impl<'a> Reader<'a> {
    fn f(&mut self) -> Option<f32> {
        self.it.next()?.parse().ok()
    }
    fn vec(&mut self, k: usize) -> Option<Vec<f32>> {
        let mut v = Vec::with_capacity(k);
        for _ in 0..k {
            v.push(self.f()?);
        }
        Some(v)
    }
    fn u(&mut self) -> Option<usize> {
        self.it.next()?.parse().ok()
    }
}

impl BoardModel {
    /// Parse a file written by `board --save`.
    pub fn load(text: &str) -> Option<BoardModel> {
        let mut r = Reader {
            it: text.split_whitespace(),
        };
        if r.it.next()? != "board2" {
            return None;
        }
        let n = r.u()?;
        let btok = r.u()?;
        let d = r.u()?;
        let layers = r.u()?;
        let heads = r.u()?;
        let d_ff = r.u()?;
        let norm_first = r.u()? != 0;
        let pos = r.vec(n * d)?;
        let embed_w = r.vec(btok * d)?;
        let embed_b = r.vec(d)?;
        let mut blocks = Vec::with_capacity(layers);
        for _ in 0..layers {
            blocks.push(Block {
                n1g: r.vec(d)?,
                n1b: r.vec(d)?,
                qw: r.vec(d * d)?,
                qb: r.vec(d)?,
                kw: r.vec(d * d)?,
                kb: r.vec(d)?,
                vw: r.vec(d * d)?,
                vb: r.vec(d)?,
                ow: r.vec(d * d)?,
                ob: r.vec(d)?,
                f1w: r.vec(d * d_ff)?,
                f1b: r.vec(d_ff)?,
                f2w: r.vec(d_ff * d)?,
                f2b: r.vec(d)?,
                n2g: r.vec(d)?,
                n2b: r.vec(d)?,
            });
        }
        let head_w = r.vec(NUM_CODES * d)?;
        let head_b = r.vec(NUM_CODES)?;
        if r.it.next().is_some() {
            return None; // trailing garbage means the layout is off
        }
        Some(BoardModel {
            n,
            btok,
            d,
            heads,
            d_ff,
            layers,
            norm_first,
            pos,
            embed_w,
            embed_b,
            blocks,
            head_w,
            head_b,
        })
    }

    /// `[n, btok]` tokens -> logits `[n, NUM_CODES]`.
    pub fn logits(&self, tok: &[f32]) -> Vec<f32> {
        let (n, d) = (self.n, self.d);
        let mut x = vec![0.0f32; n * d];
        for i in 0..n {
            for j in 0..d {
                let mut s = self.embed_b[j];
                let base = i * self.btok;
                for k in 0..self.btok {
                    let v = tok[base + k];
                    if v != 0.0 {
                        s += v * self.embed_w[k * d + j];
                    }
                }
                x[i * d + j] = s.max(0.0) + self.pos[i * d + j];
            }
        }
        for b in &self.blocks {
            x = self.block(b, &x);
        }
        let mut out = vec![0.0f32; n * NUM_CODES];
        for i in 0..n {
            // The head weight is [d, NUM_CODES] (Burn stores Linear as
            // [d_input, d_output]), so a code's row is strided.
            for j in 0..d {
                let v = x[i * d + j];
                if v == 0.0 {
                    continue;
                }
                for c in 0..NUM_CODES {
                    out[i * NUM_CODES + c] += v * self.head_w[j * NUM_CODES + c];
                }
            }
            for c in 0..NUM_CODES {
                out[i * NUM_CODES + c] += self.head_b[c];
            }
        }
        out
    }

    /// `y[i, j] = b[j] + sum_k x[i, k] * w[k, j]`.
    fn linear(&self, x: &[f32], w: &[f32], b: &[f32], d_in: usize, d_out: usize) -> Vec<f32> {
        let rows = x.len() / d_in.max(1);
        let mut y = vec![0.0f32; rows * d_out];
        for i in 0..rows {
            let xr = &x[i * d_in..(i + 1) * d_in];
            let yr = &mut y[i * d_out..(i + 1) * d_out];
            yr.copy_from_slice(b);
            for (k, &v) in xr.iter().enumerate() {
                if v == 0.0 {
                    continue;
                }
                let wr = &w[k * d_out..(k + 1) * d_out];
                for j in 0..d_out {
                    yr[j] += v * wr[j];
                }
            }
        }
        y
    }

    fn norm(&self, x: &[f32], g: &[f32], b: &[f32]) -> Vec<f32> {
        let d = self.d;
        let rows = x.len() / d;
        let mut y = vec![0.0f32; x.len()];
        for i in 0..rows {
            let r = &x[i * d..(i + 1) * d];
            let mean = r.iter().sum::<f32>() / d as f32;
            let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let inv = 1.0 / (var + 1.0e-5).sqrt();
            for j in 0..d {
                y[i * d + j] = (r[j] - mean) * inv * g[j] + b[j];
            }
        }
        y
    }

    fn block(&self, b: &Block, x: &[f32]) -> Vec<f32> {
        let (n, d, h, dk) = (self.n, self.d, self.heads, self.d / self.heads);
        // Burn applies the sub-layer to norm_2 in the pre-norm variant and to
        // the raw residual otherwise.
        let attn_in = if self.norm_first {
            self.norm(x, &b.n2g, &b.n2b)
        } else {
            x.to_vec()
        };
        let q = self.linear(&attn_in, &b.qw, &b.qb, d, d);
        let k = self.linear(&attn_in, &b.kw, &b.kb, d, d);
        let v = self.linear(&attn_in, &b.vw, &b.vb, d, d);
        let mut ctx = vec![0.0f32; n * d];
        let scale = 1.0 / (dk as f32).sqrt();
        let mut scores = vec![0.0f32; n];
        for head in 0..h {
            let off = head * dk;
            for i in 0..n {
                let qi = &q[i * d + off..i * d + off + dk];
                let mut best = f32::NEG_INFINITY;
                for j in 0..n {
                    let kj = &k[j * d + off..j * d + off + dk];
                    let mut s = 0.0f32;
                    for t in 0..dk {
                        s += qi[t] * kj[t];
                    }
                    s *= scale;
                    scores[j] = s;
                    best = best.max(s);
                }
                let mut sum = 0.0f32;
                for s in scores.iter_mut() {
                    *s = (*s - best).exp();
                    sum += *s;
                }
                if sum > 0.0 {
                    for s in scores.iter_mut() {
                        *s /= sum;
                    }
                }
                for j in 0..n {
                    let w = scores[j];
                    if w == 0.0 {
                        continue;
                    }
                    let vj = &v[j * d + off..j * d + off + dk];
                    let c = &mut ctx[i * d + off..i * d + off + dk];
                    for t in 0..dk {
                        c[t] += w * vj[t];
                    }
                }
            }
        }
        let attn = self.linear(&ctx, &b.ow, &b.ob, d, d);
        // Residual path as Burn actually lays it out, which is not the textbook
        // order: attention residual, norm_1, then in the post-norm variant the
        // feed-forward residual is added to the *normalised* tensor (Burn
        // overwrites `x` with `norm_1(x)` before the addition), and a final
        // norm_2 closes the block. Pre-norm keeps the residual on the raw
        // tensor, applies norm_1 for the feed-forward and skips norm_2.
        let x1 = self.add(x, &attn);
        let n1 = self.norm(&x1, &b.n1g, &b.n1b);
        let x2 = if self.norm_first {
            self.add(&x1, &self.ff(b, &n1))
        } else {
            self.add(&n1, &self.ff(b, &n1))
        };
        if self.norm_first {
            x2
        } else {
            self.norm(&x2, &b.n2g, &b.n2b)
        }
    }

    fn add(&self, a: &[f32], b: &[f32]) -> Vec<f32> {
        a.iter().zip(b).map(|(x, y)| x + y).collect()
    }

    fn ff(&self, b: &Block, x: &[f32]) -> Vec<f32> {
        let h: Vec<f32> = self
            .linear(x, &b.f1w, &b.f1b, self.d, self.d_ff)
            .into_iter()
            .map(gelu)
            .collect();
        self.linear(&h, &b.f2w, &b.f2b, self.d_ff, self.d)
    }

    /// Belief over the 13 codes for every hidden enemy square of `viewer`'s
    /// information set, normalised over that square's candidate set.
    /// `table[sq * NUM_CODES + c]`, zero on squares that carry no belief.
    pub fn posterior(&self, g: &Game, viewer: u8) -> Vec<f32> {
        let tok = crate::board_belief::board_tokens(g, viewer);
        let logits = self.logits(&tok);
        let mut table = vec![0.0f32; g.b.n * NUM_CODES];
        for i in 0..g.b.n {
            if g.owner[i] == NOBODY || g.owner[i] == viewer {
                continue;
            }
            if g.teams[g.owner[i] as usize] == g.teams[viewer as usize] {
                continue;
            }
            if g.visible(viewer, i) != EMPTY {
                continue;
            }
            let f = features(g, g.owner[i], i as u32);
            let mask = candidate_mask(g, &f, i as u32);
            let base = i * NUM_CODES;
            let mut best = f32::NEG_INFINITY;
            for c in 1..NUM_CODES {
                if (mask >> c) & 1 == 1 {
                    best = best.max(logits[base + c]);
                }
            }
            let mut sum = 0.0f32;
            for c in 1..NUM_CODES {
                if (mask >> c) & 1 == 1 {
                    let p = (logits[base + c] - best).exp();
                    table[base + c] = p;
                    sum += p;
                }
            }
            if sum > 0.0 {
                for c in 1..NUM_CODES {
                    table[base + c] /= sum;
                }
            }
        }
        table
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A zero-layer model is just embed -> relu -> position -> head; the test
    /// pins the on-disk layout and the strided head indexing, which are the two
    /// things that silently disagree with Burn when they are wrong.
    #[test]
    fn load_zero_layer_and_head() {
        let mut text = String::from("board2 1 2 2 0 1 2 0 ");
        text.push_str("0 0 "); // pos
        text.push_str("1 0 0 1 "); // embed weight [2, 2], identity
        text.push_str("0 0 "); // embed bias
        let mut hw = vec!["0.0"; NUM_CODES * 2];
        hw[1] = "1.0"; // head weight [d=2, NUM_CODES=13]: input 0 -> code 1
        text.push_str(&hw.join(" "));
        text.push(' ');
        text.push_str(&vec!["0.0"; NUM_CODES].join(" "));
        let m = BoardModel::load(&text).expect("parses");
        let logits = m.logits(&[1.0, 0.0]);
        assert_eq!(logits.len(), NUM_CODES);
        assert!((logits[1] - 1.0).abs() < 1e-6);
        assert!(logits.iter().enumerate().all(|(c, v)| c == 1 || v.abs() < 1e-6));
        assert!(BoardModel::load(&format!("{} 9", text)).is_none());
    }
}
