use burn::module::Param;
use burn::tensor::backend::Backend;
use burn::tensor::Tensor;

use junqi_ai::{BeliefModel, NFEAT};
use junqi_core::NUM_CODES;

use crate::Mlp;

fn param_vec<B: Backend, const D: usize>(p: &Param<Tensor<B, D>>) -> Vec<f32> {
    p.val()
        .into_data()
        .to_vec::<f32>()
        .expect("parameter to Vec<f32>")
}

/// Transpose Burn's Linear weight `[in, out]` into `[out * in + k]`.
fn linear_w<B: Backend, const D: usize>(
    w: &Param<Tensor<B, D>>,
    input: usize,
    output: usize,
) -> Vec<f32> {
    let src = param_vec(w);
    let mut out = vec![0.0f32; input * output];
    for j in 0..output {
        for k in 0..input {
            out[j * input + k] = src[k * output + j];
        }
    }
    out
}

fn linear_b<B: Backend, const D: usize>(
    b: &Option<Param<Tensor<B, D>>>,
    output: usize,
) -> Vec<f32> {
    match b {
        Some(p) => param_vec(p),
        None => vec![0.0f32; output],
    }
}

/// Export a Burn two-hidden-layer MLP into the in-tree whitespace format 3.
/// Burn predicts 12 classes (codes 1..12); class 0 is unused and stays zero.
pub fn to_belief_model<B: Backend>(model: &Mlp<B>, h1: usize, h2: usize) -> BeliefModel {
    let w1 = linear_w(&model.l1.weight, NFEAT, h1);
    let b1 = linear_b(&model.l1.bias, h1);
    let w2 = linear_w(&model.l2.weight, h1, h2);
    let b2 = linear_b(&model.l2.bias, h2);
    let out_w = linear_w(&model.out.weight, h2, 12);
    let out_b = linear_b(&model.out.bias, 12);
    let mut w3 = vec![0.0f32; NUM_CODES * h2];
    let mut b3 = vec![0.0f32; NUM_CODES];
    for c in 1..NUM_CODES {
        let src = (c - 1) * h2;
        let dst = c * h2;
        w3[dst..dst + h2].copy_from_slice(&out_w[src..src + h2]);
        b3[c] = out_b[c - 1];
    }
    BeliefModel {
        w: Vec::new(),
        hidden: h1,
        hidden2: h2,
        w1,
        b1,
        w2,
        b2,
        w3,
        b3,
        trained: true,
    }
}
