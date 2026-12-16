//! Deep value net: a two-hidden-layer MLP over the 44-dim value features,
//! trained on every position of PIMC self-play games with the final result as
//! the label. Exported to `models/value-mlp.txt` for the pure-Rust inference in
//! `junqi-ai` (the search path never links Burn).
//!
//! This is the "policy/value network" half of the Ataraxos recipe that this
//! machine can actually train; the belief half lives in `main.rs`.

use std::time::Instant;

use burn::backend::{wgpu::WgpuDevice, Autodiff, NdArray, Wgpu};
use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams, Optimizer};
use burn::tensor::activation::relu;
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::{Tensor, TensorData};

use junqi_ai::{value_dataset, TrainCfg, ValueMlp, V2FEAT};
use junqi_core::{MapKind, Rng};

#[derive(Module, Debug)]
struct Net<B: Backend> {
    l1: Linear<B>,
    l2: Linear<B>,
    out: Linear<B>,
}

impl<B: Backend> Net<B> {
    fn new(h1: usize, h2: usize, device: &B::Device) -> Self {
        Self {
            l1: LinearConfig::new(V2FEAT, h1).init(device),
            l2: LinearConfig::new(h1, h2).init(device),
            out: LinearConfig::new(h2, 1).init(device),
        }
    }

    fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let x = relu(self.l1.forward(x));
        let x = relu(self.l2.forward(x));
        self.out.forward(x)
    }
}

fn arg(args: &[String], key: &str, default: &str) -> String {
    args.iter()
        .position(|a| a == key)
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| default.to_string())
}

fn num<T: std::str::FromStr>(args: &[String], key: &str, default: T) -> T {
    args.iter()
        .position(|a| a == key)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn param_vec<B: Backend, const D: usize>(p: &Param<Tensor<B, D>>) -> Vec<f32> {
    p.val()
        .into_data()
        .to_vec::<f32>()
        .expect("parameter to Vec<f32>")
}

/// Burn's Linear weight is `[in, out]`; `ValueMlp` stores `[out * in + k]`.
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

fn linear_b<B: Backend, const D: usize>(b: &Option<Param<Tensor<B, D>>>, n: usize) -> Vec<f32> {
    match b {
        Some(p) => param_vec(p),
        None => vec![0.0f32; n],
    }
}

fn export<B: Backend>(model: &Net<B>, h1: usize, h2: usize) -> ValueMlp {
    let w3 = linear_w(&model.out.weight, h2, 1);
    ValueMlp {
        h1,
        h2,
        w1: linear_w(&model.l1.weight, V2FEAT, h1),
        b1: linear_b(&model.l1.bias, h1),
        w2: linear_w(&model.l2.weight, h1, h2),
        b2: linear_b(&model.l2.bias, h2),
        w3,
        b3: linear_b(&model.out.bias, 1)[0],
    }
}

fn tensor_x<B: Backend>(xs: &[&[f32; V2FEAT]], device: &B::Device) -> Tensor<B, 2> {
    let mut vals = Vec::with_capacity(xs.len() * V2FEAT);
    for x in xs {
        vals.extend_from_slice(x.as_slice());
    }
    Tensor::<B, 2>::from_data(TensorData::new(vals, [xs.len(), V2FEAT]), device)
}

fn tensor_y<B: Backend>(ys: &[&f32], device: &B::Device) -> Tensor<B, 2> {
    let vals: Vec<f32> = ys.iter().map(|&&y| y).collect();
    Tensor::<B, 2>::from_data(TensorData::new(vals, [ys.len(), 1]), device)
}

fn evaluate<B: Backend>(
    model: &Net<B>,
    data: &[([f32; V2FEAT], f32)],
    batch: usize,
    device: &B::Device,
) -> (f32, f32) {
    if data.is_empty() {
        return (0.0, 0.0);
    }
    let mut nll = 0.0f64;
    let mut ok = 0usize;
    for chunk in data.chunks(batch) {
        let refs: Vec<&[f32; V2FEAT]> = chunk.iter().map(|(f, _)| f).collect();
        let x = tensor_x(&refs, device);
        let logits = model
            .forward(x)
            .into_data()
            .to_vec::<f32>()
            .expect("logits to Vec<f32>");
        for (i, (_, y)) in chunk.iter().enumerate() {
            let z = logits[i];
            let p = 1.0f32 / (1.0 + (-z).exp());
            let p = p.clamp(1e-6, 1.0 - 1e-6);
            nll -= (*y as f64) * (p as f64).ln() + (1.0 - *y as f64) * ((1.0 - p) as f64).ln();
            ok += ((p >= 0.5) == (*y >= 0.5)) as usize;
        }
    }
    (ok as f32 / data.len() as f32, (nll / data.len() as f64) as f32)
}

fn run<B: AutodiffBackend>(
    args: &[String],
    mut train: Vec<([f32; V2FEAT], f32)>,
    test: Vec<([f32; V2FEAT], f32)>,
    device: B::Device,
) {
    let h1: usize = num(args, "--h1", 128usize);
    let h2: usize = num(args, "--h2", 64usize);
    let epochs: u32 = num(args, "--epochs", 12u32);
    let batch: usize = num(args, "--batch", 1024usize);
    let lr: f32 = num(args, "--lr", 0.0005f32);
    let seed: u64 = num(args, "--seed", 20261216u64);
    let eval_n: usize = num(args, "--eval-samples", 40000usize);

    let mut model = Net::<B>::new(h1, h2, &device);
    let mut optim = AdamConfig::new().init();
    let mut rng = Rng::new(seed);
    let mut idx: Vec<usize> = (0..train.len()).collect();
    let eval_slice: &[([f32; V2FEAT], f32)] = &test[..test.len().min(eval_n)];
    println!(
        "value net {}->{}->{}->1 params~{} train={} test={}",
        V2FEAT,
        h1,
        h2,
        V2FEAT * h1 + h1 + h1 * h2 + h2 + h2 + 1,
        train.len(),
        test.len()
    );
    let (acc0, nll0) = evaluate(&model, eval_slice, batch, &device);
    println!("init top1={:.4} nll={:.4}", acc0, nll0);
    let t0 = Instant::now();
    for epoch in 1..=epochs {
        rng.shuffle(&mut idx);
        let mut loss_sum = 0.0f32;
        let mut nb = 0usize;
        for chunk in idx.chunks(batch) {
            let refs: Vec<&[f32; V2FEAT]> = chunk.iter().map(|&i| &train[i].0).collect();
            let ys: Vec<&f32> = chunk.iter().map(|&i| &train[i].1).collect();
            let x = tensor_x(&refs, &device);
            let y = tensor_y(&ys, &device);
            let logits = model.forward(x);
            // Manual BCE with logits, clamped for numerical safety.
            let p = burn::tensor::activation::sigmoid(logits).clamp(1e-6, 1.0 - 1e-6);
            let not_p = p.clone().neg() + 1.0;
            let not_y = y.clone().neg() + 1.0;
            let loss = (y.clone() * p.clone().log() + not_y * not_p.log())
                .mean()
                .neg();
            let lv = loss
                .clone()
                .into_data()
                .to_vec::<f32>()
                .expect("loss")[0];
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(lr as f64, model, grads);
            loss_sum += lv;
            nb += 1;
        }
        let (acc, nll) = evaluate(&model, eval_slice, batch, &device);
        println!(
            "epoch {:>3}  loss {:.4}  top1 {:.4}  nll {:.4}  {:.2}s",
            epoch,
            loss_sum / nb.max(1) as f32,
            acc,
            nll,
            t0.elapsed().as_secs_f64() / epoch as f64
        );
    }
    let (acc, nll) = evaluate(&model, &test[..test.len().min(eval_n * 4)], batch, &device);
    println!("final top1={:.4} nll={:.4}", acc, nll);
    let save = arg(args, "--save", "");
    if !save.is_empty() {
        let out = export(&model, h1, h2);
        std::fs::write(&save, out.save()).expect("write value mlp");
        println!("saved {} weights to {}", out.num_weights(), save);
        // Round-trip check: the in-tree forward must reproduce Burn's logits.
        // A transposed weight matrix would silently ruin the bot, so this is
        // verified rather than assumed.
        match ValueMlp::load(&std::fs::read_to_string(&save).unwrap()) {
            Some(m) => {
                let n = train.len().min(64);
                let refs: Vec<&[f32; V2FEAT]> = train[..n].iter().map(|(f, _)| f).collect();
                let ours = model
                    .forward(tensor_x::<B>(&refs, &device))
                    .into_data()
                    .to_vec::<f32>()
                    .expect("logits");
                let mut worst = 0.0f32;
                for i in 0..n {
                    worst = worst.max((ours[i] - m.forward(&train[i].0)).abs());
                }
                println!("export check: {} params, max |burn - rust| = {:.6}", m.num_weights(), worst);
                assert!(worst < 1e-3, "exported value net disagrees with Burn");
            }
            None => println!("WARNING: exported model did not load"),
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let games: u32 = num(&args, "--games", 3000u32);
    let seed: u64 = num(&args, "--seed", 20261216u64);
    let depth: u32 = num(&args, "--depth", 2u32);
    let samples: u32 = num(&args, "--samples", 4u32);
    let limit: usize = num(&args, "--limit", 900_000usize);
    let map = match arg(&args, "--map", "two").as_str() {
        "four" => MapKind::Four,
        _ => MapKind::Two,
    };
    let cfg = TrainCfg {
        games,
        seed,
        map,
        depth,
        samples,
        ..Default::default()
    };
    let t0 = Instant::now();
    let mut data = value_dataset(&cfg, limit);
    println!(
        "value data: {} positions from {} games in {:.2}s",
        data.len(),
        games,
        t0.elapsed().as_secs_f64()
    );
    let mut rng = Rng::new(seed ^ 0x5A17);
    rng.shuffle(&mut data);
    let split = data.len() * 9 / 10;
    let test = data.split_off(split);
    let backend = arg(&args, "--backend", "cpu");
    match backend.as_str() {
        "gpu" => run::<Autodiff<Wgpu>>(&args, data, test, WgpuDevice::IntegratedGpu(0)),
        _ => run::<Autodiff<NdArray>>(&args, data, test, Default::default()),
    }
}
