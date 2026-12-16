//! Board Transformer belief model (DeepJunqi-style), trained on self-play
//! positions: one token per square, full self-attention across the board, a
//! 13-way belief head per hidden square masked by that square's candidate set.
//!
//! The per-piece MLP in `junqi-ai` reads one piece at a time; this model can use
//! the rest of the board ("only one of these two squares can be the commander").
//! First milestone: beat the per-piece model on held-out masked top-1 / NLL.

use std::time::Instant;

use burn::backend::{wgpu::WgpuDevice, Autodiff, NdArray, Wgpu};
use burn::module::Module;
use burn::nn::transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput};
use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams, Optimizer};
use burn::tensor::activation::{log_softmax, relu};
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::{Tensor, TensorData};

use junqi_ai::{collect_board, BoardSample, BTOK};
use junqi_core::{MapKind, NUM_CODES};
use junqi_ai::learn::LearnCfg;

#[derive(Module, Debug)]
struct BoardNet<B: Backend> {
    embed: Linear<B>,
    pos: burn::module::Param<Tensor<B, 2>>,
    enc: TransformerEncoder<B>,
    head: Linear<B>,
    d: usize,
}

impl<B: Backend> BoardNet<B> {
    fn new(n: usize, d: usize, d_ff: usize, heads: usize, layers: usize, device: &B::Device) -> Self {
        let pos = burn::module::Param::from_tensor(Tensor::<B, 2>::zeros([n, d], device));
        Self {
            embed: LinearConfig::new(BTOK, d).init(device),
            pos,
            enc: TransformerEncoderConfig::new(d, d_ff, heads, layers).init(device),
            head: LinearConfig::new(d, NUM_CODES).init(device),
            d,
        }
    }

    /// `[batch, n, BTOK]` -> belief logits `[batch, n, 13]`.
    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [b, n, _] = x.dims();
        let h = relu(self.embed.forward(x));
        let pos = self.pos.val().unsqueeze::<3>().expand([b, n, self.d]);
        let h = self
            .enc
            .forward(TransformerEncoderInput::new(h + pos));
        self.head.forward(h)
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

/// Flattened batch tensors built on the host.
struct Batch {
    x: Vec<f32>,
    /// add[i] is 0 for an allowed class and -1e9 for a masked one.
    add: Vec<f32>,
    /// one-hot label times the "this square is labelled" weight.
    y: Vec<f32>,
    weight: Vec<f32>,
    labeled: usize,
}

fn make_batch(data: &[BoardSample], idx: &[usize], n: usize) -> Batch {
    let b = idx.len();
    let mut out = Batch {
        x: Vec::with_capacity(b * n * BTOK),
        add: Vec::with_capacity(b * n * NUM_CODES),
        y: Vec::with_capacity(b * n * NUM_CODES),
        weight: Vec::with_capacity(b * n),
        labeled: 0,
    };
    for &i in idx {
        let s = &data[i];
        out.x.extend_from_slice(&s.tok);
        for sq in 0..n {
            let w = if s.label[sq] >= 0 { 1.0 } else { 0.0 };
            out.weight.push(w);
            if w > 0.0 {
                out.labeled += 1;
            }
            for c in 0..NUM_CODES {
                let allowed = s.mask[sq * NUM_CODES + c] != 0;
                out.add.push(if allowed { 0.0 } else { -1.0e9 });
                out.y.push(if (s.label[sq] as usize) == c && w > 0.0 {
                    1.0
                } else {
                    0.0
                });
            }
        }
    }
    out
}

fn evaluate<B: Backend>(
    model: &BoardNet<B>,
    data: &[BoardSample],
    n: usize,
    batch: usize,
    device: &B::Device,
) -> (f32, f32) {
    if data.is_empty() {
        return (0.0, 0.0);
    }
    let mut ok = 0usize;
    let mut nll = 0.0f64;
    let mut total = 0usize;
    let mut start = 0usize;
    while start < data.len() {
        let end = (start + batch).min(data.len());
        let idx: Vec<usize> = (start..end).collect();
        let bt = make_batch(data, &idx, n);
        let rows = idx.len();
        let x = Tensor::<B, 3>::from_data(TensorData::new(bt.x.clone(), [rows, n, BTOK]), device);
        let add =
            Tensor::<B, 3>::from_data(TensorData::new(bt.add.clone(), [rows, n, NUM_CODES]), device);
        let probs = log_softmax(model.forward(x) + add, 2)
            .into_data()
            .to_vec::<f32>()
            .expect("logprobs");
        for k in 0..rows * n {
            if bt.weight[k] <= 0.0 {
                continue;
            }
            total += 1;
            let base = k * NUM_CODES;
            let mut best = 0usize;
            let mut bestv = f32::NEG_INFINITY;
            let mut truth = 0usize;
            let mut tv = 0.0f32;
            for c in 0..NUM_CODES {
                let v = probs[base + c];
                if v > bestv {
                    bestv = v;
                    best = c;
                }
                if bt.y[base + c] > 0.5 {
                    truth = c;
                    tv = v;
                }
            }
            ok += (best == truth) as usize;
            nll -= tv as f64;
        }
        start = end;
    }
    if total == 0 {
        return (0.0, 0.0);
    }
    (ok as f32 / total as f32, (nll / total as f64) as f32)
}

fn run<B: AutodiffBackend>(
    args: &[String],
    mut test: Vec<BoardSample>,
    n: usize,
    device: B::Device,
    cfg: &LearnCfg,
) {
    let d: usize = num(args, "--d-model", 128usize);
    let layers: usize = num(args, "--layers", 4usize);
    let heads: usize = num(args, "--heads", 8usize);
    let d_ff: usize = num(args, "--d-ff", 256usize);
    let epochs: u32 = num(args, "--epochs", 6u32);
    let batch: usize = num(args, "--batch", 32usize);
    let lr: f32 = num(args, "--lr", 0.0005f32);
    let limit: usize = num(args, "--limit", 20000usize);
    let chunk_games: u32 = num(args, "--chunk-games", 800u32);
    if test.len() > limit / 5 {
        test.truncate(limit / 5);
    }
    println!(
        "board transformer n={} d={} layers={} heads={} ff={} chunk={} games/epoch test={}",
        n, d, layers, heads, d_ff, chunk_games, test.len()
    );
    let mut model = BoardNet::<B>::new(n, d, d_ff, heads, layers, &device);
    let mut optim = AdamConfig::new().init();
    let mut rng = junqi_core::Rng::new(20261216);
    let t0 = Instant::now();
    for epoch in 1..=epochs {
        // Fresh positions every epoch: the generator takes about a second per
        // thousand positions, so overfitting 15k samples (which is what the
        // first non-streaming run did: held-out NLL turned up after epoch 2)
        // is avoidable this way. Each epoch is one pass over new games.
        let seed = cfg.seed ^ (epoch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let gcfg = LearnCfg {
            games: chunk_games,
            seed,
            ..cfg.clone()
        };
        let mut train = collect_board(&gcfg, 0, chunk_games);
        if train.len() > limit {
            train.truncate(limit);
        }
        let mut order: Vec<usize> = (0..train.len()).collect();
        rng.shuffle(&mut order);
        let mut loss_sum = 0.0f32;
        let mut nb = 0usize;
        for chunk in order.chunks(batch) {
            let bt = make_batch(&train, chunk, n);
            let rows = chunk.len();
            let x = Tensor::<B, 3>::from_data(TensorData::new(bt.x, [rows, n, BTOK]), &device);
            let add =
                Tensor::<B, 3>::from_data(TensorData::new(bt.add, [rows, n, NUM_CODES]), &device);
            let logits = model.forward(x) + add;
            let logp = log_softmax(logits, 2);
            let y = Tensor::<B, 3>::from_data(TensorData::new(bt.y, [rows, n, NUM_CODES]), &device);
            let cnt = bt.labeled.max(1) as f32;
            let loss = (logp * y).sum().neg() / cnt;
            let lv = loss.clone().into_data().to_vec::<f32>().expect("loss")[0];
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(lr as f64, model, grads);
            loss_sum += lv;
            nb += 1;
        }
        let (acc, nll) = evaluate(&model, &test, n, batch, &device);
        println!(
            "epoch {:>2}  loss {:.4}  top1 {:.4}  nll {:.4}  {:.1}s",
            epoch,
            loss_sum / nb.max(1) as f32,
            acc,
            nll,
            t0.elapsed().as_secs_f64() / epoch as f64
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let map = match arg(&args, "--map", "two").as_str() {
        "four" => MapKind::Four,
        _ => MapKind::Two,
    };
    let games: u32 = num(&args, "--games", 600u32);
    let every: u32 = num(&args, "--every", 12u32);
    let depth: u32 = num(&args, "--depth", 1u32);
    let samples: u32 = num(&args, "--samples", 2u32);
    let cfg = LearnCfg {
        games,
        every,
        depth,
        samples,
        map,
        seed: 20261216,
        ..Default::default()
    };
    let n = if map == MapKind::Two { 60 } else { 129 };
    let t0 = Instant::now();
    let half = games / 5;
    let val_cfg = LearnCfg {
        seed: cfg.seed ^ 0x9E37_79B9_7F4A_7C15,
        ..cfg.clone()
    };
    let test = collect_board(&val_cfg, games - half, games);
    println!(
        "board data: val {} in {:.1}s",
        test.len(),
        t0.elapsed().as_secs_f64()
    );
    match arg(&args, "--backend", "cpu").as_str() {
        "gpu" => run::<Autodiff<Wgpu>>(&args, test, n, WgpuDevice::IntegratedGpu(0), &cfg),
        _ => run::<Autodiff<NdArray>>(&args, test, n, Default::default(), &cfg),
    }
}
