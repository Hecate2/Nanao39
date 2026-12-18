//! Burn experiments for larger learned models on junqi data.
//!
//! The first experiment is a two-hidden-layer belief MLP trained on the same
//! 48 public trajectory features used by the in-tree belief model. Training
//! can use local human four-player records or four-player self-play data, and
//! runs on either the integrated GPU (Burn/WGPU) or the CPU (Burn/NdArray).

use std::sync::Arc;
use std::time::Instant;

use burn::backend::{wgpu::WgpuDevice, Autodiff, NdArray, Wgpu};
use burn::module::Module;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams, Optimizer};
use burn::tensor::activation::relu;
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::{Int, Tensor, TensorData};

use junqi_ai::human_belief::{collect_human_samples, split_records};
use junqi_ai::learn::selfplay_samples;
use junqi_ai::{LearnCfg, Sample, NFEAT};
use junqi_core::{Board, HumanRecord, MapKind, Rng};

mod export;

#[derive(Module, Debug)]
struct Mlp<B: Backend> {
    l1: Linear<B>,
    l2: Linear<B>,
    out: Linear<B>,
}

impl<B: Backend> Mlp<B> {
    fn new(h1: usize, h2: usize, device: &B::Device) -> Self {
        Self {
            l1: LinearConfig::new(NFEAT, h1).init(device),
            l2: LinearConfig::new(h1, h2).init(device),
            out: LinearConfig::new(h2, 12).init(device),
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

fn has(args: &[String], key: &str) -> bool {
    args.iter().any(|a| a == key)
}

fn load_human(args: &[String]) -> (Vec<Sample>, Vec<Sample>) {
    let dir = arg(args, "--human-dir", "data/human/sggame");
    let mut paths: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("read {}: {}", dir, e))
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("txt"))
        .collect();
    paths.sort();
    let mut records = Vec::new();
    for p in paths {
        let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("read {}: {}", p.display(), e));
        match HumanRecord::parse(&bytes) {
            Ok(r) => records.push((p, r)),
            Err(e) => eprintln!("skip {}: {}", p.display(), e),
        }
    }
    let split: usize = num(args, "--split", 5usize);
    let (mut train_recs, test_recs) = split_records(records, split);
    let max_games: usize = num(args, "--max-games", 0usize);
    if max_games > 0 {
        train_recs.truncate(max_games);
    }
    let every: u32 = num(args, "--every", 10u32);
    let board = Arc::new(Board::new(MapKind::Four));
    let t0 = Instant::now();
    let train = collect_human_samples(&board, &train_recs, every);
    let test = collect_human_samples(&board, &test_recs, every);
    println!(
        "human data: train games={} samples={} test games={} samples={} in {:.2}s",
        train_recs.len(),
        train.len(),
        test_recs.len(),
        test.len(),
        t0.elapsed().as_secs_f64()
    );
    (train, test)
}

fn load_selfplay(args: &[String]) -> (Vec<Sample>, Vec<Sample>) {
    let games: u32 = num(args, "--games", 8000u32);
    let val_games: u32 = num(args, "--val-games", 500u32);
    let seed: u64 = num(args, "--seed", 20261216u64);
    let depth: u32 = num(args, "--depth", 1u32);
    let samples: u32 = num(args, "--samples", 2u32);
    let every: u32 = num(args, "--every", 0u32);
    let map = match arg(args, "--map", "four").as_str() {
        "two" => MapKind::Two,
        _ => MapKind::Four,
    };
    let layout_mix: f32 = num(args, "--layout-mix", 0.0f32);
    let layout_path = arg(args, "--layout-pool", "models/layout-human.txt");
    let layout_pool = if layout_mix > 0.0 {
        std::fs::read_to_string(&layout_path)
            .ok()
            .and_then(|t| junqi_ai::load_layout_pool(&t))
            .map(Arc::new)
    } else {
        None
    };
    let cfg = LearnCfg {
        games,
        depth,
        samples,
        every,
        map,
        seed,
        layout_pool,
        layout_mix,
        ..Default::default()
    };
    let t0 = Instant::now();
    let train = selfplay_samples(&cfg, 0, games, |_, _| {});
    let vcfg = LearnCfg {
        games: val_games,
        seed: seed ^ 0x9E37_79B9_7F4A_7C15,
        ..cfg.clone()
    };
    let test = selfplay_samples(&vcfg, 0, val_games, |_, _| {});
    println!(
        "selfplay data: every={} train games={} samples={} val games={} samples={} in {:.2}s",
        every,
        games,
        train.len(),
        val_games,
        test.len(),
        t0.elapsed().as_secs_f64()
    );
    (train, test)
}

fn tensor_x<B: Backend>(samples: &[&Sample], device: &B::Device) -> Tensor<B, 2> {
    let n = samples.len();
    let mut xs = Vec::with_capacity(n * NFEAT);
    for s in samples {
        xs.extend_from_slice(&s.f);
    }
    Tensor::<B, 2>::from_data(TensorData::new(xs, [n, NFEAT]), device)
}

fn tensor_y<B: Backend>(samples: &[&Sample], device: &B::Device) -> Tensor<B, 1, Int> {
    let ys: Vec<i32> = samples.iter().map(|s| s.label as i32 - 1).collect();
    Tensor::<B, 1, Int>::from_data(TensorData::new(ys, [samples.len()]), device)
}

/// Additive logit penalty for masked-out classes: 0 for candidate codes,
/// -10000 otherwise (so the softmax places zero probability on them).
fn tensor_penalty<B: Backend>(samples: &[&Sample], device: &B::Device) -> Tensor<B, 2> {
    let mut vals = Vec::with_capacity(samples.len() * 12);
    for s in samples {
        for j in 0..12 {
            let code = j + 1;
            vals.push(if (s.mask >> code) & 1 != 0 { 0.0f32 } else { -10000.0 });
        }
    }
    Tensor::<B, 2>::from_data(TensorData::new(vals, [samples.len(), 12]), device)
}

fn evaluate<B: Backend>(
    model: &Mlp<B>,
    samples: &[Sample],
    batch: usize,
    device: &B::Device,
) -> (f32, f64) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let batch = batch.max(1);
    let mut ok = 0usize;
    let mut nll = 0.0f64;
    for chunk in samples.chunks(batch) {
        let refs: Vec<&Sample> = chunk.iter().collect();
        let logits = model.forward(tensor_x(&refs, device));
        let vals = logits
            .into_data()
            .to_vec::<f32>()
            .expect("logits to Vec<f32>");
        for (i, s) in chunk.iter().enumerate() {
            let row = &vals[i * 12..(i + 1) * 12];
            // Deployment metric: conditional softmax over the sample's
            // candidate-code mask (class j corresponds to code j + 1).
            let mut best = None;
            let mut max = f32::NEG_INFINITY;
            let mut sum = 0.0f32;
            for j in 0..12 {
                if (s.mask >> (j + 1)) & 1 == 0 {
                    continue;
                }
                if best.map(|b: usize| row[j] > row[b]).unwrap_or(true) {
                    best = Some(j);
                }
                if row[j] > max {
                    max = row[j];
                }
            }
            let sum: f32 = {
                for j in 0..12 {
                    if (s.mask >> (j + 1)) & 1 != 0 {
                        sum += (row[j] - max).exp();
                    }
                }
                sum
            };
            let target = s.label as usize - 1;
            if best == Some(target) {
                ok += 1;
            }
            let logp = row[target] - max - sum.ln();
            nll -= logp as f64;
        }
    }
    (
        ok as f32 / samples.len() as f32,
        nll / samples.len() as f64,
    )
}

fn run<B: AutodiffBackend>(args: &[String], train: &[Sample], test: &[Sample], device: &B::Device) {
    let h1: usize = num(args, "--h1", 128usize);
    let h2: usize = num(args, "--h2", 64usize);
    let epochs: u32 = num(args, "--epochs", 12u32);
    let lr: f64 = num(args, "--lr", 1e-3f64);
    let batch: usize = num(args, "--batch", 512usize);
    let seed: u64 = num(args, "--seed", 20261216u64);
    let eval_samples: usize = num(args, "--eval-samples", 20000usize);
    let eval_batch: usize = num(args, "--eval-batch", 4096usize);
    let eval_slice = &test[..test.len().min(eval_samples)];
    let mut model = Mlp::<B>::new(h1, h2, device);
    let mut optim = AdamConfig::new().init();
    let loss_fn = CrossEntropyLossConfig::new().init(device);
    let mut rng = Rng::new(seed);
    let mut idx: Vec<usize> = (0..train.len()).collect();
    let batch = batch.max(1);
    let conditional = has(args, "--conditional");
    if conditional {
        println!("training objective: conditional softmax over candidate masks");
    }
    let eval_model = arg(args, "--eval-model", "");
    if !eval_model.is_empty() {
        match std::fs::read_to_string(&eval_model)
            .ok()
            .and_then(|t| junqi_ai::BeliefModel::load(&t))
        {
            Some(m) => {
                let (a, n) = junqi_ai::human_belief::eval_samples(&m, eval_slice);
                println!(
                    "eval-model {} subset({}) top1={:.4} nll={:.4}",
                    eval_model,
                    eval_slice.len(),
                    a,
                    n
                );
            }
            None => println!("could not load --eval-model {}", eval_model),
        }
    }
    let (acc0, nll0) = evaluate(&model, eval_slice, eval_batch, device);
    println!(
        "model 48->{}->{}->12 params~{} batches/epoch={} init top1={:.4} nll={:.4}",
        h1,
        h2,
        NFEAT * h1 + h1 + h1 * h2 + h2 + h2 * 12 + 12,
        train.len().div_ceil(batch),
        acc0,
        nll0
    );
    let t_start = Instant::now();
    // Held-out NLL can drift up after a few epochs (the two-player run with a
    // larger net oscillated between 1.180 and 1.193), so keep the best epoch
    // rather than whatever happens to be last.
    let mut best: Option<(f64, Mlp<B>)> = None;
    for epoch in 1..=epochs {
        let t0 = Instant::now();
        rng.shuffle(&mut idx);
        let mut loss_sum = 0.0f32;
        let mut nb = 0usize;
        for chunk in idx.chunks(batch) {
            let refs: Vec<&Sample> = chunk.iter().map(|&i| &train[i]).collect();
            let x = tensor_x(&refs, device);
            let y = tensor_y(&refs, device);
            let mut logits = model.forward(x);
            if conditional {
                logits = logits + tensor_penalty(&refs, device);
            }
            let loss = loss_fn.forward(logits, y);
            let lv = loss
                .clone()
                .into_data()
                .to_vec::<f32>()
                .expect("loss to Vec<f32>")[0];
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(lr, model, grads);
            loss_sum += lv;
            nb += 1;
        }
        let (acc, nll) = evaluate(&model, eval_slice, eval_batch, device);
        if best.as_ref().map(|(b, _)| nll < *b).unwrap_or(true) {
            best = Some((nll, model.clone()));
        }
        println!(
            "epoch {:>3}  loss {:.4}  top1 {:.4}  nll {:.4}  {:.2}s",
            epoch,
            loss_sum / nb.max(1) as f32,
            acc,
            nll,
            t0.elapsed().as_secs_f64()
        );
    }
    let (acc, nll) = evaluate(&model, eval_slice, eval_batch, device);
    let (acc, nll) = match best {
        Some((bnll, bm)) if bnll < nll => {
            println!("keeping the best held-out epoch (nll {:.4} vs {:.4})", bnll, nll);
            let (a, n) = evaluate(&bm, eval_slice, eval_batch, device);
            model = bm;
            (a, n)
        }
        _ => (acc, nll),
    };
    let save = arg(args, "--save", "");
    if !save.is_empty() {
        let out = export::to_belief_model(&model, h1, h2);
        std::fs::write(&save, out.save()).expect("write belief model");
        println!("saved model to {} ({} weights)", save, out.num_weights());
        if let Some(loaded) = junqi_ai::BeliefModel::load(&std::fs::read_to_string(&save).unwrap()) {
            let (la, ln) = junqi_ai::human_belief::eval_samples(&loaded, eval_slice);
            println!("exported-model check: top1={:.4} nll={:.4}", la, ln);
        }
    }
    if has(args, "--eval-all") && eval_slice.len() < test.len() {
        let (af, nf) = evaluate(&model, test, eval_batch, device);
        println!(
            "final  subset top1={:.4} nll={:.4}  full({}) top1={:.4} nll={:.4}  total {:.2}s",
            acc,
            nll,
            test.len(),
            af,
            nf,
            t_start.elapsed().as_secs_f64()
        );
    } else {
        println!(
            "final  top1={:.4} nll={:.4}  total {:.2}s",
            acc,
            nll,
            t_start.elapsed().as_secs_f64()
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let source = arg(&args, "--source", "human");
    let (train, test) = match source.as_str() {
        "human" => load_human(&args),
        "selfplay" => load_selfplay(&args),
        other => panic!("unknown --source {} (use human or selfplay)", other),
    };
    // Default to CPU: on this machine the small MLP is faster on Burn/NdArray
    // than on WGPU/Metal. `--backend gpu` remains available for integrated
    // GPUs on other machines (Intel/AMD via Vulkan, Apple via Metal).
    let backend = arg(&args, "--backend", "cpu");
    match backend.as_str() {
        "gpu" | "wgpu" => {
            let device = WgpuDevice::default();
            println!("backend=wgpu (integrated GPU/Metal)");
            run::<Autodiff<Wgpu>>(&args, &train, &test, &device);
        }
        "cpu" | "ndarray" => {
            let device = Default::default();
            println!("backend=ndarray (CPU)");
            run::<Autodiff<NdArray>>(&args, &train, &test, &device);
        }
        other => panic!("unknown --backend {} (use gpu or cpu)", other),
    }
}
