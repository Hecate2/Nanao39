//! Board Transformer belief model (DeepJunqi-style), trained on self-play
//! positions: one token per square, full self-attention across the board, a
//! 13-way belief head per hidden square masked by that square's candidate set.
//!
//! The per-piece MLP in `junqi-ai` reads one piece at a time; this model can use
//! the rest of the board ("only one of these two squares can be the commander").
//! First milestone: beat the per-piece model on held-out masked top-1 / NLL.

use std::time::Instant;

use burn::backend::{wgpu::WgpuDevice, Autodiff, NdArray, Wgpu};
use burn::module::{AutodiffModule, Module};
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
    fn new(
        n: usize,
        d: usize,
        d_ff: usize,
        heads: usize,
        layers: usize,
        dropout: f64,
        norm_first: bool,
        device: &B::Device,
    ) -> Self {
        let pos = burn::module::Param::from_tensor(Tensor::<B, 2>::zeros([n, d], device));
        Self {
            embed: LinearConfig::new(BTOK, d).init(device),
            pos,
            enc: TransformerEncoderConfig::new(d, d_ff, heads, layers)
                .with_dropout(dropout)
                .with_norm_first(norm_first)
                .init(device),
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

/// Joint (per-seat piece pool) error of one belief model.
///
/// Top-1 accuracy scores each square alone. What the sampler actually needs is
/// a *set* of identities that fits each seat's remaining pieces, so this
/// accumulates, per sample and seat, the expected count of every code against
/// the truth: `l1` sums |E[c] - T[c]| (0 is a perfectly calibrated pool),
/// `over` only the excess (claiming more pieces of a code than the seat owns)
/// and `recall` the expected mass placed on codes the seat really holds.
#[derive(Default, Clone, Copy)]
struct Joint {
    l1: f64,
    over: f64,
    recall: f64,
    seats: f64,
}

impl Joint {
    fn add(&mut self, s: &BoardSample, p: &[f32]) {
        for seat in 0..4u8 {
            let mut expect = [0.0f64; NUM_CODES];
            let mut truth = [0.0f64; NUM_CODES];
            let mut any = false;
            for sq in 0..s.n {
                if s.owner[sq] != seat || s.label[sq] < 0 {
                    continue;
                }
                any = true;
                for c in 1..NUM_CODES {
                    expect[c] += p[sq * NUM_CODES + c] as f64;
                }
                truth[s.label[sq] as usize] += 1.0;
            }
            if !any {
                continue;
            }
            let mut l1 = 0.0;
            let mut over = 0.0;
            let mut hit = 0.0;
            for c in 1..NUM_CODES {
                l1 += (expect[c] - truth[c]).abs();
                over += (expect[c] - truth[c]).max(0.0);
                if truth[c] > 0.0 {
                    hit += expect[c].min(truth[c]);
                }
            }
            self.l1 += l1;
            self.over += over;
            self.recall += hit / truth.iter().sum::<f64>().max(1.0);
            self.seats += 1.0;
        }
    }

    fn show(&self) -> String {
        let k = self.seats.max(1.0);
        format!(
            "l1 {:.3} over {:.3} recall {:.3}",
            self.l1 / k,
            self.over / k,
            self.recall / k
        )
    }
}

/// Iterative proportional fitting of one sample's posteriors against each
/// seat's remaining piece pool. Same correction as `balance_counts` in the
/// bot: a code's column is scaled down to its capacity, the row is
/// renormalised, repeat. `cap` only upper-bounds (pieces that died unseen
/// cannot be subtracted), so this never inflates a code.
fn balance(s: &BoardSample, p: &mut [f32]) {
    for _ in 0..8 {
        let mut used = [[0.0f32; NUM_CODES]; 4];
        for sq in 0..s.n {
            if s.label[sq] < 0 {
                continue;
            }
            let o = s.owner[sq] as usize;
            if o >= 4 {
                continue;
            }
            for c in 1..NUM_CODES {
                used[o][c] += p[sq * NUM_CODES + c];
            }
        }
        for sq in 0..s.n {
            if s.label[sq] < 0 {
                continue;
            }
            let o = s.owner[sq] as usize;
            if o >= 4 {
                continue;
            }
            let mut sum = 0.0f32;
            for c in 1..NUM_CODES {
                let cap = s.pool[o][c] as f32;
                let u = used[o][c];
                if u > cap && u > 0.0 {
                    p[sq * NUM_CODES + c] *= cap / u;
                }
                sum += p[sq * NUM_CODES + c];
            }
            if sum > 0.0 {
                for c in 1..NUM_CODES {
                    p[sq * NUM_CODES + c] /= sum;
                }
            }
        }
    }
}

/// Per-piece MLP baseline on the same held-out samples: features are slices of
/// the board token, the mask is the one stored with the sample, so the only
/// difference to the board model is that this one reads a single square.
fn eval_per_piece(data: &[BoardSample], path: &str) -> Option<(f32, f32, Joint, Joint)> {
    let text = std::fs::read_to_string(path).ok()?;
    let model = junqi_ai::BeliefModel::load(&text)?;
    let (mut ok, mut nll, mut total) = (0usize, 0.0f64, 0usize);
    let (mut raw, mut bal) = (Joint::default(), Joint::default());
    let mut p = vec![0.0f32; NUM_CODES];
    for s in data {
        let mut row = vec![0.0f32; s.n * NUM_CODES];
        for sq in 0..s.n {
            if s.label[sq] < 0 {
                continue;
            }
            let f: [f32; junqi_ai::NFEAT] = s.tok
                [sq * BTOK + 34..sq * BTOK + 34 + junqi_ai::NFEAT]
                .try_into()
                .unwrap();
            let mut mask = 0u16;
            for c in 1..NUM_CODES {
                if s.mask[sq * NUM_CODES + c] != 0 {
                    mask |= 1 << c;
                }
            }
            p.copy_from_slice(&model.posterior_mask(&f, mask));
            row[sq * NUM_CODES..(sq + 1) * NUM_CODES].copy_from_slice(&p);
            total += 1;
            let mut best = 1usize;
            let mut bestv = f32::NEG_INFINITY;
            for c in 1..NUM_CODES {
                if p[c] > bestv {
                    bestv = p[c];
                    best = c;
                }
            }
            ok += (best == s.label[sq] as usize) as usize;
            nll -= (p[s.label[sq] as usize] as f64).max(1e-9).ln();
        }
        raw.add(s, &row);
        let mut rounded = row.clone();
        balance(s, &mut rounded);
        bal.add(s, &rounded);
    }
    let (k, n) = (total.max(1) as f32, total.max(1) as f64);
    Some((ok as f32 / k, (nll / n) as f32, raw, bal))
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
) -> (f32, f32, Joint, Joint) {
    if data.is_empty() {
        return (0.0, 0.0, Joint::default(), Joint::default());
    }
    let mut ok = 0usize;
    let mut nll = 0.0f64;
    let mut total = 0usize;
    let (mut raw, mut bal) = (Joint::default(), Joint::default());
    let mut row = vec![0.0f32; n * NUM_CODES];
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
        for (r, &i) in idx.iter().enumerate() {
            for v in row.iter_mut() {
                *v = 0.0;
            }
            let off = r * n * NUM_CODES;
            for sq in 0..n {
                for c in 1..NUM_CODES {
                    row[sq * NUM_CODES + c] = probs[off + sq * NUM_CODES + c].exp();
                }
            }
            raw.add(&data[i], &row);
            balance(&data[i], &mut row);
            bal.add(&data[i], &row);
        }
        start = end;
    }
    if total == 0 {
        return (0.0, 0.0, raw, bal);
    }
    (ok as f32 / total as f32, (nll / total as f64) as f32, raw, bal)
}

fn put1<B: Backend, W: std::io::Write>(w: &mut W, t: Tensor<B, 1>) -> std::io::Result<()> {
    let v: Vec<f32> = t.into_data().to_vec().expect("f32 weights");
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            write!(w, " ")?;
        }
        write!(w, "{:.6}", x)?;
    }
    writeln!(w)
}

fn put2<B: Backend, W: std::io::Write>(w: &mut W, t: Tensor<B, 2>) -> std::io::Result<()> {
    let [a, b] = t.dims();
    put1(w, t.reshape([a * b]))
}

/// Flat text export read by `junqi_ai::BoardModel`.
fn save<B: Backend>(
    model: &BoardNet<B>,
    path: &str,
    n: usize,
    d: usize,
    layers: usize,
    heads: usize,
    d_ff: usize,
    norm_first: bool,
) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    writeln!(
        f,
        "board2 {} {} {} {} {} {} {}",
        n,
        BTOK,
        d,
        layers,
        heads,
        d_ff,
        norm_first as u8
    )?;
    put2(&mut f, model.pos.val())?;
    put2(&mut f, model.embed.weight.val())?;
    put1(&mut f, model.embed.bias.as_ref().expect("embed bias").val())?;
    for l in model.enc.layers.iter() {
        put1(&mut f, l.norm_1.gamma.val())?;
        put1(&mut f, l.norm_1.beta.as_ref().expect("beta").val())?;
        for lin in [&l.mha.query, &l.mha.key, &l.mha.value, &l.mha.output] {
            put2(&mut f, lin.weight.val())?;
            put1(&mut f, lin.bias.as_ref().expect("bias").val())?;
        }
        put2(&mut f, l.pwff.linear_inner.weight.val())?;
        put1(&mut f, l.pwff.linear_inner.bias.as_ref().expect("bias").val())?;
        put2(&mut f, l.pwff.linear_outer.weight.val())?;
        put1(&mut f, l.pwff.linear_outer.bias.as_ref().expect("bias").val())?;
        put1(&mut f, l.norm_2.gamma.val())?;
        put1(&mut f, l.norm_2.beta.as_ref().expect("beta").val())?;
    }
    put2(&mut f, model.head.weight.val())?;
    put1(&mut f, model.head.bias.as_ref().expect("bias").val())?;
    f.flush()
}

/// Check the exported file against the trained graph on a few positions. The
/// two implementations are independent (Burn vs plain loops), so this catches
/// a mis-ordered tensor or a wrong residual order before it silently becomes
/// the belief prior of the search.
fn verify<B: Backend>(
    model: &BoardNet<B>,
    data: &[BoardSample],
    n: usize,
    path: &str,
    device: &B::Device,
) {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(_) => return,
    };
    let rm = match junqi_ai::BoardModel::load(&text) {
        Some(m) => m,
        None => {
            println!("verify {}: cannot parse the exported file", path);
            return;
        }
    };
    let take = data.len().min(4);
    if take == 0 {
        return;
    }
    let idx: Vec<usize> = (0..take).collect();
    let bt = make_batch(data, &idx, n);
    let x = Tensor::<B, 3>::from_data(TensorData::new(bt.x, [take, n, BTOK]), device);
    let logits = model
        .forward(x.clone())
        .into_data()
        .to_vec::<f32>()
        .expect("logits");
    let mut worst = 0.0f32;
    let mut where_ = (0usize, 0usize, 0usize);
    for (k, &i) in idx.iter().enumerate() {
        let r = rm.logits(&data[i].tok);
        for (p, (a, b)) in logits[k * n * NUM_CODES..(k + 1) * n * NUM_CODES]
            .iter()
            .zip(r.iter())
            .enumerate()
        {
            let d = (a - b).abs();
            if d > worst {
                worst = d;
                where_ = (k, p / NUM_CODES, p % NUM_CODES);
            }
        }
    }
    println!(
        "verify {}: {} positions, max |burn - rust| = {:.5} at sample {} square {} code {}",
        path, take, worst, where_.0, where_.1, where_.2
    );
    if worst >= 0.05 {
        println!(
            "  burn {:?}",
            &logits[..NUM_CODES]
        );
        println!("  rust {:?}", &rm.logits(&data[0].tok)[..NUM_CODES]);
    }
    assert!(worst < 0.05, "exported weights disagree with the trained model");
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
    let dropout: f64 = num(args, "--dropout", 0.1f64);
    let wd: f64 = num(args, "--wd", 0.0f64);
    let norm_first = args.iter().any(|a| a == "--pre");
    if test.len() > limit / 5 {
        test.truncate(limit / 5);
    }
    println!(
        "board transformer n={} d={} layers={} heads={} ff={} dropout={} pre={} wd={} chunk={} games/epoch test={}",
        n, d, layers, heads, d_ff, dropout, norm_first, wd, chunk_games, test.len()
    );
    let mut model = BoardNet::<B>::new(n, d, d_ff, heads, layers, dropout, norm_first, &device);
    let mut optim = AdamConfig::new();
    if wd > 0.0 {
        optim = optim.with_weight_decay(Some(burn::optim::decay::WeightDecayConfig::new(wd as f32)));
    }
    let mut optim = optim.init();
    let mut rng = junqi_core::Rng::new(20261216);
    // Validation NLL turns up after a few epochs on the four-player map (more
    // fresh data per epoch still overfits the fixed validation set), so the run
    // keeps the best epoch instead of the last one.
    let mut best: Option<(f32, BoardNet<B>)> = None;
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
        let t_gen = Instant::now();
        let mut train = collect_board(&gcfg, 0, chunk_games);
        if train.len() > limit {
            train.truncate(limit);
        }
        let data_s = t_gen.elapsed().as_secs_f64();
        let mut order: Vec<usize> = (0..train.len()).collect();
        rng.shuffle(&mut order);
        let mut loss_sum = 0.0f32;
        let mut reads = 0usize;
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
            // Reading the loss forces a device sync; sample it sparingly.
            if nb % 10 == 0 {
                let lv = loss.clone().into_data().to_vec::<f32>().expect("loss")[0];
                loss_sum += lv;
                reads += 1;
            }
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(lr as f64, model, grads);
            nb += 1;
        }
        let train_s = t_gen.elapsed().as_secs_f64() - data_s;
        // Held-out numbers must not run through dropout, which Burn enables
        // whenever the backend is in autodiff mode: evaluate the plain module.
        let valid = model.valid();
        let (acc, nll, jraw, jbal) = evaluate(&valid, &test, n, batch, &device);
        if best.as_ref().map(|(b, _)| nll < *b).unwrap_or(true) {
            best = Some((nll, model.clone()));
        }
        println!(
            "epoch {:>2}  loss {:.4}  top1 {:.4}  nll {:.4}  joint[{} | bal {}]  {:.1}s (data {:.1} train {:.1})",
            epoch,
            loss_sum / reads.max(1) as f32,
            acc,
            nll,
            jraw.show(),
            jbal.show(),
            t0.elapsed().as_secs_f64() / epoch as f64,
            data_s,
            train_s
        );
    }
    if let Some((nll, m)) = best {
        println!("keeping the best held-out epoch (nll {:.4})", nll);
        model = m;
    }
    // Per-piece baseline on the same held-out samples: the deployed model and
    // the same balancing pass, so the only variable is board context.
    let path = arg(args, "--mlp", "models/belief-cond-two.txt");
    match eval_per_piece(&test, &path) {
        Some((acc, nll, jraw, jbal)) => println!(
            "per-piece {}  top1 {:.4}  nll {:.4}  joint[{} | bal {}]",
            path,
            acc,
            nll,
            jraw.show(),
            jbal.show()
        ),
        None => println!("per-piece model {} unavailable", path),
    }
    let save_path = arg(args, "--save", "");
    if !save_path.is_empty() {
        let valid = model.valid();
        match save(&valid, &save_path, n, d, layers, heads, d_ff, norm_first) {
            Ok(()) => {
                println!("saved {}", save_path);
                verify(&valid, &test, n, &save_path, &device);
            }
            Err(e) => println!("cannot write {}: {}", save_path, e),
        }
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
    let layout_mix: f32 = num(&args, "--layout-mix", 0.0f32);
    let layout_path = arg(&args, "--layout-pool", "models/layout-human.txt");
    let layout_pool = if layout_mix > 0.0 {
        std::fs::read_to_string(&layout_path)
            .ok()
            .and_then(|t| junqi_ai::load_layout_pool(&t))
            .map(std::sync::Arc::new)
    } else {
        None
    };
    if layout_mix > 0.0 && layout_pool.is_none() {
        eprintln!("cannot load layout pool {}", layout_path);
    }
    let cfg = LearnCfg {
        games,
        every,
        depth,
        samples,
        map,
        seed: 20261216,
        layout_pool,
        layout_mix,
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
