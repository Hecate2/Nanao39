//! Sequence belief models (MLP baseline, GRU, LSTM, Transformer) trained with
//! Burn on public move-trail tokens. Supports human records and four-player
//! self-play, CPU (NdArray) and integrated GPU (WGPU).

use std::sync::Arc;
use std::time::Instant;

use burn::backend::{wgpu::WgpuDevice, Autodiff, NdArray, Wgpu};
use burn::module::{AutodiffModule, Module};
use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput};
use burn::nn::{Linear, LinearConfig, Lstm, LstmConfig};
use burn::optim::{AdamConfig, GradientsParams, Optimizer};
use burn::tensor::activation::{relu, sigmoid, tanh};
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::{Int, Tensor, TensorData};

use junqi_ai::eval::progress;
use junqi_ai::{features, Bot, LearnCfg, PimcBot, Weights, NFEAT};
use junqi_core::*;

const SEQ_T: usize = 12;
const SEQ_F: usize = 16;

#[derive(Clone)]
struct SeqSample {
    f: [f32; NFEAT],
    seq: [[f32; SEQ_F]; SEQ_T],
    len: u8,
    label: u8,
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

fn manhattan(g: &Game, a: u32, b: u32) -> f32 {
    let (ax, ay) = (g.b.x[a as usize] as i32, g.b.y[a as usize] as i32);
    let (bx, by) = (g.b.x[b as usize] as i32, g.b.y[b as usize] as i32);
    ((ax - bx).abs() + (ay - by).abs()) as f32
}

fn hop_len(g: &Game, from: u32, to: u32) -> f32 {
    let mut best = manhattan(g, from, to);
    for &(la, pa) in &g.b.lines_of[from as usize] {
        for &(lb, pb) in &g.b.lines_of[to as usize] {
            if la == lb {
                let d = (pa as i32 - pb as i32).abs() as f32;
                if d > best {
                    best = d;
                }
            }
        }
    }
    best
}

fn local_col(b: &Board, node: u32) -> usize {
    let h = b.home[node as usize];
    if h < 0 {
        0
    } else {
        (((node as i32 - b.camp_base[h as usize]) % 5) + 1) as usize
    }
}

fn move_token(g: &Game, owner: u8, from: u32, to: u32, ply: u32, fight: Fight) -> [f32; SEQ_F] {
    let mut t = [0.0f32; SEQ_F];
    let mo = ply.max(1) as f32;
    let pr_from = progress(g, owner, from as usize);
    let pr_to = progress(g, owner, to as usize);
    t[0] = 1.0;
    t[1] = g.b.local_row(from) as f32 / 6.0;
    t[2] = g.b.local_row(to) as f32 / 6.0;
    t[3] = local_col(&g.b, from) as f32 / 5.0;
    t[4] = local_col(&g.b, to) as f32 / 5.0;
    t[5] = (manhattan(g, from, to) / 8.0).min(1.0);
    t[6] = (g.b.on_rail(from) || g.b.on_rail(to)) as u8 as f32;
    t[7] = (g.b.nk[to as usize] == NodeKind::Camp) as u8 as f32;
    t[8] = (g.b.home[to as usize] < 0) as u8 as f32;
    t[9] = ((pr_to - pr_from) / 12.0).clamp(-1.0, 1.0);
    t[10] = (fight == Fight::AttackerWins) as u8 as f32;
    t[11] = (ply as f32 / mo).clamp(0.0, 1.0);
    t[12] = g.b.is_engineer_only_move(from, to) as u8 as f32;
    t[13] = (hop_len(g, from, to) / 8.0).min(1.0);
    t
}

fn survive_token(g: &Game, owner: u8, node: u32, ply: u32) -> [f32; SEQ_F] {
    let mut t = [0.0f32; SEQ_F];
    t[0] = 0.5;
    let r = g.b.local_row(node) as f32 / 6.0;
    let c = local_col(&g.b, node) as f32 / 5.0;
    t[1] = r;
    t2_3(&mut t, r, c);
    t[9] = progress(g, owner, node as usize) / 12.0;
    t[10] = 0.5;
    t[11] = (ply as f32 / g.ply.max(1) as f32).clamp(0.0, 1.0);
    t
}

fn t2_3(t: &mut [f32; SEQ_F], r: f32, c: f32) {
    t[2] = r;
    t[4] = c;
}

fn piece_seq(g: &Game, owner: u8, node: u32) -> (Vec<[f32; SEQ_F]>, [f32; NFEAT]) {
    let mut start = node;
    let mut limit = g.history.len();
    loop {
        let mut prev = None;
        for idx in (0..limit).rev() {
            let h = &g.history[idx];
            if h.player == owner
                && h.to == start
                && h.from != start
                && matches!(h.fight, Fight::Moved | Fight::AttackerWins)
            {
                prev = Some((h.from, idx));
                break;
            }
        }
        match prev {
            Some((from, idx)) => {
                start = from;
                limit = idx;
            }
            None => break,
        }
    }
    let mut pos = start;
    let mut toks: Vec<[f32; SEQ_F]> = Vec::new();
    for (idx, h) in g.history.iter().enumerate() {
        if h.player == owner && h.from == pos && h.from != h.to {
            match h.fight {
                Fight::Moved | Fight::AttackerWins => {
                    toks.push(move_token(g, owner, pos, h.to, (idx + 1) as u32, h.fight));
                    pos = h.to;
                }
                _ => break,
            }
        } else if h.player != owner
            && h.to == pos
            && h.def_owner == owner
            && g.teams[h.player as usize] != g.teams[owner as usize]
        {
            if h.fight == Fight::DefenderWins {
                toks.push(survive_token(g, owner, pos, (idx + 1) as u32));
            } else if matches!(h.fight, Fight::BothDie | Fight::AttackerWins) {
                break;
            }
        }
    }
    if toks.len() > SEQ_T {
        let drop = toks.len() - SEQ_T;
        toks.drain(0..drop);
    }
    let len = toks.len();
    for (k, t) in toks.iter_mut().enumerate() {
        let a = k as f32 * std::f32::consts::PI / SEQ_T as f32;
        t[14] = a.sin();
        t[15] = a.cos();
    }
    let _ = len;
    (toks, features(g, owner, node))
}

fn collect_seq_present(g: &Game, out: &mut Vec<SeqSample>) {
    for p in 0..4u8 {
        if !g.seats[p as usize] {
            continue;
        }
        for i in 0..g.b.n {
            if g.owner[i] != p {
                continue;
            }
            let code = g.code[i];
            if code == EMPTY || code == FLAG {
                continue;
            }
            let (toks, f) = piece_seq(g, p, i as u32);
            let mut seq = [[0.0f32; SEQ_F]; SEQ_T];
            for (k, t) in toks.iter().enumerate().take(SEQ_T) {
                seq[k] = *t;
            }
            out.push(SeqSample {
                f,
                seq,
                len: toks.len().min(SEQ_T) as u8,
                label: code,
            });
        }
    }
}

fn load_human(args: &[String]) -> (Vec<SeqSample>, Vec<SeqSample>) {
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
        if let Ok(r) = HumanRecord::parse(&bytes) {
            records.push(r);
        }
    }
    let split: usize = num(args, "--split", 5usize);
    let mut train_recs = Vec::new();
    let mut test_recs = Vec::new();
    for (i, rec) in records.into_iter().enumerate() {
        if i % split.max(1) == 0 {
            test_recs.push(rec);
        } else {
            train_recs.push(rec);
        }
    }
    let max_games: usize = num(args, "--max-games", 200usize);
    if max_games > 0 {
        train_recs.truncate(max_games);
    }
    let every: u32 = num(args, "--every", 10u32).max(1);
    let board = Arc::new(Board::new(MapKind::Four));
    let collect = |recs: &[HumanRecord]| -> Vec<SeqSample> {
        let mut out = Vec::new();
        for rec in recs {
            let mut g = Game::with_seats(board.clone(), Visibility::Dark, [true; 4]);
            let mut last = u32::MAX;
            let res = rec.drive_game(&mut g, |g, _, _| {
                if g.ply % every == 0 && g.ply != last {
                    collect_seq_present(g, &mut out);
                    last = g.ply;
                }
            });
            if res.is_ok() && g.ply > 0 && g.ply != last {
                collect_seq_present(&g, &mut out);
            }
        }
        out
    };
    let t0 = Instant::now();
    let train = collect(&train_recs);
    let test = collect(&test_recs);
    println!(
        "human seq data: train games={} samples={} test games={} samples={} in {:.2}s",
        train_recs.len(),
        train.len(),
        test_recs.len(),
        test.len(),
        t0.elapsed().as_secs_f64()
    );
    (train, test)
}

fn selfplay_one_seq(
    cfg: &LearnCfg,
    board: &Arc<Board>,
    w: &Weights,
    gi: u32,
) -> Vec<SeqSample> {
    let mut rng = Rng::new(cfg.seed + gi as u64 * 104729);
    let mut g = Game::with_seats(board.clone(), Visibility::Dark, [true; 4]);
    let mut bots: [Option<PimcBot>; 4] = std::array::from_fn(|p| {
        let off = match p {
            0 => 0,
            1 => 500,
            2 => 999,
            _ => 1500,
        };
        let mut bot = PimcBot::new(
            cfg.seed + gi as u64 + off,
            w.clone(),
            cfg.depth,
            cfg.samples,
        );
        bot.threads = 1;
        Some(bot)
    });
    for p in 0..4usize {
        if let Some(bot) = bots[p].as_mut() {
            let layout = bot.layout(board, p as u8, &mut rng);
            for &(n, c) in &layout {
                g.force_place(p as u8, n, c);
            }
        }
    }
    let mut out = Vec::new();
    while g.status == Status::Playing && g.ply < cfg.max_ply {
        if cfg.every > 0 && g.ply % cfg.every == 0 {
            collect_seq_present(&g, &mut out);
        }
        let seat = g.turn as usize;
        let Some(bot) = bots[seat].as_mut() else {
            break;
        };
        match bot.choose(&g, seat as u8) {
            Some(m) => {
                let _ = g.apply(m);
            }
            None => break,
        }
    }
    if g.status != Status::Playing {
        collect_seq_present(&g, &mut out);
    }
    out
}

fn load_selfplay(args: &[String]) -> (Vec<SeqSample>, Vec<SeqSample>) {
    let games: u32 = num(args, "--games", 8000u32);
    let val_games: u32 = num(args, "--val-games", 500u32);
    let seed: u64 = num(args, "--seed", 20261216u64);
    let depth: u32 = num(args, "--depth", 1u32);
    let samples: u32 = num(args, "--samples", 2u32);
    let every: u32 = num(args, "--every", 0u32);
    let cfg = LearnCfg {
        games,
        depth,
        samples,
        every,
        map: MapKind::Four,
        seed,
        ..Default::default()
    };
    let board = Arc::new(Board::new(MapKind::Four));
    let w = Weights::default();
    let collect = |cfg: &LearnCfg, n: u32| -> Vec<SeqSample> {
        let threads = thread_count(cfg.games, n);
        let next = std::sync::atomic::AtomicU32::new(0);
        let part: Vec<(u32, Vec<SeqSample>)> = std::thread::scope(|sc| {
            let mut hs = Vec::new();
            for _ in 0..threads {
                let board = board.clone();
                let w = w.clone();
                let next = &next;
                hs.push(sc.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let gi = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if gi >= n {
                            break;
                        }
                        local.push((gi, selfplay_one_seq(cfg, &board, &w, gi)));
                    }
                    local
                }));
            }
            let mut all = Vec::new();
            for h in hs {
                all.extend(h.join().expect("seq selfplay worker"));
            }
            all
        });
        let mut all = part;
        all.sort_by_key(|(gi, _)| *gi);
        all.into_iter().flat_map(|(_, v)| v).collect()
    };
    let t0 = Instant::now();
    let train = collect(&cfg, games);
    let vcfg = LearnCfg {
        games: val_games,
        seed: seed ^ 0x9E37_79B9_7F4A_7C15,
        ..cfg.clone()
    };
    let test = collect(&vcfg, val_games);
    println!(
        "selfplay seq data: every={} train games={} samples={} val games={} samples={} in {:.2}s",
        every,
        games,
        train.len(),
        val_games,
        test.len(),
        t0.elapsed().as_secs_f64()
    );
    (train, test)
}

fn thread_count(a: u32, b: u32) -> usize {
    (a.max(b) as usize).min(14).max(1)
}

struct Batch<B: Backend> {
    x: Tensor<B, 2>,
    seq: Tensor<B, 3>,
    mask: Tensor<B, 2>,
}

fn make_batch<B: Backend>(samples: &[&SeqSample], device: &B::Device) -> Batch<B> {
    let n = samples.len();
    let mut xs = Vec::with_capacity(n * NFEAT);
    let mut seqs = Vec::with_capacity(n * SEQ_T * SEQ_F);
    let mut masks = Vec::with_capacity(n * SEQ_T);
    for s in samples {
        xs.extend_from_slice(&s.f);
        for t in 0..SEQ_T {
            seqs.extend_from_slice(&s.seq[t]);
            masks.push(if (t as u8) < s.len.max(1) { 1.0 } else { 0.0 });
        }
    }
    Batch {
        x: Tensor::<B, 2>::from_data(TensorData::new(xs, [n, NFEAT]), device),
        seq: Tensor::<B, 3>::from_data(TensorData::new(seqs, [n, SEQ_T, SEQ_F]), device),
        mask: Tensor::<B, 2>::from_data(TensorData::new(masks, [n, SEQ_T]), device),
    }
}

fn tensor_y<B: Backend>(samples: &[&SeqSample], device: &B::Device) -> Tensor<B, 1, Int> {
    let ys: Vec<i32> = samples.iter().map(|s| s.label as i32 - 1).collect();
    Tensor::<B, 1, Int>::from_data(TensorData::new(ys, [samples.len()]), device)
}

fn masked_mean<B: Backend>(out: Tensor<B, 3>, mask: &Tensor<B, 2>) -> Tensor<B, 2> {
    let m = mask.clone().unsqueeze_dim::<3>(2);
    let sum = (out * m.clone()).sum_dim(1);
    let denom = m.sum_dim(1) + 1e-6;
    (sum / denom).squeeze_dim::<2>(1)
}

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
    fn forward(&self, b: &Batch<B>) -> Tensor<B, 2> {
        let x = relu(self.l1.forward(b.x.clone()));
        let x = relu(self.l2.forward(x));
        self.out.forward(x)
    }
}

#[derive(Module, Debug)]
struct LstmNet<B: Backend> {
    rnn: Lstm<B>,
    h1: Linear<B>,
    h2: Linear<B>,
}
impl<B: Backend> LstmNet<B> {
    fn new(hidden: usize, head: usize, device: &B::Device) -> Self {
        Self {
            rnn: LstmConfig::new(SEQ_F, hidden, true).init(device),
            h1: LinearConfig::new(NFEAT + hidden, head).init(device),
            h2: LinearConfig::new(head, 12).init(device),
        }
    }
    fn forward(&self, b: &Batch<B>) -> Tensor<B, 2> {
        let (out, _) = self.rnn.forward(b.seq.clone(), None::<burn::nn::LstmState<B, 2>>);
        let pooled = masked_mean(out, &b.mask);
        let h = Tensor::cat(vec![b.x.clone(), pooled], 1);
        self.h2.forward(relu(self.h1.forward(h)))
    }
}

#[derive(Module, Debug)]
struct RnnNet<B: Backend> {
    wx: Linear<B>,
    wh: Linear<B>,
    h1: Linear<B>,
    h2: Linear<B>,
    hidden: usize,
}
impl<B: Backend> RnnNet<B> {
    fn new(hidden: usize, head: usize, device: &B::Device) -> Self {
        Self {
            wx: LinearConfig::new(SEQ_F, hidden).init(device),
            wh: LinearConfig::new(hidden, hidden).init(device),
            h1: LinearConfig::new(NFEAT + hidden, head).init(device),
            h2: LinearConfig::new(head, 12).init(device),
            hidden,
        }
    }
    fn forward(&self, b: &Batch<B>) -> Tensor<B, 2> {
        let [n, t, _] = b.seq.dims();
        let device = b.seq.device();
        let mut h = Tensor::zeros([n, self.hidden], &device);
        let mut acc = Tensor::zeros([n, self.hidden], &device);
        for step in 0..t {
            let xt = b.seq.clone().slice([0..n, step..step + 1, 0..SEQ_F]).squeeze_dim::<2>(1);
            h = relu(self.wx.forward(xt) + self.wh.forward(h));
            let m = b.mask.clone().slice([0..n, step..step + 1]);
            acc = acc + h.clone() * m;
        }
        let denom = b.mask.clone().sum_dim(1) + 1e-6;
        let pooled = acc / denom;
        let h = Tensor::cat(vec![b.x.clone(), pooled], 1);
        self.h2.forward(relu(self.h1.forward(h)))
    }
}

#[derive(Module, Debug)]
struct GruNet<B: Backend> {
    wxz: Linear<B>,
    whz: Linear<B>,
    wxr: Linear<B>,
    whr: Linear<B>,
    wxn: Linear<B>,
    whn: Linear<B>,
    h1: Linear<B>,
    h2: Linear<B>,
    hidden: usize,
}
impl<B: Backend> GruNet<B> {
    fn new(hidden: usize, head: usize, device: &B::Device) -> Self {
        let lin_h = || LinearConfig::new(hidden, hidden).init(device);
        Self {
            wxz: LinearConfig::new(SEQ_F, hidden).init(device),
            whz: lin_h(),
            wxr: LinearConfig::new(SEQ_F, hidden).init(device),
            whr: lin_h(),
            wxn: LinearConfig::new(SEQ_F, hidden).init(device),
            whn: lin_h(),
            h1: LinearConfig::new(NFEAT + hidden, head).init(device),
            h2: LinearConfig::new(head, 12).init(device),
            hidden,
        }
    }
    fn forward(&self, b: &Batch<B>) -> Tensor<B, 2> {
        let [n, t, _] = b.seq.dims();
        let device = b.seq.device();
        let mut h = Tensor::zeros([n, self.hidden], &device);
        let mut acc = Tensor::zeros([n, self.hidden], &device);
        for step in 0..t {
            let xt = b.seq.clone().slice([0..n, step..step + 1, 0..SEQ_F]).squeeze_dim::<2>(1);
            let z = sigmoid(self.wxz.forward(xt.clone()) + self.whz.forward(h.clone()));
            let r = sigmoid(self.wxr.forward(xt.clone()) + self.whr.forward(h.clone()));
            let cand = tanh(self.wxn.forward(xt) + r * self.whn.forward(h.clone()));
            h = cand.clone() + z.clone() * (h - cand);
            let m = b.mask.clone().slice([0..n, step..step + 1]);
            acc = acc + h.clone() * m;
        }
        let denom = b.mask.clone().sum_dim(1) + 1e-6;
        let pooled = acc / denom;
        let h = Tensor::cat(vec![b.x.clone(), pooled], 1);
        self.h2.forward(relu(self.h1.forward(h)))
    }
}

#[derive(Module, Debug)]
struct TrNet<B: Backend> {
    embed: Linear<B>,
    enc: TransformerEncoder<B>,
    h1: Linear<B>,
    h2: Linear<B>,
    d_model: usize,
}
impl<B: Backend> TrNet<B> {
    fn new(d_model: usize, d_ff: usize, heads: usize, layers: usize, head: usize, device: &B::Device) -> Self {
        Self {
            embed: LinearConfig::new(SEQ_F, d_model).init(device),
            enc: TransformerEncoderConfig::new(d_model, d_ff, heads, layers)
                .with_dropout(0.0)
                .init(device),
            h1: LinearConfig::new(NFEAT + d_model, head).init(device),
            h2: LinearConfig::new(head, 12).init(device),
            d_model,
        }
    }
    fn forward(&self, b: &Batch<B>) -> Tensor<B, 2> {
        let x = self.embed.forward(b.seq.clone());
        let pad = b.mask.clone().equal_elem(0.0);
        let out = self.enc.forward(TransformerEncoderInput::new(x).mask_pad(pad));
        let pooled = masked_mean(out, &b.mask);
        let h = Tensor::cat(vec![b.x.clone(), pooled], 1);
        self.h2.forward(relu(self.h1.forward(h)))
    }
}

fn evaluate<B: Backend, M: Module<B>>(
    model: &M,
    forward: &impl Fn(&M, &Batch<B>) -> Tensor<B, 2>,
    samples: &[SeqSample],
    batch: usize,
    device: &B::Device,
) -> (f32, f64) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let mut ok = 0usize;
    let mut nll = 0.0f64;
    for chunk in samples.chunks(batch.max(1)) {
        let refs: Vec<&SeqSample> = chunk.iter().collect();
        let logits = forward(model, &make_batch(&refs, device));
        let vals = logits
            .into_data()
            .to_vec::<f32>()
            .expect("logits to Vec<f32>");
        for (i, s) in chunk.iter().enumerate() {
            let row = &vals[i * 12..(i + 1) * 12];
            let mut best = 0usize;
            for c in 1..12 {
                if row[c] > row[best] {
                    best = c;
                }
            }
            let target = s.label as usize - 1;
            if best == target {
                ok += 1;
            }
            let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = row.iter().map(|v| (v - max).exp()).sum();
            nll -= (row[target] - max - sum.ln()) as f64;
        }
    }
    (ok as f32 / samples.len() as f32, nll / samples.len() as f64)
}

fn run_net<B: AutodiffBackend, M: Module<B> + AutodiffModule<B>>(
    mut model: M,
    forward: impl Fn(&M, &Batch<B>) -> Tensor<B, 2>,
    train: &[SeqSample],
    test: &[SeqSample],
    args: &[String],
    device: &B::Device,
) {
    let epochs: u32 = num(args, "--epochs", 12u32);
    let lr: f64 = num(args, "--lr", 3e-4f64);
    let batch: usize = num(args, "--batch", 256usize);
    let seed: u64 = num(args, "--seed", 20261216u64);
    let eval_samples: usize = num(args, "--eval-samples", 20000usize);
    let eval_batch: usize = num(args, "--eval-batch", 2048usize);
    let eval_slice = &test[..test.len().min(eval_samples)];
    let mut optim = AdamConfig::new().init::<B, M>();
    let loss_fn = CrossEntropyLossConfig::new().init(device);
    let mut rng = Rng::new(seed);
    let mut idx: Vec<usize> = (0..train.len()).collect();
    let batch = batch.max(1);
    let (acc0, nll0) = evaluate(&model, &forward, eval_slice, eval_batch, device);
    println!(
        "batches/epoch={} init top1={:.4} nll={:.4}",
        train.len().div_ceil(batch),
        acc0,
        nll0
    );
    let t0 = Instant::now();
    for epoch in 1..=epochs {
        let te = Instant::now();
        rng.shuffle(&mut idx);
        let mut loss_sum = 0.0f32;
        let mut nb = 0usize;
        for chunk in idx.chunks(batch) {
            let refs: Vec<&SeqSample> = chunk.iter().map(|&i| &train[i]).collect();
            let b = make_batch(&refs, device);
            let y = tensor_y(&refs, device);
            let logits = forward(&model, &b);
            let loss = loss_fn.forward(logits, y);
            let lv = loss
                .clone()
                .into_data()
                .to_vec::<f32>()
                .expect("loss")[0];
            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(lr, model, grads);
            loss_sum += lv;
            nb += 1;
        }
        let (acc, nll) = evaluate(&model, &forward, eval_slice, eval_batch, device);
        println!(
            "epoch {:>3}  loss {:.4}  top1 {:.4}  nll {:.4}  {:.2}s",
            epoch,
            loss_sum / nb.max(1) as f32,
            acc,
            nll,
            te.elapsed().as_secs_f64()
        );
    }
    let (acc, nll) = evaluate(&model, &forward, eval_slice, eval_batch, device);
    if has(args, "--eval-all") && eval_slice.len() < test.len() {
        let (af, nf) = evaluate(&model, &forward, test, eval_batch, device);
        println!(
            "final subset top1={:.4} nll={:.4} full({}) top1={:.4} nll={:.4} total {:.2}s",
            acc,
            nll,
            test.len(),
            af,
            nf,
            t0.elapsed().as_secs_f64()
        );
    } else {
        println!(
            "final top1={:.4} nll={:.4} total {:.2}s",
            acc,
            nll,
            t0.elapsed().as_secs_f64()
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let source = arg(&args, "--source", "human");
    let (train, test) = match source.as_str() {
        "human" => load_human(&args),
        "selfplay" => load_selfplay(&args),
        other => panic!("unknown --source {}", other),
    };
    let model = arg(&args, "--model", "gru");
    let hidden: usize = num(&args, "--hidden", 64usize);
    let head: usize = num(&args, "--head", 64usize);
    let d_model: usize = num(&args, "--d-model", 64usize);
    let d_ff: usize = num(&args, "--d-ff", 128usize);
    let heads: usize = num(&args, "--heads", 4usize);
    let layers: usize = num(&args, "--layers", 2usize);
    let backend = arg(&args, "--backend", "cpu");
    match backend.as_str() {
        "gpu" | "wgpu" => {
            let device = WgpuDevice::default();
            println!("model={} backend=wgpu (integrated GPU/Metal)", model);
            match model.as_str() {
                "mlp" => run_net(Mlp::<Autodiff<Wgpu>>::new(128, 64, &device), |m, b| m.forward(b), &train, &test, &args, &device),
                "lstm" => run_net(LstmNet::<Autodiff<Wgpu>>::new(hidden, head, &device), |m, b| m.forward(b), &train, &test, &args, &device),
                "rnn" => run_net(RnnNet::<Autodiff<Wgpu>>::new(hidden, head, &device), |m, b| m.forward(b), &train, &test, &args, &device),
                "gru" => run_net(GruNet::<Autodiff<Wgpu>>::new(hidden, head, &device), |m, b| m.forward(b), &train, &test, &args, &device),
                "transformer" => run_net(TrNet::<Autodiff<Wgpu>>::new(d_model, d_ff, heads, layers, head, &device), |m, b| m.forward(b), &train, &test, &args, &device),
                other => panic!("unknown model {}", other),
            }
        }
        "cpu" | "ndarray" => {
            let device = Default::default();
            println!("model={} backend=ndarray (CPU)", model);
            match model.as_str() {
                "mlp" => run_net(Mlp::<Autodiff<NdArray>>::new(128, 64, &device), |m, b| m.forward(b), &train, &test, &args, &device),
                "lstm" => run_net(LstmNet::<Autodiff<NdArray>>::new(hidden, head, &device), |m, b| m.forward(b), &train, &test, &args, &device),
                "rnn" => run_net(RnnNet::<Autodiff<NdArray>>::new(hidden, head, &device), |m, b| m.forward(b), &train, &test, &args, &device),
                "gru" => run_net(GruNet::<Autodiff<NdArray>>::new(hidden, head, &device), |m, b| m.forward(b), &train, &test, &args, &device),
                "transformer" => run_net(TrNet::<Autodiff<NdArray>>::new(d_model, d_ff, heads, layers, head, &device), |m, b| m.forward(b), &train, &test, &args, &device),
                other => panic!("unknown model {}", other),
            }
        }
        other => panic!("unknown backend {}", other),
    }
}
