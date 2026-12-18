use std::sync::{Arc, OnceLock};

use junqi_ai::*;

pub(crate) fn load_model(path: &str) -> Option<Arc<BeliefModel>> {
    let text = std::fs::read_to_string(path).ok()?;
    BeliefModel::load(&text).map(Arc::new)
}

/// Board Transformer prior (`models/board-*.txt`), if the file exists.
pub(crate) fn load_board(path: &str) -> Option<Arc<BoardModel>> {
    let text = std::fs::read_to_string(path).ok()?;
    BoardModel::load(&text).map(Arc::new)
}

pub(crate) fn belief_model() -> Option<Arc<BeliefModel>> {
    // JUNQI_BELIEF lets a user or an experiment point at another model file
    // without overwriting the default.
    let path = std::env::var("JUNQI_BELIEF").unwrap_or_else(|_| "models/belief-default.txt".into());
    load_model(&path)
}

/// Four-player model, learned from four-player team self-play. A user override
/// of `JUNQI_BELIEF` applies to both maps; otherwise a separate file can be
/// supplied with `JUNQI_BELIEF_FOUR` or the default `models/belief-four.txt`.
pub(crate) fn belief_model_four() -> Option<Arc<BeliefModel>> {
    if let Ok(path) = std::env::var("JUNQI_BELIEF_FOUR") {
        return load_model(&path);
    }
    if std::env::var_os("JUNQI_BELIEF").is_some() {
        return None;
    }
    load_model("models/belief-four.txt")
}


/// Cached pool of human four-player opening layouts. The file is derived from
/// the local human game corpus; without it the bot falls back to the
/// flag-defending generator.
pub(crate) fn human_layout_pool() -> Option<Arc<LayoutPool>> {
    static POOL: OnceLock<Option<Arc<LayoutPool>>> = OnceLock::new();
    POOL.get_or_init(|| {
        let text = std::fs::read_to_string("models/layout-human.txt").ok()?;
        load_layout_pool(&text).map(Arc::new)
    })
    .clone()
}

/// Attach the map-specific belief models if present (four-player falls back
/// to the two-player model inside `PimcBot` when its file is absent).
pub(crate) fn set_models(b: &mut PimcBot, lr: f32) {
    b.model = belief_model();
    b.model_four = belief_model_four();
    b.belief_lr = lr;
}

pub(crate) fn model_bot(seed: u64, strength: f32, conf: f32, depth: u32, samples: u32) -> Box<dyn Bot> {
    let w = Weights::default();
    let mut b = PimcBot::new(seed, w, depth, samples);
    set_models(&mut b, strength);
    b.belief_conf = conf;
    Box::new(b)
}

/// A bot that also loads the belief model, used as the opponent's reader for
/// concealment: it both uses the model as a prior and penalizes revealing its
/// own moved pieces to that same model.
pub(crate) fn conceal_bot(seed: u64, strength: f32, depth: u32, samples: u32) -> Box<dyn Bot> {
    let mut b = PimcBot::new(seed, Weights::default(), depth, samples);
    set_models(&mut b, 0.0); // don't use the model as a sampling prior
    b.conceal = strength;
    Box::new(b)
}

/// Attach the learned move prior / value net if the model files exist. The
/// files are produced by `junqi-cli train`; without them the ablation bots
/// behave exactly like the plain engine.
pub(crate) fn with_nets(mut b: PimcBot) -> PimcBot {
    let policy_path =
        std::env::var("JUNQI_POLICY").unwrap_or_else(|_| "models/policy-default.txt".into());
    if let Ok(text) = std::fs::read_to_string(&policy_path) {
        if let Some(p) = MovePrior::load(&text) {
            b.prior = Some(Arc::new(p));
        }
    }
    if let Ok(text) = std::fs::read_to_string("models/value-default.txt") {
        if let Some(v) = ValueNet::load(&text) {
            b.value = Some(Arc::new(v));
        }
    }
    b
}

pub(crate) fn human_belief_guard_bot(seed: u64, guard: f32) -> Box<dyn Bot> {
    let mut b = PimcBot::new(seed, Weights::default(), 2, 4);
    set_models(&mut b, 1.0);
    if let Some(m) = load_model("models/belief-human.txt") {
        b.model_four = Some(m);
    }
    b.belief_guard = guard;
    Box::new(b)
}

pub(crate) fn model_guard_bot(seed: u64, guard: f32) -> Box<dyn Bot> {
    let mut b = PimcBot::new(seed, Weights::default(), 2, 4);
    set_models(&mut b, 1.0);
    b.belief_guard = guard;
    Box::new(b)
}

pub(crate) fn canonical_team_bot(seed: u64, w: Weights) -> Box<dyn Bot> {
    let mut b = PimcBot::new(seed, w, 3, 8);
    b.depth_four = 3;
    b.samples_four = 4;
    b.belief_guard = DEFAULT_BELIEF_GUARD;
    set_models(&mut b, 1.0);
    Box::new(b)
}

/// Canonical four-player default (board-four prior, guard 128, d3s4) with
/// configurable four-player depth/samples and posterior strength.
pub(crate) fn canonical_board_bot(
    seed: u64,
    depth_four: u32,
    samples_four: u32,
    lr: f32,
    guard: f32,
) -> Box<dyn Bot> {
    canonical_board_opts(seed, depth_four, samples_four, lr, guard, false)
}

pub(crate) fn canonical_board_opts(
    seed: u64,
    depth_four: u32,
    samples_four: u32,
    lr: f32,
    guard: f32,
    flag_mine: bool,
) -> Box<dyn Bot> {
    canonical_board_x(seed, depth_four, samples_four, lr, guard, flag_mine, 0.0, 0.0)
}

/// Canonical board-prior shell with every posterior-in-search knob exposed
/// (`pow` = posterior temperature, `beta` = world reweighting).
pub(crate) fn canonical_board_x(
    seed: u64,
    depth_four: u32,
    samples_four: u32,
    lr: f32,
    guard: f32,
    flag_mine: bool,
    pow: f32,
    beta: f32,
) -> Box<dyn Bot> {
    canonical_board_file(seed, depth_four, samples_four, lr, guard, flag_mine, pow, beta, None)
}

/// Canonical board shell with an optional alternate four-player model file
/// (`JUNQI_BOARD4_ALT` when `board4` is `Some` uses that exact path).
pub(crate) fn canonical_board_file(
    seed: u64,
    depth_four: u32,
    samples_four: u32,
    lr: f32,
    guard: f32,
    flag_mine: bool,
    pow: f32,
    beta: f32,
    board4: Option<&str>,
) -> Box<dyn Bot> {
    canonical_board_file_layout(seed, depth_four, samples_four, lr, guard, flag_mine, pow, beta, board4, false)
}

pub(crate) fn canonical_board_file_layout(
    seed: u64,
    depth_four: u32,
    samples_four: u32,
    lr: f32,
    guard: f32,
    flag_mine: bool,
    pow: f32,
    beta: f32,
    board4: Option<&str>,
    human_layout: bool,
) -> Box<dyn Bot> {
    let mut b = PimcBot::new(seed, Weights::default(), 3, 8);
    b.depth_four = depth_four;
    b.samples_four = samples_four;
    b.belief_guard = guard;
    b.board = load_board(
        &std::env::var("JUNQI_BOARD").unwrap_or_else(|_| "models/board-two.txt".into()),
    );
    let path4 = board4
        .map(|s| s.to_string())
        .unwrap_or_else(|| std::env::var("JUNQI_BOARD4").unwrap_or_else(|_| "models/board-four.txt".into()));
    b.board_four = load_board(&path4);
    b.belief_lr = lr;
    b.belief_flag_mine = flag_mine;
    b.belief_pow = pow;
    b.world_beta = beta;
    if human_layout {
        b.layout_pool = human_layout_pool();
        b.layout_pool_two = true;
    }
    Box::new(b)
}

/// Alternate four-player board model path for `--alt` screening tags.
pub(crate) fn alt_board_path() -> String {
    std::env::var("JUNQI_BOARD4_ALT").unwrap_or_else(|_| "models/board-four-d192.txt".into())
}

/// Fast screening shell with a per-piece four-player belief model instead of
/// the board Transformer (same depth/samples options, same posterior knobs).
pub(crate) fn four_per_piece_bot(
    seed: u64,
    depth_four: u32,
    samples_four: u32,
    lr: f32,
    guard: f32,
    flag_mine: bool,
    pow: f32,
    beta: f32,
    cond: bool,
    human_layout: bool,
) -> Box<dyn Bot> {
    let mut b = PimcBot::new(seed, Weights::default(), 3, 8);
    b.depth_four = depth_four;
    b.samples_four = samples_four;
    b.belief_guard = guard;
    b.belief_lr = lr;
    b.belief_flag_mine = flag_mine;
    b.belief_pow = pow;
    b.world_beta = beta;
    let path = if cond {
        "models/belief-cond.txt"
    } else {
        "models/belief-mid.txt"
    };
    if let Some(m) = load_model(path) {
        b.model_four = Some(m);
    }
    b.belief_cond = cond;
    b.belief_joint = true;
    if human_layout {
        b.layout_pool = human_layout_pool();
    }
    Box::new(b)
}

/// Two-player conditional-softmax per-piece shell with tunable posterior use.
pub(crate) fn two_cond_bot(
    seed: u64,
    lr: f32,
    guard: f32,
    flag_mine: bool,
    samples: u32,
    pow: f32,
    beta: f32,
    model_path: Option<&str>,
    human_layout: bool,
) -> Box<dyn Bot> {
    let mut b = PimcBot::new(seed, Weights::default(), 3, samples);
    b.depth_four = 3;
    b.samples_four = 4;
    b.belief_guard = guard;
    b.belief_lr = lr;
    b.belief_flag_mine = flag_mine;
    b.belief_pow = pow;
    b.world_beta = beta;
    if human_layout {
        b.layout_pool = human_layout_pool();
        b.layout_pool_two = true;
    }
    let path = model_path.unwrap_or("models/belief-cond-two.txt");
    if let Some(m) = load_model(path) {
        b.model = Some(m);
        b.belief_cond = true;
    }
    Box::new(b)
}

/// Canonical `pimc` configuration (two-player per-piece model, four-player
/// board-four, guard 128, d3s8 / d3s4) with optional flag/mine prior and
/// conditional-softmax per-piece models for two-player sweeps.
pub(crate) fn canonical_default_opts(
    seed: u64,
    lr: f32,
    guard: f32,
    flag_mine: bool,
    cond: bool,
) -> Box<dyn Bot> {
    let mut b = PimcBot::new(seed, Weights::default(), 3, 8);
    b.depth_four = 3;
    b.samples_four = 4;
    b.belief_guard = guard;
    if cond {
        set_models(&mut b, 1.0);
        if let Some(m) = load_model("models/belief-cond-two.txt") {
            b.model = Some(m.clone());
            b.model_four = Some(m);
        }
        if let Some(m) = load_model("models/belief-cond.txt") {
            b.model_four = Some(m);
        }
        b.belief_cond = true;
    } else {
        set_models(&mut b, lr);
        if let Some(m) = load_model("models/belief-mid.txt") {
            b.model_four = Some(m);
        }
    }
    b.board_four = load_board(
        &std::env::var("JUNQI_BOARD4").unwrap_or_else(|_| "models/board-four.txt".into()),
    );
    b.belief_joint = b.board_four.is_none();
    b.belief_flag_mine = flag_mine;
    Box::new(b)
}

pub(crate) fn model_guard_double_eng_bot(seed: u64, guard: f32, double_eng: f32) -> Box<dyn Bot> {
    let mut b = PimcBot::new(seed, Weights::default(), 2, 4);
    set_models(&mut b, 1.0);
    b.belief_guard = guard;
    b.w.double_eng = double_eng;
    Box::new(b)
}

pub(crate) fn model_guard_ally_turns_bot(seed: u64, guard: f32) -> Box<dyn Bot> {
    let mut b = PimcBot::new(seed, Weights::default(), 2, 4);
    set_models(&mut b, 1.0);
    b.belief_guard = guard;
    b.ally_turns = true;
    Box::new(b)
}

/// Canonical default bot for both maps.
pub(crate) fn canonical_pimc(seed: u64) -> Box<dyn Bot> {
    canonical_pimc_opts(seed, true)
}

/// `v3 == true` is the current default: human-layout-trained two-player model
/// (`belief-cond-two-v3`) plus human opening layouts on both maps. `false`
/// reproduces the previous default for A/B measurements.
fn canonical_pimc_opts(seed: u64, v3: bool) -> Box<dyn Bot> {
    let mut b = PimcBot::new(seed, Weights::default(), 3, 8);
    b.depth_four = 3;
    // 4 -> 16 samples: canonical d3 shell fair matches 0.613/0.658
    // over two seed-101/777 200-game runs (400 games, 230-122-48 =
    // 0.635); fast d2 shell gave 0.647/0.561. More samples stabilise
    // the average over sampled worlds enough to be the largest
    // search-side gain measured so far.
    b.samples_four = 16;
    b.belief_guard = DEFAULT_BELIEF_GUARD;
    set_models(&mut b, 1.0);
    // Two-player: conditional softmax per-piece model. `v3` was trained on
    // human-layout selfplay; fair 400-game canonical matches: v3+human layout
    // vs previous default 0.63, and vs old model + human layout 0.60.
    let two_path = if v3 {
        "models/belief-cond-two-v3.txt"
    } else {
        "models/belief-cond-two.txt"
    };
    if let Some(m) = load_model(two_path).or_else(|| load_model("models/belief-cond-two.txt")) {
        b.model = Some(m);
        b.belief_cond_two = true;
    }
    if let Some(m) = load_model("models/belief-mid.txt") {
        b.model_four = Some(m);
    }
    // Four-player only: the whole-board Transformer is stronger than
    // any per-piece model on the team map (0.582 over 1600 d2s4 games;
    // 0.543 over 480 canonical games) and it already coordinates
    // identities across squares, so the per-seat count balance adds
    // nothing on top of it (0.601 vs 0.6025). Without the file the
    // per-piece prior keeps the balance, which was worth +0.048 there.
    b.board_four = load_board(
        &std::env::var("JUNQI_BOARD4").unwrap_or_else(|_| "models/board-four.txt".into()),
    );
    b.belief_joint = b.board_four.is_none();
    // Human opening layouts on both maps (the per-camp geometry and setup
    // rules are identical). Four-player: fair canonical 100 games 97-1-2 =
    // 0.980 vs the flag-defending generator. Two-player: same templates with
    // the v3 model above, 0.63 over 400 canonical games vs the old default.
    b.layout_pool = human_layout_pool();
    b.layout_pool_two = v3;
    // Let the learned prior also place the flag HQ and mines. Fair matches
    // (human layouts) vs the same bot without it: 0.539 over 1400 four-player
    // games and 0.525 over 1200 two-player games, every seed positive.
    // `pimc_prev` keeps the old behaviour for A/B.
    b.belief_flag_mine = v3;
    Box::new(b)
}

fn canonical_pimc_prev(seed: u64) -> Box<dyn Bot> {
    canonical_pimc_opts(seed, false)
}

pub(crate) fn make(kind: &str, seed: u64) -> Box<dyn Bot> {
    let w = Weights::default();
    match kind {
        "random" => Box::new(RandomBot::new(seed)),
        "greedy" => Box::new(GreedyBot::new(seed, w)),
        "pimc1" => Box::new(PimcBot::new(seed, w, 1, 4)),
        "pimc2" => Box::new(PimcBot::new(seed, w, 2, 4)),
        "pimc3" => Box::new(PimcBot::new(seed, w, 3, 2)),
        // Canonical default: depth 3 with 8 samples on the two-player map and
        // depth 3 with 16 on the four-player one, forward flag-defending layout
        // on both maps, the trained belief model if present, and the strong
        // structural guard prior (`DEFAULT_BELIEF_GUARD`). `pimc3s8` is the
        // same without the map override/model/guard; `pimc2` is the old
        // depth-2 reference every historical ablation in docs/AI.md is
        // measured against (`PimcBot::new` keeps guard 1.0 for that reason).
        "pimc" => canonical_pimc(seed),
        // The previous canonical default (before human layouts + retrained
        // two-player model), kept as the A/B baseline on fresh seeds.
        "pimc_prev" => canonical_pimc_prev(seed),
        // The pre-board four-player default: canonical shell, `belief-mid`, no
        // board model. Kept so the default change can be re-measured on fresh
        // seeds without relying on the d2s4 shell.
        "pimc_mid" => {
            let mut b = PimcBot::new(seed, w, 3, 8);
            b.depth_four = 3;
            b.samples_four = 4;
            b.belief_guard = DEFAULT_BELIEF_GUARD;
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-mid.txt") {
                b.model_four = Some(m);
            }
            Box::new(b)
        }
        // Canonical settings with the candidate-set conditional belief models
        // (`belief-cond-two` on the two-player map, `belief-cond` on the four).
        // Same inference cost; the A/B that decides whether they become the
        // default is `pimc_cnd` vs `pimc`.
        "pimc_cnd" => {
            let mut b = PimcBot::new(seed, w, 3, 8);
            b.depth_four = 3;
            b.samples_four = 4;
            b.belief_guard = DEFAULT_BELIEF_GUARD;
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-cond-two.txt") {
                b.model = Some(m);
            }
            if let Some(m) = load_model("models/belief-cond.txt") {
                b.model_four = Some(m);
            }
            b.belief_cond = true;
            Box::new(b)
        }
        // Canonical shell, board prior plus the four-player count balancing:
        // the deployment candidate for the team map.
        "pimc_boj" => {
            let mut b = PimcBot::new(seed, w, 3, 8);
            b.depth_four = 3;
            b.samples_four = 4;
            b.belief_guard = DEFAULT_BELIEF_GUARD;
            b.board = load_board(
                &std::env::var("JUNQI_BOARD").unwrap_or_else(|_| "models/board-two.txt".into()),
            );
            b.board_four = load_board(
                &std::env::var("JUNQI_BOARD4").unwrap_or_else(|_| "models/board-four.txt".into()),
            );
            b.belief_joint = true;
            b.belief_lr = 1.0;
            Box::new(b)
        }
        // Canonical default shell with joint count balancing on top. The
        // per-piece model reads one square at a time, so `balance_counts`
        // enforces each seat's remaining pool afterwards; in four-player team
        // games (d2s4 shell) that alone was 0.548 over 1600 games.
        "pimc_j" => {
            let mut b = PimcBot::new(seed, w, 3, 8);
            b.depth_four = 3;
            b.samples_four = 4;
            b.belief_guard = DEFAULT_BELIEF_GUARD;
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-mid.txt") {
                b.model_four = Some(m);
            }
            b.belief_joint = true;
            Box::new(b)
        }
        // Sampling-ablation variant: canonical settings, but each sample's
        // score is clamped to ±cap before averaging (default off).
        k if k.starts_with("pimc4c") => {
            let cap: u32 = k[6..].parse().unwrap_or(0);
            assert!(cap > 0, "pimc4c needs a positive cap: {}", k);
            let mut b = PimcBot::new(seed, w, 3, 8);
            b.depth_four = 3;
            b.samples_four = 4;
            b.belief_guard = DEFAULT_BELIEF_GUARD;
            b.decide = Decide::ClippedMean(cap);
            set_models(&mut b, 1.0);
            Box::new(b)
        }
        // Information-set search (one decision per belief set, see isset.rs).
        // `iss2` is the control: it should reproduce the plain depth-2 PIMC.
        "iss2" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.iss_k = 6;
            Box::new(b)
        }
        "iss3" => {
            let mut b = PimcBot::new(seed, w, 3, 4);
            b.iss_k = 6;
            Box::new(b)
        }
        "iss4" => {
            let mut b = PimcBot::new(seed, w, 4, 3);
            b.iss_k = 3;
            Box::new(b)
        }
        // Robustness check for the inner branching cap: the opponent node is
        // truncated to its most damaging moves, so a wide cap tests whether
        // that truncation is what limits `iss3`.
        "iss3k12" => {
            let mut b = PimcBot::new(seed, w, 3, 4);
            b.iss_k = 12;
            Box::new(b)
        }
        "iss2s8" => {
            let mut b = PimcBot::new(seed, w, 2, 8);
            b.iss_k = 6;
            Box::new(b)
        }
        // Ablations, for measuring what each part is worth.
        "pimc2e" => {
            let mut w2 = w;
            w2.eng = 25.0;
            Box::new(PimcBot::new(seed, w2, 2, 4))
        }
        "pimc2bb" => {
            let mut w2 = w;
            w2.bomb_big = 15.0;
            Box::new(PimcBot::new(seed, w2, 2, 4))
        }
        "pimc2cs" => {
            let mut w2 = w;
            w2.cic_safe = 40.0;
            Box::new(PimcBot::new(seed, w2, 2, 4))
        }
        "pimc2ml" => {
            let mut w2 = w;
            w2.mine_lock = 30.0;
            Box::new(PimcBot::new(seed, w2, 2, 4))
        }
        "pimc2dyn" => {
            let mut w2 = w;
            w2.eng = 15.0;
            w2.bomb_big = 10.0;
            w2.cic_safe = 25.0;
            w2.mine_lock = 20.0;
            Box::new(PimcBot::new(seed, w2, 2, 4))
        }
        "pimc2dp" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.deaths = true;
            Box::new(b)
        }
        "pimc2nd" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.deaths = false;
            Box::new(b)
        }
        "pimc2vote" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.decide = Decide::Vote;
            Box::new(b)
        }
        "pimc2rank" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.decide = Decide::Rank;
            Box::new(b)
        }
        "pimc2votedp" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.decide = Decide::Vote;
            b.deaths = true;
            Box::new(b)
        }
        "pimc3dp" => {
            let mut b = PimcBot::new(seed, w, 3, 2);
            b.deaths = true;
            Box::new(b)
        }
        "pimc1dp" => {
            let mut b = PimcBot::new(seed, w, 1, 4);
            b.deaths = true;
            Box::new(b)
        }
        "pimc2s8dp" => {
            let mut b = PimcBot::new(seed, w, 2, 8);
            b.deaths = true;
            Box::new(b)
        }
        "pimc2l1" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.layout_tries = 1;
            Box::new(b)
        }
        "pimc2l20" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.layout_tries = 20;
            Box::new(b)
        }
        // Layout softmax temperature: unpredictable openings (deception).
        "pimc2lt10" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.layout_temp = 10.0;
            Box::new(b)
        }
        "pimc2lt30" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.layout_temp = 30.0;
            Box::new(b)
        }
        "pimc2mx10" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.policy_temp = 10.0;
            Box::new(b)
        }
        // DeepNash-inspired regret matching across sampled worlds.
        k if k.strip_prefix("pimc2rm").map(|x| {
            !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit())
        }).unwrap_or(false) => {
            let t: f32 = k[7..].parse().unwrap_or(40.0);
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.regret_temp = t;
            Box::new(b)
        }
        "pimc2mx40" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.policy_temp = 40.0;
            Box::new(b)
        }
        "pimc2mx120" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.policy_temp = 120.0;
            Box::new(b)
        }
        "pimc2c20" => conceal_bot(seed, 20.0, 2, 4),
        "pimc2c60" => conceal_bot(seed, 60.0, 2, 4),
        "pimc2c150" => conceal_bot(seed, 150.0, 2, 4),
        "pimc2sp05" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.setup_strength = 0.5;
            Box::new(b)
        }
        "pimc2sp10" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.setup_strength = 1.0;
            Box::new(b)
        }
        "pimc2sp20" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.setup_strength = 2.0;
            Box::new(b)
        }
        "pimc2lt80" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.layout_temp = 80.0;
            Box::new(b)
        }
        "pimc2b" => model_bot(seed, 1.0, 0.0, 2, 4),
        // Conditional-softmax belief trained on two-player trajectories, the
        // two-player twin of `pimc2bcnd`. Same inference cost as `pimc2b`.
        "pimc2ct" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-cond-two.txt") {
                b.model = Some(m.clone());
                b.model_four = Some(m);
            }
            b.belief_cond = true;
            Box::new(b)
        }
        // Blend of the two priors: half board Transformer, half conditional
        // per-piece model. The board model wins the joint-count metrics, the
        // conditional one wins the head-to-head match, so average their
        // posteriors and let the search judge the combination.
        "pimc2bom" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            set_models(&mut b, 0.0);
            if let Some(m) = load_model("models/belief-cond-two.txt") {
                b.model = Some(m);
            }
            if let Some(m) = load_model("models/belief-cond.txt") {
                b.model_four = Some(m);
            }
            b.belief_cond = true;
            b.board = load_board(
                &std::env::var("JUNQI_BOARD").unwrap_or_else(|_| "models/board-two.txt".into()),
            );
            b.board_four = load_board(
                &std::env::var("JUNQI_BOARD4").unwrap_or_else(|_| "models/board-four.txt".into()),
            );
            b.belief_mix = 0.5;
            b.belief_lr = 1.0;
            Box::new(b)
        }
        // Same as `pimc2bo` but with the board model trained on d2s4 self-play
        // positions (the shell it is tested in) instead of d1s2. Offline it is
        // better than the d1s2 model, but the two held-out sets differ, so the
        // only honest comparison is this match.
        "pimc2bod" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            set_models(&mut b, 0.0);
            b.board = load_board(
                &std::env::var("JUNQI_BOARD").unwrap_or_else(|_| "models/board-two.txt".into()),
            );
            b.board_four = load_board("models/board-four-d2.txt");
            b.belief_lr = 1.0;
            Box::new(b)
        }
        // Same as `pimc2bo` but with the wider four-player board model
        // (d=160, 900 games/epoch): offline it is better on every metric
        // (top-1 0.4795 vs 0.4612, joint l1 3.067 vs 3.155) at twice the
        // inference cost, so it needs its own A/B.
        "pimc2bob" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            set_models(&mut b, 0.0);
            b.board = load_board(
                &std::env::var("JUNQI_BOARD").unwrap_or_else(|_| "models/board-two.txt".into()),
            );
            b.board_four = load_board("models/board-four-big.txt");
            b.belief_lr = 1.0;
            Box::new(b)
        }
        // Board prior plus the four-player count balancing. The board model
        // reads the whole board, but its per-square marginals can still put
        // two squares on the same code; `belief_joint` is the cheap fix that
        // was worth +0.048 on top of the per-piece model.
        "pimc2boj" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            set_models(&mut b, 0.0);
            b.board = load_board(
                &std::env::var("JUNQI_BOARD").unwrap_or_else(|_| "models/board-two.txt".into()),
            );
            b.board_four = load_board(
                &std::env::var("JUNQI_BOARD4").unwrap_or_else(|_| "models/board-four.txt".into()),
            );
            b.belief_joint = true;
            b.belief_lr = 1.0;
            Box::new(b)
        }
        // Same as `pimc2bo` with a weaker prior (belief_lr 0.5). The board
        // posterior is much sharper than the per-piece one (NLL 1.16 vs 1.68),
        // so the same linear blend may be over-applied. Ablation only.
        "pimc2bos" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            set_models(&mut b, 0.0);
            b.board = load_board(
                &std::env::var("JUNQI_BOARD").unwrap_or_else(|_| "models/board-two.txt".into()),
            );
            b.board_four = load_board(
                &std::env::var("JUNQI_BOARD4").unwrap_or_else(|_| "models/board-four.txt".into()),
            );
            b.belief_lr = 0.5;
            Box::new(b)
        }
        // Same as `pimc2bo` with a stronger prior (belief_lr 1.5): the board
        // posterior is better calibrated than the per-piece one, so the
        // shrinkage toward uniform may be costing reads. Ablation only.
        "pimc2bol" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            set_models(&mut b, 0.0);
            b.board = load_board(
                &std::env::var("JUNQI_BOARD").unwrap_or_else(|_| "models/board-two.txt".into()),
            );
            b.board_four = load_board(
                &std::env::var("JUNQI_BOARD4").unwrap_or_else(|_| "models/board-four.txt".into()),
            );
            b.belief_lr = 1.5;
            Box::new(b)
        }
        // Canonical default shell (d3s8 / d3s4, guard 128) with the board
        // Transformer prior instead of the per-piece model. This is the bot
        // that decides whether the board model replaces `pimc_cnd` by default.
        "pimc_bo" => {
            let mut b = PimcBot::new(seed, w, 3, 8);
            b.depth_four = 3;
            b.samples_four = 4;
            b.belief_guard = DEFAULT_BELIEF_GUARD;
            b.board = load_board(
                &std::env::var("JUNQI_BOARD").unwrap_or_else(|_| "models/board-two.txt".into()),
            );
            b.board_four = load_board(
                &std::env::var("JUNQI_BOARD4").unwrap_or_else(|_| "models/board-four.txt".into()),
            );
            b.belief_lr = 1.0;
            Box::new(b)
        }
        // Two-player conditional-softmax shell (d3s8, guard 128) with tags:
        // `_lr<percent>`, `_g<guard>`, `_fm`, `_s<samples>`, `_pt<percent>`,
        // `_wb<percent>`, `_alt` (JUNQI_BELIEF_TWO_ALT).
        k if k == "tw" || k.starts_with("tw_") => {
            let (mut lr, mut guard, mut fm, mut pow, mut beta, mut samples, mut alt, mut hl) =
                (1.0f32, DEFAULT_BELIEF_GUARD, false, 0.0f32, 0.0f32, 8u32, false, false);
            for tag in k[2..].split('_').filter(|s| !s.is_empty()) {
                if tag == "fm" {
                    fm = true;
                } else if tag == "alt" {
                    alt = true;
                } else if tag == "hl" {
                    hl = true;
                } else if let Some(v) = tag.strip_prefix("lr") {
                    lr = v.parse::<u32>().unwrap_or(100) as f32 / 100.0;
                } else if let Some(v) = tag.strip_prefix("g") {
                    guard = v.parse().unwrap_or(128.0);
                } else if let Some(v) = tag.strip_prefix("pt") {
                    pow = v.parse::<u32>().unwrap_or(100) as f32 / 100.0;
                } else if let Some(v) = tag.strip_prefix("wb") {
                    beta = v.parse::<u32>().unwrap_or(100) as f32 / 100.0;
                } else if let Some(v) = tag.strip_prefix("s") {
                    samples = v.parse::<u32>().unwrap_or(8).max(1);
                }
            }
            let path = if alt {
                Some(std::env::var("JUNQI_BELIEF_TWO_ALT").unwrap_or_else(|_| "models/belief-cond-two.txt".into()))
            } else {
                None
            };
            two_cond_bot(seed, lr, guard, fm, samples, pow, beta, path.as_deref(), hl)
        }
        // Canonical pimc with the belief prior also choosing flag HQ / mines.
        "pimc_fm" => canonical_default_opts(seed, 1.0, DEFAULT_BELIEF_GUARD, true, false),
        // Canonical d3s4 shell with the alternate four-player board model
        // (`JUNQI_BOARD4_ALT`, default models/board-four-d192.txt).
        "pimc_alt" => {
            let p = alt_board_path();
            canonical_board_file(seed, 3, 4, 1.0, DEFAULT_BELIEF_GUARD, false, 0.0, 0.0, Some(&p))
        }
        "pimc_cnd_fm" => canonical_default_opts(seed, 1.0, DEFAULT_BELIEF_GUARD, true, true),
        "pimc_cond" => canonical_default_opts(seed, 1.0, DEFAULT_BELIEF_GUARD, false, true),
        "pimc_cond_lr15" => canonical_default_opts(seed, 1.5, DEFAULT_BELIEF_GUARD, false, true),
        // Canonical board-prior shell with posterior strength (belief_lr) and
        // structural guard sweeps: `pimc_lr<percent>` / `pimc_g<guard>`.
        k if k.strip_prefix("pimc_lr").map(|x| !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit())).unwrap_or(false) => {
            let lr: f32 = k[8..].parse::<u32>().unwrap_or(100) as f32 / 100.0;
            canonical_board_bot(seed, 3, 4, lr, DEFAULT_BELIEF_GUARD)
        }
        k if k.strip_prefix("pimc_g").map(|x| !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit())).unwrap_or(false) => {
            let g: f32 = k[7..].parse().unwrap_or(128.0);
            canonical_board_bot(seed, 3, 4, 1.0, g)
        }
        // Fast screening shell for four-player team experiments: canonical
        // board prior and guard 128 at depth 2 / 4 samples (about 2.4x faster
        // per game than the d3s4 default). Tags after `pimc_fast`:
        // `_fm`, `_lr<percent>`, `_g<guard>`, `_pt<percent>`, `_wb<percent>`.
        k if k == "pimc_fast" || k.starts_with("pimc_fast_") => {
            let (mut lr, mut guard, mut fm, mut pow, mut beta, mut samples, mut alt, mut per, mut depth, mut hl) =
                (1.0f32, DEFAULT_BELIEF_GUARD, false, 0.0f32, 0.0f32, 4u32, false, 0u8, 2u32, false);
            for tag in k[9..].split('_').filter(|s| !s.is_empty()) {
                if tag == "hl" {
                    hl = true;
                } else if tag == "fm" {
                    fm = true;
                } else if tag == "alt" {
                    alt = true;
                } else if tag == "mid" {
                    per = 1;
                } else if tag == "cond" {
                    per = 2;
                } else if let Some(v) = tag.strip_prefix("lr") {
                    lr = v.parse::<u32>().unwrap_or(100) as f32 / 100.0;
                } else if let Some(v) = tag.strip_prefix("g") {
                    guard = v.parse().unwrap_or(128.0);
                } else if let Some(v) = tag.strip_prefix("pt") {
                    pow = v.parse::<u32>().unwrap_or(100) as f32 / 100.0;
                } else if let Some(v) = tag.strip_prefix("wb") {
                    beta = v.parse::<u32>().unwrap_or(100) as f32 / 100.0;
                } else if let Some(v) = tag.strip_prefix("s") {
                    samples = v.parse::<u32>().unwrap_or(4).max(1);
                } else if let Some(v) = tag.strip_prefix("d") {
                    depth = v.parse::<u32>().unwrap_or(2).max(1);
                }
            }
            if per > 0 {
                four_per_piece_bot(seed, depth, samples, lr, guard, fm, pow, beta, per == 2, hl)
            } else {
                let alt_path = alt.then(alt_board_path);
                canonical_board_file_layout(seed, depth, samples, lr, guard, fm, pow, beta, alt_path.as_deref(), hl)
            }
        }
        // Posterior temperature: prior weight ∝ p^(percent/100).
        k if k.strip_prefix("pimc_pt").map(|x| !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit())).unwrap_or(false) => {
            let p: f32 = k[8..].parse::<u32>().unwrap_or(100) as f32 / 100.0;
            canonical_board_x(seed, 3, 4, 1.0, DEFAULT_BELIEF_GUARD, false, p, 0.0)
        }
        // World reweighting: exp(beta * log posterior of sampled world).
        k if k.strip_prefix("pimc_wb").map(|x| !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit())).unwrap_or(false) => {
            let beta: f32 = k[8..].parse::<u32>().unwrap_or(100) as f32 / 100.0;
            canonical_board_x(seed, 3, 4, 1.0, DEFAULT_BELIEF_GUARD, false, 0.0, beta)
        }
        // Four-player search budget sweeps on the canonical board shell:
        // `pimc_s<N>` changes samples, `pimc_d<D>s<N>` changes depth and samples.
        k if k.strip_prefix("pimc_s").map(|x| !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit())).unwrap_or(false) => {
            let s: u32 = k[6..].parse().unwrap_or(4).max(1);
            canonical_board_bot(seed, 3, s, 1.0, DEFAULT_BELIEF_GUARD)
        }
        k if k.strip_prefix("pimc_d").map(|x| x.contains('s') && x.bytes().all(|b| b.is_ascii_digit() || b == b's')).unwrap_or(false) => {
            let rest = &k[6..];
            let (d, s) = rest.split_once('s').unwrap_or(("3", "4"));
            let d: u32 = d.parse().unwrap_or(3).max(1);
            let s: u32 = s.parse().unwrap_or(4).max(1);
            canonical_board_bot(seed, d, s, 1.0, DEFAULT_BELIEF_GUARD)
        }
        // Whole-board Transformer prior (DeepJunqi-style). Same d2s4 shell as
        // `pimc2b`, but the belief prior comes from the board models trained
        // and export-verified by the `board` binary in `junqi-burn`
        // (`models/board-two.txt`, `models/board-four.txt`). Falls back to
        // `pimc2b` behaviour when the files are absent.
        "pimc2bo" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            set_models(&mut b, 0.0);
            b.board = load_board(
                &std::env::var("JUNQI_BOARD").unwrap_or_else(|_| "models/board-two.txt".into()),
            );
            b.board_four = load_board(
                &std::env::var("JUNQI_BOARD4").unwrap_or_else(|_| "models/board-four.txt".into()),
            );
            if b.board.is_some() || b.board_four.is_some() {
                b.belief_lr = 1.0;
            }
            Box::new(b)
        }
        // Burn-trained two-hidden-layer belief model (models/belief-burn.txt).
        // Mirrors `pimc2b` (two-player d2s4 reference) and `pimc` (canonical
        // four-player/team settings) so team A/B tests isolate the model.
        "pimc2bu" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-burn.txt") {
                b.model_four = Some(m);
            }
            Box::new(b)
        }
        "pimc_bu" => {
            let mut b = PimcBot::new(seed, w, 3, 8);
            b.depth_four = 3;
            b.samples_four = 4;
            b.belief_guard = DEFAULT_BELIEF_GUARD;
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-burn.txt") {
                b.model_four = Some(m);
            }
            Box::new(b)
        }
        "pimc2bhu" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-human-burn.txt") {
                b.model_four = Some(m);
            }
            b.belief_guard = 128.0;
            Box::new(b)
        }
        "pimc_hbu" => {
            let mut b = PimcBot::new(seed, w, 3, 8);
            b.depth_four = 3;
            b.samples_four = 4;
            b.belief_guard = DEFAULT_BELIEF_GUARD;
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-human-burn.txt") {
                b.model_four = Some(m);
            }
            Box::new(b)
        }
        // Midgame-sampled self-play belief model (models/belief-mid.txt).
        // Follows Ataraxos/DeepJunqi: train on every sampled position of
        // trajectories, not only the survivors at the end of a game. Mirrors
        // pimc2b / pimc so the team A/B isolates the model.
        // Canonical settings with the historical end-only belief-four model,
        // for reproducing the default-model A/B after `pimc` moved to mid.
        "pimc_b4" => {            let mut b = PimcBot::new(seed, w, 3, 8);
            b.depth_four = 3;
            b.samples_four = 4;
            b.belief_guard = DEFAULT_BELIEF_GUARD;
            set_models(&mut b, 1.0);
            Box::new(b)
        }
        "pimc2bm" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-mid.txt") {
                b.model_four = Some(m);
            }
            Box::new(b)
        }
        "pimc_bm" => {
            let mut b = PimcBot::new(seed, w, 3, 8);
            b.depth_four = 3;
            b.samples_four = 4;
            b.belief_guard = DEFAULT_BELIEF_GUARD;
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-mid.txt") {
                b.model_four = Some(m);
            }
            Box::new(b)
        }
        // Conditional-softmax (candidate-set) belief variants. `...mc` uses the
        // existing belief-mid model but evaluates it conditionally (isolates
        // the inference change); `...cnd` uses the retrained conditional model
        // models/belief-cond.txt.
        "pimc2bmc" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-mid.txt") {
                b.model_four = Some(m);
            }
            b.belief_cond = true;
            Box::new(b)
        }
        "pimc_bmc" => {
            let mut b = PimcBot::new(seed, w, 3, 8);
            b.depth_four = 3;
            b.samples_four = 4;
            b.belief_guard = DEFAULT_BELIEF_GUARD;
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-mid.txt") {
                b.model_four = Some(m);
            }
            b.belief_cond = true;
            Box::new(b)
        }
        "pimc2bcnd" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-cond.txt") {
                b.model_four = Some(m);
            }
            b.belief_cond = true;
            Box::new(b)
        }
        "pimc_bcnd" => {
            let mut b = PimcBot::new(seed, w, 3, 8);
            b.depth_four = 3;
            b.samples_four = 4;
            b.belief_guard = DEFAULT_BELIEF_GUARD;
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-cond.txt") {
                b.model_four = Some(m);
            }
            b.belief_cond = true;
            Box::new(b)
        }
        // Joint (count-balanced) belief variants: same model, but the per-piece
        // posteriors are rebalanced against each seat's remaining piece pool so
        // two pieces cannot both be "the last 司令".
        "pimc2bj" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-mid.txt") {
                b.model_four = Some(m);
            }
            b.belief_joint = true;
            Box::new(b)
        }
        "pimc_bj" => {
            let mut b = PimcBot::new(seed, w, 3, 8);
            b.depth_four = 3;
            b.samples_four = 4;
            b.belief_guard = DEFAULT_BELIEF_GUARD;
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-mid.txt") {
                b.model_four = Some(m);
            }
            b.belief_joint = true;
            Box::new(b)
        }
        "pimc2bcj" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-cond.txt") {
                b.model_four = Some(m);
            }
            b.belief_cond = true;
            b.belief_joint = true;
            Box::new(b)
        }
        "pimc_bcj" => {
            let mut b = PimcBot::new(seed, w, 3, 8);
            b.depth_four = 3;
            b.samples_four = 4;
            b.belief_guard = DEFAULT_BELIEF_GUARD;
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-cond.txt") {
                b.model_four = Some(m);
            }
            b.belief_cond = true;
            b.belief_joint = true;
            Box::new(b)
        }
        // Deep value net at the root (Ataraxos-style policy/value network).
        // `pimc2vm` = d2s4 + MLP value, `pimc2vmp` = the same plus the move
        // prior, i.e. the one-step KL-regularised update
        // score = Q + beta*log(prior) + lambda*(2P(win)-1)*SCALE.
        "pimc2vm" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-mid.txt") {
                b.model_four = Some(m);
            }
            if let Ok(text) = std::fs::read_to_string("models/value-mlp.txt") {
                if let Some(v) = ValueMlp::load(&text) {
                    b.value_mlp = Some(Arc::new(v));
                    b.value_w = 1.0;
                }
            }
            Box::new(b)
        }
        "pimc2vmp" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-mid.txt") {
                b.model_four = Some(m);
            }
            if let Ok(text) = std::fs::read_to_string("models/value-mlp.txt") {
                if let Some(v) = ValueMlp::load(&text) {
                    b.value_mlp = Some(Arc::new(v));
                    b.value_w = 1.0;
                }
            }
            b.prior_w = 40.0;
            Box::new(b)
        }
        "pimc2bh" => human_belief_guard_bot(seed, 128.0),
        "pimc_hb" => {
            let mut b = PimcBot::new(seed, w, 3, 8);
            b.depth_four = 3;
            b.samples_four = 4;
            b.belief_guard = DEFAULT_BELIEF_GUARD;
            set_models(&mut b, 1.0);
            if let Some(m) = load_model("models/belief-human.txt") {
                b.model_four = Some(m);
            }
            Box::new(b)
        }
        "pimc2ba" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            set_models(&mut b, 1.0);
            b.belief_ally = true;
            Box::new(b)
        }
        "pimc2g1" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.belief_guard = 1.0;
            Box::new(b)
        }
        // Previous defaults: edge layout had not been introduced yet (legacy
        // layout, uniform guard, no model); useful as a headline baseline.
        "pimc2old" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.layout_variant = 0;
            b.belief_guard = 1.0;
            Box::new(b)
        }
        k if k.strip_prefix("pimc2bg").map(|x| {
            !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit())
        }).unwrap_or(false) => {
            let g: f32 = k[7..].parse().unwrap_or(128.0);
            model_guard_bot(seed, g)
        }
        k if k.strip_prefix("pimc2bg128d").map(|x| {
            !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit())
        }).unwrap_or(false) => {
            let f: f32 = k[11..].parse().unwrap_or(0.0);
            model_guard_double_eng_bot(seed, 128.0, f)
        }
        "pimc2bg128at" => model_guard_ally_turns_bot(seed, 128.0),
        "pimc2b05" => model_bot(seed, 0.5, 0.0, 2, 4),
        "pimc2b2" => model_bot(seed, 2.0, 0.0, 2, 4),
        "pimc2bc" => model_bot(seed, 0.8, 0.35, 2, 4), // confidence-gated
        "pimc2bc2" => model_bot(seed, 1.2, 0.30, 2, 4),
        "pimc2nt" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.turns = false;
            Box::new(b)
        }
        k if k.strip_prefix("pimc3td").map(|x| {
            !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit())
        }).unwrap_or(false) => {
            let mut w = Weights::default();
            w.double_eng = k[7..].parse().unwrap_or(0.0);
            canonical_team_bot(seed, w)
        }
        "pimc3h" => {
            let mut b = PimcBot::new(seed, w, 3, 2);
            b.fixed_layout = true;
            Box::new(b)
        }
        "pimc2def" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.defensive_layout = true;
            Box::new(b)
        }
        k if k.starts_with("pimc2v") => {
            let v: u8 = k[6..].parse().unwrap_or(0);
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.layout_variant = v;
            Box::new(b)
        }
        // Old layout baseline: heuristic layout on every map. `pimc2` now
        // uses the flag-defending layout on both maps (`pimc2hm` reproduces
        // the old heuristic-layout behaviour for ablations).
        "pimc2hm" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.auto_defensive = false;
            Box::new(b)
        }
        "pimc2mix" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.defensive_mix = 0.5;
            Box::new(b)
        }
        "pimc2mix75" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.defensive_mix = 0.75;
            Box::new(b)
        }
        // Flag-race evaluation: material that can reach a flag in <=3 moves.
        "pimc2r" => {
            let mut w = Weights::default();
            w.race = 0.01;
            Box::new(PimcBot::new(seed, w, 2, 4))
        }
        "pimc2r3" => {
            let mut w = Weights::default();
            w.race = 0.03;
            Box::new(PimcBot::new(seed, w, 2, 4))
        }
        // Endgame depth extension: (max hidden enemies, depth).
        "pimc2e3" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.endgame = Some((6, 3));
            Box::new(b)
        }
        "pimc2e4" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.endgame = Some((6, 4));
            Box::new(b)
        }
        // Chance-node resolution of hidden fights (measured 0.26: weaker).
        "pimc2ch" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.chance = true;
            Box::new(b)
        }
        // Structural belief: mines/bombs screen the flag (see docs/AI.md).
        "pimc2g" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.belief_guard = 4.0;
            Box::new(b)
        }
        "pimc2s16g" => {
            let mut b = PimcBot::new(seed, w, 2, 16);
            b.belief_guard = 4.0;
            Box::new(b)
        }
        "pimc2g8" => {
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.belief_guard = 8.0;
            Box::new(b)
        }
        k if k.strip_prefix("pimc2g").map(|x| {
            !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit())
        }).unwrap_or(false) => {
            let g: f32 = k[6..].parse().unwrap_or(1.0);
            let mut b = PimcBot::new(seed, w, 2, 4);
            b.belief_guard = g;
            Box::new(b)
        }
        // Optimistic aggregation over 16 samples: average only the best k.
        "pimc2op4" => {
            let mut b = PimcBot::new(seed, w, 2, 16);
            b.decide = Decide::Optimistic(4);
            Box::new(b)
        }
        "pimc2op8" => {
            let mut b = PimcBot::new(seed, w, 2, 16);
            b.decide = Decide::Optimistic(8);
            Box::new(b)
        }
        // Generic sweep name: pimc<depth>s<samples>[w<root width>], e.g.
        // pimc3s4 / pimc2s16 / pimc4s8w12. Keeps parameter sweeps out of this
        // list.
        _ => {
            if let Some(rest) = kind.strip_prefix("pimc") {
                if let Some((d, rest)) = rest.split_once('s') {
                    // `pimc<depth>s<samples>` plus optional tags in any order:
                    // `m` = late-move reductions, `w<k>` = root width,
                    // `e<k>` = search one ply deeper once at most k enemy
                    // pieces are still unrevealed.
                    let bytes = rest.as_bytes();
                    let mut i = 0;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    let samples: u32 = rest[..i].parse().unwrap_or(0);
                    let mut width = 0usize;
                    let mut endgame = 0usize;
                    let mut lmr = false;
                    while i < bytes.len() {
                        let tag = bytes[i];
                        i += 1;
                        let start = i;
                        while i < bytes.len() && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                        let v: usize = rest[start..i].parse().unwrap_or(0);
                        match tag {
                            b'w' => width = v,
                            b'e' => endgame = v,
                            b'm' => lmr = true,
                            _ => {}
                        }
                    }
                    if let (Ok(depth), true) = (d.parse::<u32>(), samples > 0) {
                        let depth = depth.max(1);
                        let mut b = PimcBot::new(seed, w, depth, samples);
                        b.root_width = width;
                        b.lmr = lmr;
                        if endgame > 0 {
                            b.endgame = Some((endgame, depth + 1));
                        }
                        return Box::new(b);
                    }
                }
            }
            // Learned nets. `pimc2p<W>` = move prior with weight W (eval units),
            // `pimc2v<P>` = value net with weight P/100, `pimc2pv` = both at the
            // default weights, `pimc2pk<K>` = prior used only to prune the root
            // to K candidates.
            if let Some(rest) = kind.strip_prefix("pimc2") {
                if rest == "pv" {
                    let mut b = with_nets(PimcBot::new(seed, w, 2, 4));
                    b.prior_w = 150.0;
                    b.value_w = 1.0;
                    return Box::new(b);
                }
                if let Some(k) = rest.strip_prefix("pk") {
                    if let Ok(k) = k.parse::<usize>() {
                        let mut b = with_nets(PimcBot::new(seed, w, 2, 4));
                        b.prior_topk = k.max(1);
                        return Box::new(b);
                    }
                }
                if let Some(x) = rest.strip_prefix("ph") {
                    // Human-record move prior ablation. Same base engine as
                    // `pimc2p<W>`; only the policy weights differ.
                    let mut b = PimcBot::new(seed, w, 2, 4);
                    if let Ok(text) = std::fs::read_to_string("models/policy-human.txt") {
                        if let Some(p) = MovePrior::load(&text) {
                            b.prior = Some(Arc::new(p));
                        }
                    }
                    b.prior_w = x.parse().unwrap_or(150.0);
                    return Box::new(b);
                }
                if let Some(x) = rest.strip_prefix('p') {
                    let mut b = with_nets(PimcBot::new(seed, w, 2, 4));
                    b.prior_w = x.parse().unwrap_or(150.0);
                    return Box::new(b);
                }
                if let Some(x) = rest.strip_prefix('v') {
                    let mut b = with_nets(PimcBot::new(seed, w, 2, 4));
                    b.value_w = x.parse::<f32>().unwrap_or(100.0) / 100.0;
                    return Box::new(b);
                }
            }
            panic!("unknown bot {}", kind)
        }
    }
}

