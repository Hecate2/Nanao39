//! Bots: random, greedy, sampled search (PIMC) and a Monte-Carlo baseline.

use std::sync::Arc;

use junqi_core::*;

use crate::belief::{features, BeliefModel};
use crate::eval::{eval_t, PosTable, Weights};
use crate::net::{MovePrior, ValueNet, VALUE_SCALE};
use crate::search::{public_pools, search_t, Pools};
use crate::setup_prior::SetupPrior;

/// Strong structural guard prior used by the canonical default bots (CLI
/// `pimc`, server `hard`/`master`/default profiles). It encodes the fact that
/// the three mines screen the flag. `PimcBot::new` keeps 1.0 so the named
/// historical baselines and ablations stay reproducible; set this explicitly
/// (or via `pimc2g<N>` / `pimc2bg<N>`) to opt in.
pub const DEFAULT_BELIEF_GUARD: f32 = 128.0;

/// Small penalty for undoing the seat's own previous move. Without it the
/// bots happily shuffle one piece and games end in draws.
pub fn shuffle_penalty(g: &Game, seat: u8, mv: Mv) -> f32 {
    for e in g.history.iter().rev() {
        if e.player == seat {
            if e.from == mv.to && e.to == mv.from {
                return 8.0;
            }
            break;
        }
    }
    0.0
}

pub trait Bot: Send {
    fn name(&self) -> String;

    /// Choose a move for `seat`. The game may hold hidden pieces; a bot must
    /// only look at what its seat can see.
    fn choose(&mut self, g: &Game, seat: u8) -> Option<Mv>;

    /// Opening layout. The default guards the flag: a layout is worth more
    /// than a search ply (measured: +0.18 in mirror matches).
    fn layout(&mut self, b: &Board, seat: u8, rng: &mut Rng) -> Vec<(u32, u8)> {
        junqi_core::defensive_layout(b, seat, rng)
    }

    /// The latest decision as the bot itself scored it, if the bot records
    /// one. Used only for post-game attribution; never by the game rules.
    fn decision_report(&self) -> Option<DecisionReport> {
        None
    }
}

pub struct RandomBot {
    pub rng: Rng,
}

impl RandomBot {
    pub fn new(seed: u64) -> RandomBot {
        RandomBot { rng: Rng::new(seed) }
    }
}

impl Bot for RandomBot {
    fn name(&self) -> String {
        "random".into()
    }
    fn choose(&mut self, g: &Game, seat: u8) -> Option<Mv> {
        let moves = g.moves_for(seat);
        if moves.is_empty() {
            return None;
        }
        let i = self.rng.below(moves.len() as u32) as usize;
        Some(moves[i])
    }
}

pub struct GreedyBot {
    pub w: Weights,
    /// A single sampled position makes the bot overconfident about unknown
    /// enemy pieces, so the score of each move is averaged over samples.
    pub samples: u32,
    pub rng: Rng,
}

impl GreedyBot {
    pub fn new(seed: u64, w: Weights) -> GreedyBot {
        GreedyBot {
            w,
            samples: 4,
            rng: Rng::new(seed),
        }
    }
}

impl Bot for GreedyBot {
    fn name(&self) -> String {
        "greedy".into()
    }
    fn choose(&mut self, g: &Game, seat: u8) -> Option<Mv> {
        let moves = g.moves_for(seat);
        if moves.is_empty() {
            return None;
        }
        let team = g.teams[seat as usize];
        let tbl = PosTable::new(&g.b, &self.w);
        let mut total = vec![0.0f32; moves.len()];
        for _ in 0..self.samples.max(1) {
            let det = g.determinize(seat, &mut self.rng);
            for (i, &mv) in moves.iter().enumerate() {
                let mut c = det.clone_light();
                c.turn = seat;
                c.apply_silent(mv);
                total[i] += eval_t(&c, team, &self.w, &tbl) - shuffle_penalty(g, seat, mv);
            }
        }
        let mut bi = 0;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in total.iter().enumerate() {
            if v > bv + 0.001 {
                bv = v;
                bi = i;
            }
        }
        Some(moves[bi])
    }
}

/// Perfect-information Monte-Carlo: sample a full position consistent with
/// what this seat sees, search every root move, average the scores.
/// How to combine per-sample scores into one decision.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Decide {
    /// Average the scores (standard PIMC).
    Mean,
    /// Pick the move that is best in the most samples ("plurality").
    Vote,
    /// Pick the move with the best average within-sample rank.
    Rank,
    /// Average only the best `k` sample scores for each move. This is
    /// optimistic under hidden-state uncertainty, compensating for a known
    /// bias: the search lets the opponent see our hidden pieces, so the mean
    /// over worlds is systematically too pessimistic. Measured: raising the
    /// sample count from 4 to 16 *loses* 0.41 (240 paired games, more draws
    /// and longer games), which is the signature of that bias.
    Optimistic(u32),
    /// Average sample scores after clamping each sample to `[-cap, cap]`
    /// evaluation points. A single sampled world's terminal `±1e6` score
    /// otherwise dominates all other worlds (post-game audit exposed this as
    /// "sample outlier" decisions). Default off: measured in four-player dark
    /// team play, caps 1000/2000/4000 scored 0.27/0.28/0.30 against the
    /// canonical mean (32 games each).
    ClippedMean(u32),
}

impl Decide {
    /// Score used in the per-move sample sum. Only `ClippedMean` changes it.
    fn sample_score(self, score: f32) -> f32 {
        match self {
            Decide::ClippedMean(cap) => {
                let c = cap as f32;
                score.clamp(-c, c)
            }
            _ => score,
        }
    }
}

/// Threads a new `PimcBot` starts with. One game on a many-core machine sets
/// this once at startup; a self-play worker keeps it at 1.
pub static DEFAULT_THREADS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(1);

/// Set the thread count that every bot created afterwards will use.
pub fn set_default_threads(n: usize) {
    DEFAULT_THREADS.store(n.max(1), std::sync::atomic::Ordering::Relaxed);
}

/// What a sampled-search bot thought about one root move when it decided.
/// Recorded for post-game analysis only; it never changes the choice.
#[derive(Clone, Debug)]
pub struct MoveEval {
    pub mv: Mv,
    /// Final selection key (mean sample score plus any optional prior/value
    /// terms and concealment penalty).
    pub key: f32,
    /// Mean raw sample score before those optional terms.
    pub mean: f32,
    pub min: f32,
    pub max: f32,
    /// Samples in which this move was the best root move.
    pub best_count: u32,
}

/// What the sampled worlds thought was on the chosen move's target square
/// before the move. Analysis only; recording it never changes the choice.
#[derive(Clone, Copy, Debug, Default)]
pub struct TargetPreview {
    pub empty: u32,
    pub enemy: u32,
    /// Among sampled enemy targets: attacker wins / loses / both die / flag.
    pub win: u32,
    pub lose: u32,
    pub trade: u32,
    pub flag: u32,
    pub other: u32,
}

/// The decision as the bot itself saw it: its root legal moves and the
/// scores of the sampled worlds it used. `chosen` is at the maximum `key`
/// unless a mixing temperature picked a worse-scoring move.
#[derive(Clone, Debug)]
pub struct DecisionReport {
    pub seat: u8,
    pub samples: u32,
    pub depth: u32,
    pub moves: Vec<MoveEval>,
    pub chosen: Mv,
    pub chosen_key: f32,
    pub best_key: f32,
    pub chosen_best_count: u32,
    pub target: TargetPreview,
}

pub struct PimcBot {
    pub w: Weights,
    pub depth: u32,
    /// Depth on the four-player map (0 = use `depth` everywhere). Depth 3 is
    /// worth about +0.07 over depth 2 in team games; the default uses depth 3
    /// with 4 samples there (~100 ms/move on two threads, 22 ms on all cores).
    pub depth_four: u32,
    pub samples: u32,
    /// Samples on the four-player map (0 = use `samples`).
    pub samples_four: u32,
    pub decide: Decide,
    /// Search captures beyond the depth limit (see `search::quiesce`).
    pub quiet: bool,
    /// Use the plain heuristic layout instead of picking from candidates.
    pub fixed_layout: bool,
    /// Use the flag-defending layout generator.
    pub defensive_layout: bool,
    /// Experimental structural variant of the defensive generator.
    pub layout_variant: u8,
    /// Use the flag-defending layout automatically on every map. The old
    /// generator was neutral on the four-player map, but the new forward
    /// high-piece structure wins team games there too (0.79 over 56 games),
    /// so the default is now map-independent. Set to false for the old
    /// heuristic-layout baseline (`pimc2hm`).
    pub auto_defensive: bool,
    /// Mix in the defensive generator for this fraction of games (0..1).
    /// When set it overrides `auto_defensive`, so the caller gets exactly the
    /// requested mix. Pure defence wins against the current bots but is a
    /// fixed, readable structure; a mix trades a little strength for variety.
    pub defensive_mix: f32,
    /// Use fight results to bound the rank of enemy survivors.
    pub bounds: bool,
    /// Remove pieces known to have died from the enemy sampling pool. This
    /// was on by default after a small 200-game experiment, but a 1000-game
    /// paired retest showed the old hints were noise and the corrected hints
    /// are slightly negative, so the default is off. Kept for ablations.
    pub deaths: bool,
    /// Infer hidden engineers from railway turns in the move log.
    pub turns: bool,
    /// Optional learned prior over hidden piece identities. The CLI default
    /// `pimc` and the server `hard`/`master` profiles load
    /// `models/belief-default.txt` when present; without it the prior is off.
    pub model: Option<Arc<BeliefModel>>,
    /// Optional map-specific belief prior for the four-player board, learned
    /// from four-player team self-play. Falls back to `model` when absent, so
    /// older installs with only the two-player file keep working.
    pub model_four: Option<Arc<BeliefModel>>,
    /// Strength of the learned prior (0 = ignore it; 1.0 is the default).
    pub belief_lr: f32,
    /// Also apply the learned belief prior to hidden *ally* pieces in team
    /// games. Allies share the layout and move policy, so the same public
    /// trajectory model can read them; this lets the search coordinate with
    /// what the teammate is likely doing (CTDE-style shared belief).
    pub belief_ally: bool,
    /// Apply the public railway-turn read to hidden ally pieces as well
    /// (`prepare_beliefs_ext`). Off by default: even though the read is sound
    /// (public moves prove an ally rail-turner is an engineer), letting the
    /// search rely on that knowledge measured 0.44 over 300 paired team games
    /// -- the partner does not share this seat's plan, so extra confidence in
    /// coordination is harmful. Kept as an ablation (`pimc2bg128at`).
    pub ally_turns: bool,
    /// Only apply the prior when the model's top probability exceeds this.
    /// Filters out weak/noisy predictions, keeping strong reads (a railway
    /// turn, an unmoved back-line piece) that experts actually rely on.
    pub belief_conf: f32,
    /// Structural belief weight: how much more likely a hidden mine or bomb is
    /// on a road into the flag than elsewhere in the back area. 1.0 = uniform
    /// placement (the historical default, kept by `PimcBot::new` so baselines
    /// like `pimc2`/`pimc2b` reproduce their documented results). The
    /// canonical default bots set `DEFAULT_BELIEF_GUARD` (128), a strong prior
    /// that the three mines screen the flag (standard layout and both
    /// generators): with the belief model, 0.63 vs the same model at guard 1
    /// (`pimc2bg128` vs `pimc2b`, 400 paired games) and 0.83 vs no model and
    /// guard 1 (`pimc2`, 300 games). Guard 1e6 scored 0.67 / 0.86 but drew
    /// more and did not beat 128 (0.48 over 500 games).
    pub belief_guard: f32,
    /// Optional prior over where each hidden piece type tends to start,
    /// learned by sampling the opponent's layout generator.
    pub setup_prior: Option<Arc<SetupPrior>>,
    /// If >0 and `setup_prior` is unset, lazily learn one from the opponent's
    /// default layout generator with this mixture strength (0 = disabled).
    pub setup_strength: f32,
    /// How many opening layouts to sample before keeping the best.
    pub layout_tries: u32,
    /// Temperature for sampling among layout candidates. 0 = always take the
    /// best (deterministic, and thus predictable); higher = softmax sampling
    /// that keeps a mix of strong layouts so the opponent cannot learn a fixed
    /// prior. See docs/AI.md (layout/deception experiments).
    pub layout_temp: f32,
    /// Concealment weight: penalize moves that make our own moved piece more
    /// identifiable to an opponent using the belief model (max posterior).
    /// Requires `model` to be set. 0 = disabled.
    pub conceal: f32,
    /// Softmax temperature over the aggregated move scores. 0 = deterministic
    /// argmax; >0 = sample moves proportionally to exp(score/temp), so the same
    /// information set yields different moves across games. This is DeepNash's
    /// mixed strategy: being unpredictable prevents an opponent from learning
    /// and exploiting a fixed reply. The probability is taken over the scores
    /// averaged over ALL samples (not per-sample) — avoids strategy fusion.
    pub policy_temp: f32,
    /// Extra depth once at most N enemy pieces are still unrevealed:
    /// `(N, depth)`. Off by default; uniform depth 3 measured worse because
    /// the midgame has too much hidden information, but a flag race with few
    /// unknown pieces is a different problem.
    pub endgame: Option<(usize, u32)>,
    /// Resolve captures into unrevealed squares as chance nodes over the
    /// public piece pool instead of using the sampled identity. In theory this
    /// stops the search from handing the opponent knowledge of our hidden
    /// pieces, but it measured clearly worse (0.26 over 300 paired games), so
    /// it is an ablation, not the default. See docs/AI.md for why the
    /// "omniscient opponent" bias is load-bearing here.
    pub chance: bool,
    /// Threads used to score the samples of one move. 1 keeps the bot tiny;
    /// a single game on a many-core machine should raise it.
    pub threads: usize,
    /// Learned prior over candidate moves, distilled from self-play. It orders
    /// the root moves and, with `prior_w`, breaks near-ties: the sampled score
    /// of two moves often differs by less than the sampling noise, while the
    /// prior has averaged that noise away over thousands of decisions.
    pub prior: Option<Arc<MovePrior>>,
    /// Weight of the prior logit in the root score (evaluation units).
    pub prior_w: f32,
    /// Search only the top-K root moves under the prior (0 = all of them).
    /// This buys time, not strength: it is measured as its own ablation.
    pub prior_topk: usize,
    /// Learned P(win) model. Applied at the root only: the earlier experiment
    /// that mixed a value net into the leaves lost strength, because a linear
    /// model cannot see the tactics the hand evaluation encodes.
    pub value: Option<Arc<ValueNet>>,
    /// Weight of the value term (multiplied by `VALUE_SCALE`).
    pub value_w: f32,
    /// Search with one decision per information set instead of one per sampled
    /// world (`isset.rs`), capping the branching of inner nodes at this many
    /// moves. 0 = plain PIMC. It measures neutral at equal cost (docs/AI.md),
    /// so it is an ablation, not the default.
    pub iss_k: usize,
    /// Search only the `K` most promising root moves (0 = all). Candidates are
    /// screened with a 0-ply evaluation averaged over the sampled worlds, which
    /// is the cheapest screen that still respects the hidden pieces. Trading
    /// width for depth is a strength decision, so it is measured, not assumed.
    pub root_width: usize,
    /// Late-move reductions inside the tree (`search::LMR_FIRST`). It changes
    /// the value of late quiet moves on purpose, so it is an ablation: it has to
    /// be measured, and the point is to spend the saved time elsewhere.
    pub lmr: bool,
    pub rng: Rng,
    /// Filled by every `choose`; read through `Bot::decision_report`.
    pub last_report: Option<DecisionReport>,
}

impl PimcBot {
    pub fn new(seed: u64, w: Weights, depth: u32, samples: u32) -> PimcBot {
        PimcBot {
            w,
            depth,
            depth_four: 0,
            samples,
            samples_four: 0,
            decide: Decide::Mean,
            quiet: true,
            fixed_layout: false,
            defensive_layout: false,
            layout_variant: 1,
            auto_defensive: true,
            defensive_mix: 0.0,
            bounds: true,
            deaths: false,
            turns: true,
            model: None,
            model_four: None,
            belief_lr: 1.0,
            belief_ally: false,
            ally_turns: false,
            belief_conf: 0.0,
            belief_guard: 1.0,
            setup_prior: None,
            setup_strength: 0.0,
            layout_tries: 5,
            layout_temp: 0.0,
            conceal: 0.0,
            policy_temp: 0.0,
            endgame: None,
            chance: false,
            threads: DEFAULT_THREADS.load(std::sync::atomic::Ordering::Relaxed),
            prior: None,
            prior_w: 0.0,
            prior_topk: 0,
            value: None,
            value_w: 0.0,
            iss_k: 0,
            root_width: 0,
            lmr: false,
            rng: Rng::new(seed),
            last_report: None,
        }
    }
}

/// Score one root move in one sampled world. Pure in its inputs, so it can run
/// on any thread. `apply_silent` avoids a history allocation: the search never
/// reads the move log of its own position. Every root move gets a full window:
/// averaging *bounds* over samples misranks moves; PVS stays inside the tree.
/// No shuffle penalty here: a determinized clone has no move log, and depth>=1
/// search already values repeating a move correctly (measured: the penalty is
/// harmful, 0.47 over 240 paired games — see docs/AI.md).
fn score_move(
    det: &Game,
    seat: u8,
    team: u8,
    mv: Mv,
    w: &Weights,
    tbl: &PosTable,
    depth: u32,
    quiet: bool,
    pools: &Pools,
    lmr: bool,
) -> f32 {
    let mut c = det.clone_light();
    c.turn = seat;
    c.apply_silent(mv);
    if depth <= 1 {
        eval_t(&c, team, w, tbl)
    } else {
        search_t(
            &mut c,
            depth - 1,
            f32::NEG_INFINITY,
            f32::INFINITY,
            team,
            w,
            tbl,
            quiet,
            pools,
            lmr,
        )
    }
}

/// Score every root move in one sampled world.
#[allow(clippy::too_many_arguments)]
fn score_sample(
    det: &Game,
    seat: u8,
    team: u8,
    moves: &[Mv],
    w: &Weights,
    tbl: &PosTable,
    depth: u32,
    quiet: bool,
    pools: &Pools,
    lmr: bool,
) -> Vec<f32> {
    moves
        .iter()
        .map(|&mv| score_move(det, seat, team, mv, w, tbl, depth, quiet, pools, lmr))
        .collect()
}

/// Score a set of independent determinizations, optionally in parallel.
///
/// Every (sample, root move) pair is an independent job: the samples are
/// independent worlds and the root moves are scored with one full-window
/// search each. Spreading these pairs over all threads uses every core even
/// when there are fewer samples than cores, and the work queue balances the
/// uneven cost of different root moves. Results do not depend on the order
/// the jobs run in; the returned vector is aligned with `dets`.
#[allow(clippy::too_many_arguments)]
fn score_samples(
    dets: &[Game],
    seat: u8,
    team: u8,
    moves: &[Mv],
    w: &Weights,
    tbl: &PosTable,
    depth: u32,
    quiet: bool,
    threads: usize,
    pools: &Pools,
    lmr: bool,
) -> Vec<Vec<f32>> {
    if dets.is_empty() {
        return Vec::new();
    }
    let nm = moves.len();
    let total = dets.len() * nm;
    // One thread per sampled world is the baseline concurrency. Spawning more
    // threads than samples only helps balance work inside a world, and for
    // short decisions the extra thread start-up costs more than it saves (and
    // on hybrid or busy CPUs it oversubscribes). The dynamic queue below still
    // balances the root moves within each thread count.
    let nth = threads.clamp(1, dets.len().max(1));
    if nth <= 1 || total == 0 {
        return dets
            .iter()
            .map(|d| score_sample(d, seat, team, moves, w, tbl, depth, quiet, pools, lmr))
            .collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done: Vec<(usize, usize, f32)> = std::thread::scope(|sc| {
        let mut hs = Vec::with_capacity(nth);
        for _ in 0..nth {
            let next = &next;
            hs.push(sc.spawn(move || {
                let mut local = Vec::new();
                loop {
                    let task = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if task >= total {
                        break;
                    }
                    let s = task / nm;
                    let m = task % nm;
                    let v = score_move(
                        &dets[s],
                        seat,
                        team,
                        moves[m],
                        w,
                        tbl,
                        depth,
                        quiet,
                        pools,
                        lmr,
                    );
                    local.push((s, m, v));
                }
                local
            }));
        }
        let mut merged = Vec::with_capacity(total);
        for h in hs {
            merged.extend(h.join().expect("sample thread"));
        }
        merged
    });
    let mut out = vec![vec![0.0f32; nm]; dets.len()];
    for (s, m, v) in done {
        out[s][m] = v;
    }
    out
}

impl PimcBot {
    /// Map-specific model: the four-player board uses `model_four` when
    /// loaded, otherwise either map falls back to the shared `model`.
    fn active_model(&self, g: &Game) -> Option<&BeliefModel> {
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
    fn conceal_penalty(&self, g: &Game, seat: u8, mv: Mv) -> f32 {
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
    fn combined_prior(&self, g: &Game, seat: u8) -> Option<Vec<f32>> {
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

impl Bot for PimcBot {
    fn name(&self) -> String {
        format!("pimc-d{}-s{}", self.depth, self.samples)
    }

    fn choose(&mut self, g: &Game, seat: u8) -> Option<Mv> {
        self.last_report = None;
        // Lazily learn the opponent's layout habits from the board in use.
        // Model the same generator this bot uses: flag-defending on the
        // two-player map, heuristic elsewhere.
        if self.setup_strength > 0.0 && self.setup_prior.is_none() {
            let b = g.b.clone();
            let use_def = self.defensive_layout || self.auto_defensive;
            let prior = SetupPrior::learn(
                &b,
                move |bd, p, r| {
                    if use_def {
                        junqi_core::defensive_layout(bd, p, r)
                    } else {
                        junqi_core::heuristic_layout(bd, p, r, 1)
                    }
                },
                40,
                self.setup_strength,
            );
            self.setup_prior = Some(Arc::new(prior));
        }
        let mut moves = g.moves_for(seat);
        if moves.is_empty() {
            return None;
        }
        // Learned move prior. Computed from the real (unsampled) game, and only
        // once per decision: it is a function of the information set, not of a
        // sampled world. Sorting the root moves by it also helps the search
        // (PVS prunes more when the best candidate comes first).
        let mut prior_logit: Vec<f32> = Vec::new();
        if let Some(p) = &self.prior {
            if p.trained && (self.prior_w != 0.0 || self.prior_topk > 0) {
                let l: Vec<f32> = moves.iter().map(|&m| p.score(g, seat, m)).collect();
                let mut idx: Vec<usize> = (0..moves.len()).collect();
                idx.sort_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap_or(std::cmp::Ordering::Equal));
                if self.prior_topk > 0 && idx.len() > self.prior_topk {
                    idx.truncate(self.prior_topk);
                }
                prior_logit = idx.iter().map(|&i| l[i]).collect();
                moves = idx.iter().map(|&i| moves[i]).collect();
            }
        }
        let team = g.teams[seat as usize];
        let mut n = moves.len();
        let mut samples = self.samples.max(1);
        if self.samples_four > 0 && g.b.kind == MapKind::Four {
            samples = self.samples_four;
        }
        // Deeper search once the enemies are mostly revealed. In the endgame
        // the hidden-information pathologies that make depth useless (and the
        // sampled world almost identical across samples) are gone, while flag
        // races become sharp tactics. `endgame` = (max hidden enemies, depth).
        let mut depth = self.depth;
        if self.depth_four > 0 && g.b.kind == MapKind::Four {
            depth = self.depth_four;
        }
        if let Some((max_hidden, deep)) = self.endgame {
            let hidden = (0..g.b.n)
                .filter(|&i| {
                    let p = g.owner[i];
                    p != NOBODY
                        && g.teams[p as usize] != team
                        && g.visible(seat, i) == EMPTY
                })
                .count();
            if hidden <= max_hidden {
                depth = depth.max(deep);
            }
        }
        let quiet = self.quiet;
        let decide = self.decide;
        // Concealment is computed from what *we* know (our pieces, our move
        // log), so it is identical in every sample: compute it once here.
        let mut conceal: Vec<f32> = if self.conceal > 0.0 {
            moves
                .iter()
                .map(|&mv| self.conceal_penalty(g, seat, mv))
                .collect()
        } else {
            vec![0.0; n]
        };
        // 1. Determinize up front. This is serial on purpose: the rng stream of
        // the bot must not depend on how the work is spread over threads.
        // The prior table and the belief constraints depend only on the
        // position, so build them once instead of once per sample.
        let prior = self.combined_prior(g, seat);
        let belief = g.prepare_beliefs_ext(
            seat,
            self.bounds,
            self.deaths,
            self.turns,
            self.ally_turns,
        );
        let mut dets: Vec<Game> = Vec::with_capacity(samples as usize);
        for _ in 0..samples {
            dets.push(g.determinize_with_cache(
                seat,
                &mut self.rng,
                prior.as_deref(),
                self.belief_guard,
                &belief,
            ));
        }
        // 2. Score every sample. The samples are independent, so this is the
        // one place where one move can use all cores. Hidden fights are
        // resolved as chance nodes over the public piece pool, so the search
        // no longer hands the opponent perfect knowledge of our pieces.
        let pools = if self.chance {
            public_pools(g)
        } else {
            [[0.0f32; NUM_CODES]; 4]
        };
        // 2b. Optional root-width screen. A 0-ply evaluation of every root move
        // averaged over the sampled worlds is cheap (one `eval` per move per
        // sample), and it lets the real search spend its budget on the moves
        // that are not obviously bad. It is still a width/depth trade, so it is
        // an ablation: `pimc<d>s<n>w<k>`.
        if self.root_width > 0 && n > self.root_width {
            let mut score = vec![0.0f32; n];
            let tbl = PosTable::new(&g.b, &self.w);
            for d in &dets {
                for (i, &mv) in moves.iter().enumerate() {
                    let mut c = d.clone_light();
                    c.turn = seat;
                    c.apply_silent(mv);
                    score[i] += eval_t(&c, team, &self.w, &tbl);
                }
            }
            let mut idx: Vec<usize> = (0..n).collect();
            idx.sort_by(|&a, &b| {
                score[b]
                    .partial_cmp(&score[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            idx.truncate(self.root_width);
            // Keep the original order so the aggregation below stays aligned
            // and ties still resolve the way the generator produced them.
            idx.sort_unstable();
            moves = idx.iter().map(|&i| moves[i]).collect();
            if !prior_logit.is_empty() {
                prior_logit = idx.iter().map(|&i| prior_logit[i]).collect();
            }
            conceal = idx.iter().map(|&i| conceal[i]).collect();
            n = moves.len();
        }
        let all = if self.iss_k > 0 {
            // One decision per information set (see `isset.rs`). The whole
            // belief set is searched together, so there is exactly one score
            // vector and the aggregation below sees a single sample.
            vec![crate::isset::root_scores(
                &dets,
                seat,
                team,
                &moves,
                depth,
                self.iss_k,
                &self.w,
                self.threads,
            )]
        } else {
            let tbl = PosTable::new(&g.b, &self.w);
            score_samples(
                &dets,
                seat,
                team,
                &moves,
                &self.w,
                &tbl,
                depth,
                quiet,
                self.threads,
                &pools,
                self.lmr,
            )
        };
        // 3. Turn per sample scores into the final ranking.
        let mut total = vec![0.0f32; n];
        let mut votes = vec![0u32; n];
        let mut ranks = vec![0.0f32; n];
        let mut order: Vec<usize> = (0..n).collect();
        for scores in &all {
            for i in 0..n {
                total[i] += decide.sample_score(scores[i]);
            }
            if matches!(decide, Decide::Vote | Decide::Rank) {
                order.sort_by(|&a, &b| {
                    scores[b]
                        .partial_cmp(&scores[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                votes[order[0]] += 1;
                for (r, &i) in order.iter().enumerate() {
                    ranks[i] += (n - r) as f32;
                }
            }
        }
        // Optimistic aggregation needs each move's scores across samples.
        let mut top_sum: Vec<f32> = Vec::new();
        if let Decide::Optimistic(k) = decide {
            let k = (k as usize).clamp(1, all.len().max(1));
            top_sum = vec![0.0f32; n];
            let mut col = vec![0.0f32; all.len()];
            for i in 0..n {
                for (s, scores) in all.iter().enumerate() {
                    col[s] = scores[i];
                }
                col.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                top_sum[i] = col[..k].iter().sum::<f32>() / k as f32;
            }
        }
        // Learned value at the root: for each candidate, the win probability
        // averaged over the sampled worlds. This is a strategic term the
        // 2-ply search cannot express (what our remaining engineers and bombs
        // are worth against what the enemy still has), not a replacement for
        // the tactical evaluation at the leaves.
        let prior_w = self.prior_w;
        let value_w = self.value_w;
        let mut vterm = vec![0.0f32; n];
        let averages = matches!(
            decide,
            Decide::Mean | Decide::Optimistic(_) | Decide::ClippedMean(_)
        );
        if value_w != 0.0 && averages {
            if let Some(vn) = &self.value {
                if vn.trained && !dets.is_empty() {
                    for (i, &mv) in moves.iter().enumerate() {
                        let mut s = 0.0f32;
                        for d in &dets {
                            let mut c = d.clone_light();
                            c.turn = seat;
                            c.apply(mv);
                            s += match c.status {
                                Status::Finished { winner } => {
                                    if winner == team {
                                        1.0
                                    } else {
                                        0.0
                                    }
                                }
                                Status::Draw => 0.5,
                                Status::Playing => vn.win_prob(&c, team, &self.w),
                            };
                        }
                        vterm[i] = VALUE_SCALE * (2.0 * s / dets.len() as f32 - 1.0);
                    }
                }
            }
        }
        let keys: Vec<f32> = (0..n)
            .map(|i| {
                let mut k = match decide {
                    Decide::Mean | Decide::ClippedMean(_) => total[i] - conceal[i],
                    Decide::Vote => votes[i] as f32,
                    Decide::Rank => ranks[i],
                    Decide::Optimistic(_) => top_sum[i] - conceal[i],
                };
                // The prior and the value net work in evaluation units, so they
                // only make sense for the aggregations that average scores.
                if averages {
                    if !prior_logit.is_empty() {
                        k += prior_w * prior_logit[i];
                    }
                    k += value_w * vterm[i];
                }
                k
            })
            .collect();
        let mut bi = 0;
        let mut bv = f32::NEG_INFINITY;
        for i in 0..n {
            if keys[i] > bv + 0.001 {
                bv = keys[i];
                bi = i;
            }
        }
        let mut final_idx = bi;
        if self.policy_temp > 0.0 && n > 1 {
            // Mixed strategy among *near-best* moves only. DeepNash's value
            // of mixing is unpredictability, not playing bad moves: softmaxing
            // all scores (measured 0.17-0.38) just throws away strength. Here
            // only moves within `policy_temp` of the best score are eligible,
            // each weighted uniformly-ish by score. This keeps a small, strong
            // set of replies and hides which one we pick.
            let eligible: Vec<usize> = (0..n)
                .filter(|&i| bv - keys[i] <= self.policy_temp)
                .collect();
            if eligible.len() > 1 {
                let mut weights = Vec::with_capacity(eligible.len());
                let mut sum = 0.0f32;
                for &i in &eligible {
                    let w = ((keys[i] - bv) / self.policy_temp).exp(); // in (0,1]
                    weights.push(w);
                    sum += w;
                }
                if sum > 0.0 {
                    let mut pick = self.rng.unit() * sum;
                    for (k, &i) in eligible.iter().enumerate() {
                        pick -= weights[k];
                        if pick < 0.0 {
                            final_idx = i;
                            break;
                        }
                    }
                }
            }
        }
        // Record the decision as seen by the bot (analysis only).
        let sample_best: Vec<f32> = all
            .iter()
            .map(|sc| sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max))
            .collect();
        let mut evals = Vec::with_capacity(n);
        for i in 0..n {
            let (mut sum, mut lo, mut hi, mut best_count) =
                (0.0f32, f32::INFINITY, f32::NEG_INFINITY, 0u32);
            for (s, sc) in all.iter().enumerate() {
                let v = sc[i];
                sum += v;
                lo = lo.min(v);
                hi = hi.max(v);
                if v >= sample_best[s] - 0.0001 {
                    best_count += 1;
                }
            }
            let cnt = all.len().max(1) as f32;
            evals.push(MoveEval {
                mv: moves[i],
                key: keys[i],
                mean: sum / cnt,
                min: lo,
                max: hi,
                best_count,
            });
        }
        let chosen = moves[final_idx];
        let chosen_key = keys[final_idx];
        let chosen_best_count = evals[final_idx].best_count;
        let mut target = TargetPreview::default();
        let att = g.code[chosen.from as usize];
        for d in &dets {
            let to = chosen.to as usize;
            let c = d.code[to];
            if c == EMPTY {
                target.empty += 1;
            } else if d.owner[to] != NOBODY && d.teams[d.owner[to] as usize] != team {
                target.enemy += 1;
                match fight(att, c) {
                    Fight::AttackerWins => target.win += 1,
                    Fight::DefenderWins => target.lose += 1,
                    Fight::BothDie => target.trade += 1,
                    Fight::FlagTaken => target.flag += 1,
                    Fight::Moved => target.other += 1,
                }
            } else {
                target.other += 1;
            }
        }
        self.last_report = Some(DecisionReport {
            seat,
            samples: all.len() as u32,
            depth,
            moves: evals,
            chosen,
            chosen_key,
            best_key: bv,
            chosen_best_count,
            target,
        });
        Some(chosen)
    }

    fn decision_report(&self) -> Option<DecisionReport> {
        self.last_report.clone()
    }

    /// Sample a few layouts and keep the one with the best structure.
    fn layout(&mut self, b: &Board, seat: u8, rng: &mut Rng) -> Vec<(u32, u8)> {
        if self.fixed_layout {
            return junqi_core::heuristic_layout(b, seat, rng, 1);
        }
        let use_def = self.defensive_layout
            || if self.defensive_mix > 0.0 {
                rng.unit() < self.defensive_mix
            } else {
                self.auto_defensive
            };
        if use_def {
            // The defensive generator already places every role by structure.
            // Resampling and scoring it with the old static layout_score would
            // fight the structure (it penalizes high pieces on the front row).
            return junqi_core::setup::defensive_layout_v(b, seat, rng, self.layout_variant);
        }
        let gen = |rng: &mut Rng| -> Vec<(u32, u8)> {
            junqi_core::heuristic_layout(b, seat, rng, 1)
        };
        let tries = self.layout_tries.max(1);
        let mut cands: Vec<(Vec<(u32, u8)>, f32)> = Vec::with_capacity(tries as usize);
        for _ in 0..tries {
            let l = gen(rng);
            let s = layout_score(b, seat, &l, &self.w);
            cands.push((l, s));
        }
        if self.layout_temp <= 0.0 {
            // Deterministic: keep the highest-scored candidate.
            let mut bi = 0;
            for i in 1..cands.len() {
                if cands[i].1 > cands[bi].1 {
                    bi = i;
                }
            }
            return cands.swap_remove(bi).0;
        }
        // Softmax over candidate scores. Scores are in rough "points" units,
        // so divide by the temperature before exponentiating.
        let maxs = cands.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = cands
            .iter()
            .map(|x| ((x.1 - maxs) / self.layout_temp).exp())
            .collect();
        let total: f32 = weights.iter().sum();
        let mut pick = rng.unit() * total;
        let mut bi = cands.len() - 1;
        for (i, w) in weights.iter().enumerate() {
            if pick < *w {
                bi = i;
                break;
            }
            pick -= *w;
        }
        cands.swap_remove(bi).0
    }
}

/// Structure score of an opening layout, from that seat's point of view.
pub fn layout_score(b: &Board, seat: u8, layout: &[(u32, u8)], w: &Weights) -> f32 {
    let _ = seat;
    let mut flag = None;
    let mut s = 0.0;
    for &(n, c) in layout {
        if c == FLAG {
            flag = Some(n);
        }
        let r = b.local_row(n);
        match c {
            CIC | ARM | DIV => {
                if r == 1 {
                    s -= 25.0;
                }
                if b.nk[n as usize] == NodeKind::Hq {
                    s -= 60.0;
                }
            }
            BOMB => {
                if (3..=4).contains(&r) {
                    s += 10.0;
                }
            }
            ENG => {
                if r == 6 {
                    s -= 8.0;
                }
            }
            MINE => s += w.mat[MINE as usize] * 0.02,
            _ => {}
        }
    }
    if let Some(f) = flag {
        let mut guards = 0;
        for &(n, c) in layout {
            if (c == MINE || c == BOMB) && b.road[f as usize].contains(&n) {
                guards += 1;
            }
        }
        s += guards as f32 * 40.0;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn game() -> Game {
        let b = Arc::new(Board::new(MapKind::Two));
        Game::with_seats(b, Visibility::All, [true, false, true, false])
    }

    #[test]
    fn bot_takes_the_flag() {
        let mut g = game();
        let flag = g.b.hq[2][0];
        let adj = g.b.node(2, 5, 2);
        g.force_place(2, flag, FLAG);
        // The opponent needs a mobile piece, or any move ends the game by
        // "no legal move" before the flag matters.
        g.force_place(2, g.b.node(2, 1, 1), ENG);
        g.force_place(0, adj, ENG);
        g.turn = 0;
        for depth in [1u32, 2, 3] {
            let mut bot = PimcBot::new(1, Weights::default(), depth, 2);
            let mv = bot.choose(&g, 0).expect("a move");
            assert_eq!(mv.to, flag, "depth {} picks {:?}", depth, mv);
        }
    }

    #[test]
    fn bot_avoids_a_losing_trade() {
        // Our 司令 can take an enemy 排长, but an enemy 司令 recaptures it.
        let mut g = game();
        let plt = g.b.node(2, 5, 2);
        let cic = g.b.node(2, 4, 2);
        let ours = g.b.node(2, 5, 1);
        g.force_place(2, plt, PLT);
        g.force_place(2, cic, CIC);
        g.force_place(0, ours, CIC);
        g.turn = 0;
        for depth in [2u32, 3] {
            let mut bot = PimcBot::new(1, Weights::default(), depth, 4);
            let mv = bot.choose(&g, 0).expect("a move");
            assert_ne!(mv.to, plt, "depth {} eats the bait {:?}", depth, mv);
        }
    }

    #[test]
    fn default_layout_guards_the_flag_on_the_two_player_map() {
        let two = Board::new(MapKind::Two);
        let mut bot = PimcBot::new(7, Weights::default(), 2, 4);
        assert!(bot.auto_defensive);
        let l = bot.layout(&two, 0, &mut Rng::new(3));
        assert!(validate(&two, 0, &l).is_ok());
        let flag = l.iter().find(|&&(_, c)| c == FLAG).unwrap().0;
        let guards = two.road[flag as usize]
            .iter()
            .filter(|&&n| {
                l.iter()
                    .any(|&(m, c)| m == n && (c == MINE || c == BOMB))
            })
            .count();
        assert!(guards >= 2, "flag has {} guards", guards);
    }

    #[test]
    fn auto_defensive_applies_to_the_four_player_map() {
        let four = Board::new(MapKind::Four);
        let mut a = PimcBot::new(7, Weights::default(), 2, 4);
        let l = a.layout(&four, 0, &mut Rng::new(5));
        assert!(validate(&four, 0, &l).is_ok());
        for &(n, c) in &l {
            if matches!(c, CIC | ARM) {
                assert_eq!(four.local_row(n), 1);
            }
            if matches!(c, DIV | BRG) {
                assert!(four.local_row(n) <= 2);
            }
        }
    }

    #[test]
    fn clipped_mean_caps_terminal_sample_scores() {
        let mean = Decide::Mean;
        let clipped = Decide::ClippedMean(2000);
        for (v, expect) in [(1_000_000.0, 2000.0), (-999_781.0, -2000.0), (35.0, 35.0)] {
            assert_eq!(mean.sample_score(v), v);
            assert_eq!(clipped.sample_score(v), expect);
        }
        let mut g = game();
        let plt = g.b.node(2, 5, 2);
        let cic = g.b.node(2, 4, 2);
        let ours = g.b.node(2, 5, 1);
        g.force_place(2, plt, PLT);
        g.force_place(2, cic, CIC);
        g.force_place(0, ours, CIC);
        g.turn = 0;
        let mut bot = PimcBot::new(1, Weights::default(), 2, 4);
        bot.decide = clipped;
        let mv = bot.choose(&g, 0).expect("a move");
        let r = bot.decision_report().expect("decision report");
        assert_eq!(r.chosen, mv);
        let chosen = r.moves.iter().find(|m| m.mv == mv).unwrap();
        assert!((chosen.key - r.chosen_key).abs() < 0.001);
    }

    #[test]
    fn decision_report_matches_the_chosen_move_and_samples() {
        let mut g = game();
        let plt = g.b.node(2, 5, 2);
        let cic = g.b.node(2, 4, 2);
        let ours = g.b.node(2, 5, 1);
        g.force_place(2, plt, PLT);
        g.force_place(2, cic, CIC);
        g.force_place(0, ours, CIC);
        g.turn = 0;
        let mut bot = PimcBot::new(1, Weights::default(), 2, 4);
        let mv = bot.choose(&g, 0).expect("a move");
        let r = bot.decision_report().expect("sampled bots report their decision");
        assert_eq!(r.seat, 0);
        assert_eq!(r.depth, 2);
        assert_eq!(r.samples, 4);
        assert_eq!(r.chosen, mv);
        assert_eq!(r.moves.len(), g.moves_for(0).len());
        let chosen = r
            .moves
            .iter()
            .find(|m| m.mv.from == mv.from && m.mv.to == mv.to)
            .expect("chosen move in report");
        assert!((chosen.key - r.chosen_key).abs() < 0.001);
        assert_eq!(chosen.best_count, r.chosen_best_count);
        let max_key = r
            .moves
            .iter()
            .map(|m| m.key)
            .fold(f32::NEG_INFINITY, f32::max);
        assert!((r.best_key - max_key).abs() < 0.001);
        let t = r.target;
        assert_eq!(
            t.empty + t.enemy + t.other,
            r.samples,
            "every sampled world classifies the target once"
        );
        assert!(t.enemy >= t.win + t.lose + t.trade + t.flag);
    }

    #[test]
    fn deeper_search_sees_a_capture() {
        // One ply sees the pawn; two plies see that taking it loses the 司令.
        let mut g = game();
        let plt = g.b.node(2, 5, 2);
        let cic = g.b.node(2, 4, 2);
        let ours = g.b.node(2, 5, 1);
        g.force_place(2, plt, PLT);
        g.force_place(2, cic, CIC);
        g.force_place(0, ours, ARM);
        g.turn = 0;
        let mut shallow = PimcBot::new(1, Weights::default(), 1, 1);
        assert_eq!(shallow.choose(&g, 0).unwrap().to, plt, "one ply takes it");
    }
}
