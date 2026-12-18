//! Bots: random, greedy, sampled search (PIMC) and a Monte-Carlo baseline.

use std::sync::Arc;

use junqi_core::*;

use crate::belief::{candidate_mask, features, BeliefModel};
use crate::eval::{eval_t, PosTable, Weights};
use crate::net::{MovePrior, ValueMlp, ValueNet, VALUE_SCALE};
use crate::search::{public_pools, search_t, Pools};
use crate::setup_prior::SetupPrior;

mod basic;
mod belief;
mod layout;
mod report;
mod search;

pub use basic::{shuffle_penalty, Bot, GreedyBot, RandomBot};
pub use layout::{layout_score, load_layout_pool, LayoutPool};
pub use report::{DecisionReport, MoveEval, TargetPreview};
pub use search::Decide;
use search::score_samples;

#[cfg(test)]
mod tests;

/// Strong structural guard prior used by the canonical default bots (CLI
/// `pimc`, server `hard`/`master`/default profiles). It encodes the fact that
/// the three mines screen the flag. `PimcBot::new` keeps 1.0 so the named
/// historical baselines and ablations stay reproducible; set this explicitly
/// (or via `pimc2g<N>` / `pimc2bg<N>`) to opt in.
pub const DEFAULT_BELIEF_GUARD: f32 = 128.0;


/// Threads a new `PimcBot` starts with. One game on a many-core machine sets
/// this once at startup; a self-play worker keeps it at 1.
pub static DEFAULT_THREADS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(1);

/// Set the thread count that every bot created afterwards will use.
pub fn set_default_threads(n: usize) {
    DEFAULT_THREADS.store(n.max(1), std::sync::atomic::Ordering::Relaxed);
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
    /// Optional board Transformer prior (DeepJunqi-style): one token per square,
    /// full self-attention, belief per hidden square. When present it replaces
    /// the per-piece model in `prior_table`, because it reads the whole board
    /// and can enforce the joint "only one commander" structure.
    pub board: Option<Arc<crate::board_model::BoardModel>>,
    /// Board Transformer for the four-player map (129 squares). Falls back to
    /// `board` when absent, and the model is rejected if its token count does
    /// not match the map, so a two-player file can never leak into a team game.
    pub board_four: Option<Arc<crate::board_model::BoardModel>>,
    /// How much of the per-piece posterior to mix into the board posterior
    /// (0 = board only, 1 = per-piece only). On the two-player map the board
    /// model loses to the conditional per-piece model head to head, so the
    /// blend is the interesting middle there.
    pub belief_mix: f32,
    /// Strength of the learned prior (0 = ignore it; 1.0 is the default).
    pub belief_lr: f32,
    /// Evaluate the belief model as a conditional softmax over the piece's
    /// public candidate-code set, matching conditional-softmax training.
    pub belief_cond: bool,
    /// Same conditional softmax, but only on the two-player map. The canonical
    /// default uses `belief-cond-two` there while the four-player map uses the
    /// board model (or its own per-piece models), so a single global switch
    /// would condition a model that was trained without it.
    pub belief_cond_two: bool,
    /// Rebalance the per-piece posteriors against each seat's remaining piece
    /// pool (`balance_counts`): the model reads pieces independently, so the
    /// joint "one commander" constraint has to be imposed afterwards.
    pub belief_joint: bool,
    /// Let the belief prior choose the flag's headquarters and mine squares
    /// (`determinize_with_cache_opt`), not just the remaining mobile pieces.
    /// Off by default so historical bots reproduce their documented results.
    pub belief_flag_mine: bool,
    /// When > 0, temper the belief posterior as `w ∝ p^belief_pow` instead of
    /// the linear `1 + lr*(12p-1)` blend. 1.0 is the posterior itself; below 1
    /// is flatter, above 1 is sharper. 0 keeps the historical transform.
    pub belief_pow: f32,
    /// World reweighting exponent for the whole-board posterior: after
    /// sampling worlds, weight each world's search scores by
    /// `exp(world_beta * log P(world))`, where `log P` sums the log prior of
    /// the hidden enemy assignments in that world. 0 = plain uniform average.
    pub world_beta: f32,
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
    /// Optional pool of human four-player layouts (local camp cells). When
    /// set, `layout` samples one template (and mirrors it with p=0.5).
    pub layout_pool: Option<Arc<LayoutPool>>,
    /// Also use `layout_pool` on the two-player map. The per-camp geometry and
    /// setup rules are identical on both maps, so the same human templates are
    /// legal there; off by default so historical two-player bots keep the
    /// flag-defending generator.
    pub layout_pool_two: bool,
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
    /// DeepNash-inspired regret-matching temperature over sampled worlds.
    /// For each world, measure each move's gap to that world's best move;
    /// average those regrets and sample proportionally to
    /// `exp(mean_regret / regret_temp)`. 0 = disabled (deterministic mean).
    pub regret_temp: f32,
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
    /// Deep value net (two ReLU hidden layers over 44 features). When present it
    /// replaces the linear `value` term: same decision rule, better calibrated
    /// P(win). Trained in `junqi-burn` on every position of self-play games.
    pub value_mlp: Option<Arc<ValueMlp>>,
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
            board: None,
            board_four: None,
            belief_mix: 0.0,
            belief_lr: 1.0,
            belief_cond: false,
            belief_cond_two: false,
            belief_joint: false,
            belief_flag_mine: false,
            belief_pow: 0.0,
            world_beta: 0.0,
            belief_ally: false,
            ally_turns: false,
            belief_conf: 0.0,
            belief_guard: 1.0,
            setup_prior: None,
            setup_strength: 0.0,
            layout_tries: 5,
            layout_pool: None,
            layout_pool_two: false,
            layout_temp: 0.0,
            conceal: 0.0,
            policy_temp: 0.0,
            regret_temp: 0.0,
            endgame: None,
            chance: false,
            threads: DEFAULT_THREADS.load(std::sync::atomic::Ordering::Relaxed),
            prior: None,
            prior_w: 0.0,
            prior_topk: 0,
            value: None,
            value_w: 0.0,
            value_mlp: None,
            iss_k: 0,
            root_width: 0,
            lmr: false,
            rng: Rng::new(seed),
            last_report: None,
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
            dets.push(g.determinize_with_cache_opt(
                seat,
                &mut self.rng,
                prior.as_deref(),
                self.belief_guard,
                &belief,
                self.belief_flag_mine,
            ));
        }
        // 1b. Optional world reweighting by the whole-board posterior. The
        // sampler already draws worlds from a prior-weighted distribution, but
        // averaging search scores equally binds the plan to every sampled world
        // alike; weighting by the log prior of each world's hidden assignment
        // sharpens toward the assignments the posterior considers most likely.
        let world_w: Vec<f32> = if self.world_beta > 0.0 && dets.len() > 1 {
            if let Some(pr) = prior.as_ref() {
                let mut logs = Vec::with_capacity(dets.len());
                for d in &dets {
                    let mut s = 0.0f32;
                    for i in 0..g.b.n {
                        let o = g.owner[i];
                        if o == NOBODY || o == seat || g.teams[o as usize] == team {
                            continue;
                        }
                        if g.visible(seat, i) != EMPTY {
                            continue;
                        }
                        let c = d.code[i] as usize;
                        if c > 0 && c < NUM_CODES {
                            s += pr[i * NUM_CODES + c].max(1e-6).ln();
                        }
                    }
                    logs.push(self.world_beta * s);
                }
                let mx = logs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut w: Vec<f32> = logs.iter().map(|v| (v - mx).exp()).collect();
                let sum: f32 = w.iter().sum();
                if sum > 0.0 {
                    let k = dets.len() as f32 / sum;
                    for x in &mut w {
                        *x *= k;
                    }
                } else {
                    w = vec![1.0; dets.len()];
                }
                w
            } else {
                vec![1.0; dets.len()]
            }
        } else {
            vec![1.0; dets.len()]
        };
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
        for (s_idx, scores) in all.iter().enumerate() {
            let w = if all.len() == world_w.len() {
                world_w[s_idx]
            } else {
                1.0
            };
            for i in 0..n {
                total[i] += w * decide.sample_score(scores[i]);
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
        if value_w != 0.0 && averages && !dets.is_empty() {
            if let Some(vm) = &self.value_mlp {
                // Probability-space average: P(win) per sampled world, then
                // forward to evaluation units. Averaging win probabilities is
                // not the same as averaging material scores, and the sigmoid
                // inside the mean is the "one-step policy improvement" term.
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
                            Status::Playing => vm.prob(&c, team, &self.w),
                        };
                    }
                    vterm[i] = VALUE_SCALE * (2.0 * s / dets.len() as f32 - 1.0);
                }
            } else if let Some(vn) = &self.value {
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
        if self.regret_temp > 0.0 && n > 1 && averages && !all.is_empty() {
            // DeepNash-style regret matching over the sampled worlds: for each
            // world, regret is the gap to that world's best move; average the
            // gaps and mix proportionally to exp(regret / temperature).
            let mut rg = vec![0.0f32; n];
            for scores in &all {
                let mut mx = f32::NEG_INFINITY;
                for i in 0..n {
                    mx = mx.max(scores[i] - conceal[i]);
                }
                for i in 0..n {
                    rg[i] += (scores[i] - conceal[i]) - mx;
                }
            }
            let m = rg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let temp = self.regret_temp.max(1e-6);
            let mut weights = Vec::with_capacity(n);
            let mut sum = 0.0f32;
            for &r in &rg {
                let w = ((r - m) / temp).exp();
                weights.push(w);
                sum += w;
            }
            if sum > 0.0 {
                let mut pick = self.rng.unit() * sum;
                for (i, &w) in weights.iter().enumerate() {
                    pick -= w;
                    if pick <= 0.0 {
                        final_idx = i;
                        break;
                    }
                }
            }
        } else if self.policy_temp > 0.0 && n > 1 {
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
        if b.kind == MapKind::Four || self.layout_pool_two {
            if let Some(pool) = &self.layout_pool {
                if !pool.is_empty() {
                    return layout::sample_layout_pool(pool, b, seat, rng);
                }
            }
        }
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

