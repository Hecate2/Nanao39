pub mod arena;
pub mod belief;
pub mod learn;
pub mod bot;
pub mod eval;
pub mod explain;
pub mod progress;
pub mod search;
pub mod setup_prior;

pub use arena::{match_bots, play_game, GameResult, MatchStats};
pub use bot::{layout_score, set_default_threads, Bot, Decide, GreedyBot, PimcBot, RandomBot};
pub use eval::{eval, quick_value, terms, Terms, Weights};
pub use explain::{explain, Explain};
pub use belief::{features, BeliefModel, Sample, NFEAT};
pub use learn::{learn_belief, learn_belief_to, LearnCfg, LearnLog};
pub use search::{search, WIN};
