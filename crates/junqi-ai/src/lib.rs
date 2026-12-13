pub mod arena;
pub mod belief;
pub mod learn;
pub mod bot;
pub mod eval;
pub mod explain;
pub mod search;
pub mod train;
pub mod tune;

pub use arena::{match_bots, play_game, GameResult, MatchStats};
pub use bot::{layout_score, Bot, Decide, GreedyBot, MctsBot, PimcBot, RandomBot};
pub use eval::{eval, quick_value, terms, Terms, Weights};
pub use explain::{explain, Explain};
pub use belief::{BeliefModel, NFEAT};
pub use learn::{learn_belief, LearnCfg, LearnLog};
pub use search::{search, WIN};
pub use train::{hill_climb, RoundLog, TrainCfg};
pub use tune::{spsa, to_source, TuneCfg, TuneLog};
