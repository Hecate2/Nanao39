use super::*;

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

