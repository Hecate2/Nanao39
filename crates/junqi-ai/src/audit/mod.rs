//! Post-game attribution: full-information evidence plus each bot's own view.
//!
//! The analyzer never changes a move. It records what the true board says and
//! what the acting bot's sampled decision report says, so a loss caused by an
//! unlucky hidden piece can be separated from a tactical blunder, a public-info
//! rule error, or a resource/positioning gap that material value misses.

mod attribution;
mod evidence;

pub use attribution::{audit_move, own_view, AuditCfg, Cause, MoveAudit, OwnView};
pub use evidence::{
    edge, flag_captures, side_profile, team_defenses, team_flag_threats,
    team_turn_before, true_move_scores, ForceEdge, SeatProfile, SideProfile,
};

#[cfg(test)]
mod tests;
