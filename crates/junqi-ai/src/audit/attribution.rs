use junqi_core::*;

use crate::bot::{DecisionReport, TargetPreview};
use crate::eval::{terms, Terms, Weights};

use super::evidence::{edge, flag_captures, side_profile, team_defenses, team_flag_threats, team_turn_before, true_move_scores, ForceEdge, SideProfile};

/// The bot's own view of its decision, extracted from its sample report.
#[derive(Clone, Debug)]
pub struct OwnView {
    pub samples: u32,
    pub depth: u32,
    pub chosen_key: f32,
    pub best_key: f32,
    pub chosen_mean: f32,
    pub chosen_min: f32,
    pub chosen_max: f32,
    pub chosen_best_count: u32,
    /// Best alternative by the bot's own selection key:
    /// `(move, key, mean, min)`.
    pub best_alt: Option<(Mv, f32, f32, f32)>,
    pub chosen_is_best: bool,
    /// How the sampled worlds saw the chosen move's target square.
    pub target: TargetPreview,
}

pub fn own_view(report: &DecisionReport) -> OwnView {
    let chosen = report
        .moves
        .iter()
        .find(|m| m.mv.from == report.chosen.from && m.mv.to == report.chosen.to);
    let mut best_alt: Option<(Mv, f32, f32, f32)> = None;
    for m in &report.moves {
        if m.mv.from == report.chosen.from && m.mv.to == report.chosen.to {
            continue;
        }
        let better = match best_alt {
            None => true,
            Some((_, k, _, _)) => m.key > k,
        };
        if better {
            best_alt = Some((m.mv, m.key, m.mean, m.min));
        }
    }
    OwnView {
        samples: report.samples,
        depth: report.depth,
        chosen_key: report.chosen_key,
        best_key: report.best_key,
        chosen_mean: chosen.map(|m| m.mean).unwrap_or(0.0),
        chosen_min: chosen.map(|m| m.min).unwrap_or(0.0),
        chosen_max: chosen.map(|m| m.max).unwrap_or(0.0),
        chosen_best_count: report.chosen_best_count,
        best_alt,
        chosen_is_best: report.best_key - report.chosen_key <= 0.01,
        target: report.target,
    }
}

/// Why a move looked suspicious, attributed from public facts and the bot's
/// own sampled view rather than from hindsight alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    /// Wrong even with public information: attacked a publicly known stronger
    /// piece or mine, or skipped the last-line defense against a publicly
    /// identified attacker. A skipped known flag is only a public event; if
    /// the bot's own deeper sampled search rejected the capture, the cause is
    /// HiddenInfo/OwnDecision instead (capturing can expose the own flag).
    PublicTactic,
    /// True-board regret is large, but the bot's own sampled worlds ranked
    /// the chosen move best: the loss came from hidden information or from
    /// samples/models that missed the danger. Not automatically a "dumb" rule.
    HiddenInfo,
    /// The bot's own report shows the chosen move was not its best-scoring
    /// move (e.g. mixing temperature or a tie-breaking defect).
    OwnDecision,
    /// Force edge or placement got worse (or a scarce resource was lost);
    /// shown even when a public blunder already explains the regret.
    PositionOrForce,
    /// The move spent scarce resources while already outnumbered (1v2) or
    /// carrying a very weak ally; action economy matters more here.
    Outnumbered,
}

/// Diagnostics for one decision on the true board.
#[derive(Clone, Debug)]
pub struct MoveAudit {
    pub seat: u8,
    pub team: u8,
    pub chosen: Mv,
    pub before: [SideProfile; 2],
    pub after: [SideProfile; 2],
    pub terms_delta: Terms,
    pub can_capture_flag: bool,
    pub chosen_captures_flag: bool,
    pub missed_known_flag: bool,
    pub missed_hidden_flag: bool,
    pub known_suicide: bool,
    pub threats_before: Vec<(u8, u8, Mv)>,
    pub threat_public: bool,
    pub defenses: Vec<Mv>,
    pub last_line_miss: bool,
    pub true_chosen: f32,
    pub true_best: f32,
    pub true_best_mv: Mv,
    pub true_regret: f32,
    pub own: Option<OwnView>,
    /// True enemy piece on the chosen target square whose rank the moving
    /// seat could not identify (the bot sees an occupied hidden-rank piece).
    pub chosen_hidden_target: bool,
    pub chosen_target_enemy: bool,
    pub chosen_lost_piece: bool,
    pub chosen_took_piece: bool,
    pub true_best_hidden_target: bool,
    pub hidden_capture_after: bool,
    pub hidden_flag_threat_after: bool,
    pub loss_last_engineer: bool,
    pub loss_last_bomb: bool,
    pub loss_guard_mine: bool,
    pub force_edge_before: ForceEdge,
    pub force_edge_after: ForceEdge,
    pub one_vs_two: bool,
    pub weak_ally: bool,
    pub fewer_pieces_higher_top: bool,
    pub causes: Vec<Cause>,
}

#[derive(Clone, Copy, Debug)]
pub struct AuditCfg {
    /// Plies of true-board reply searched after each root move.
    pub true_depth: u32,
    /// Regret (in evaluator points) that counts as a significant true-board
    /// loss. A minor piece is 30-55 points.
    pub regret_threshold: f32,
    /// Static position drop that counts as a placement warning.
    pub pos_threshold: f32,
}

impl Default for AuditCfg {
    fn default() -> Self {
        AuditCfg {
            true_depth: 1,
            regret_threshold: 40.0,
            pos_threshold: 20.0,
        }
    }
}

fn team_has_weak_ally(p: &SideProfile, seat: u8) -> bool {
    p.seats.iter().enumerate().any(|(s, x)| {
        s != seat as usize && x.alive && x.pieces > 0 && (x.mobile <= 1 || x.pieces <= 2)
    })
}

/// Audit one move. The caller passes the true game before the move, the move
/// the bot selected, and optionally the bot's own decision report.
pub fn audit_move(
    g: &Game,
    seat: u8,
    mv: Mv,
    report: Option<&DecisionReport>,
    cfg: &AuditCfg,
    w: &Weights,
) -> MoveAudit {
    let team = g.teams[seat as usize] as usize;
    let enemy = 1 - team;
    let piece = g.code[mv.from as usize];
    let before = [side_profile(g, 0, w), side_profile(g, 1, w)];

    let can_capture = flag_captures(g, seat);
    let chosen_captures = can_capture
        .iter()
        .any(|m| m.from == mv.from && m.to == mv.to);
    let missed_known_flag = !chosen_captures
        && can_capture
            .iter()
            .any(|m| g.visible(seat, m.to as usize) == FLAG);
    let missed_hidden_flag = !chosen_captures && !missed_known_flag && !can_capture.is_empty();

    let threats_before = team_flag_threats(g, team as u8);
    let defenses = if threats_before.is_empty() {
        Vec::new()
    } else {
        team_defenses(g, seat)
    };
    let defended = defenses.iter().any(|m| m.from == mv.from && m.to == mv.to);
    let threat_public = threats_before
        .iter()
        .any(|&(_, _, m)| g.visible(seat, m.from as usize) == g.code[m.from as usize]);

    // True-board target facts, independent of the bot's sampled worlds.
    let enemy_there = g.owner[mv.to as usize] != NOBODY
        && g.teams[g.owner[mv.to as usize] as usize] != team as u8;
    let target_visible = if enemy_there {
        g.visible(seat, mv.to as usize)
    } else {
        EMPTY
    };
    let target_floor = if enemy_there {
        g.rank_floor(seat, mv.to)
    } else {
        0
    };
    let known_suicide = if !enemy_there {
        false
    } else if target_visible == MINE {
        piece != ENG
    } else if target_visible == FLAG {
        false
    } else if target_visible != EMPTY {
        piece != BOMB && rank(piece) > 0 && rank(target_visible) > rank(piece)
    } else {
        piece != BOMB && rank(piece) > 0 && target_floor > rank(piece)
    };

    // Apply the chosen move on the true board for the after profile.
    let mut after_g = g.clone_light();
    after_g.turn = seat;
    after_g.apply_silent(mv);
    let after = [
        side_profile(&after_g, 0, w),
        side_profile(&after_g, 1, w),
    ];
    let tb = terms(g, team as u8, w);
    let ta = terms(&after_g, team as u8, w);
    let terms_delta = Terms {
        material: ta.material - tb.material,
        position: ta.position - tb.position,
        risk: ta.risk - tb.risk,
        flag: ta.flag - tb.flag,
        coop: ta.coop - tb.coop,
    };

    // Last-line defense failure: after our non-defensive move, an immediate
    // capture remains and no teammate gets a turn before that attacker acts.
    let last_line_miss = if !threats_before.is_empty()
        && !defenses.is_empty()
        && !defended
        && !chosen_captures
    {
        team_flag_threats(&after_g, team as u8)
            .iter()
            .any(|&(att, _, _)| !team_turn_before(g, seat, att))
    } else {
        false
    };

    let scores = true_move_scores(g, seat, cfg.true_depth, w);
    let mut true_chosen = f32::NEG_INFINITY;
    let mut true_best = f32::NEG_INFINITY;
    let mut true_best_mv = mv;
    for &(m, v) in &scores {
        if m.from == mv.from && m.to == mv.to {
            true_chosen = v;
        }
        if v > true_best {
            true_best = v;
            true_best_mv = m;
        }
    }
    let true_regret = (true_best - true_chosen).max(0.0);
    let own = report.map(own_view);
    let best_to = true_best_mv.to as usize;
    let best_enemy_there = g.owner[best_to] != NOBODY
        && g.teams[g.owner[best_to] as usize] != team as u8;
    let true_best_hidden_target = best_enemy_there && g.visible(seat, best_to) == EMPTY;
    let chosen_hidden_target = enemy_there && target_visible == EMPTY;

    let be = edge(&before[team], &before[enemy]);
    let ae = edge(&after[team], &after[enemy]);

    // A resource/placement warning only makes sense for a move that leaves
    // the game running and did not itself capture the flag.
    let structural_valid = after_g.status == Status::Playing && !chosen_captures;
    let lost = |b: &SideProfile, a: &SideProfile, key: fn(&SideProfile) -> u16| key(b) > 0 && key(a) == 0;
    let loss_last_engineer = structural_valid
        && lost(&before[team], &after[team], |p| p.engineers as u16)
        && after[enemy].mines > 0;
    let loss_last_bomb = structural_valid
        && lost(&before[team], &after[team], |p| p.bombs as u16)
        && after[enemy].big > 0;
    let loss_guard_mine = structural_valid && after[team].flag_guards < before[team].flag_guards;
    let chosen_lost_piece = after_g.status == Status::Playing
        && after[team].pieces < before[team].pieces
        && !chosen_captures;
    let chosen_took_piece = after_g.status == Status::Playing
        && after[enemy].pieces < before[enemy].pieces
        && !chosen_captures;
    // An immediate favorable enemy capture available after the chosen move
    // whose attacker was hidden from the bot.
    let hidden_flag_threat_after = if after_g.status == Status::Playing {
        team_flag_threats(&after_g, team as u8)
            .iter()
            .any(|&(_, _, m)| g.visible(seat, m.from as usize) != g.code[m.from as usize])
    } else {
        false
    };
    let hidden_capture_after = if after_g.status == Status::Playing {
        let mut found = false;
        'outer: for p in 0..4u8 {
            if p == seat || g.teams[p as usize] == team as u8 || !g.alive[p as usize] {
                continue;
            }
            for m in after_g.moves_for(p) {
                let to = m.to as usize;
                if after_g.owner[to] == NOBODY
                    || g.teams[after_g.owner[to] as usize] == g.teams[p as usize]
                {
                    continue;
                }
                let def = after_g.code[to];
                if def == FLAG {
                    continue;
                }
                let att = after_g.code[m.from as usize];
                if matches!(fight(att, def), Fight::AttackerWins | Fight::BothDie)
                    && g.visible(seat, m.from as usize) != att
                {
                    found = true;
                    break 'outer;
                }
            }
        }
        found
    } else {
        false
    };

    // A resource/placement warning: material did not improve enough to pay
    // for losing force edge, top rank, guards, or placement.
    let edge_worsened = ae.pieces < be.pieces
        || ae.mobile < be.mobile
        || ae.big < be.big
        || ae.top < be.top
        || ae.bombs < be.bombs
        || ae.engineers < be.engineers
        || ae.flag_guards < be.flag_guards;
    let structure_bad = structural_valid
        && ((terms_delta.material >= 0.0 && edge_worsened)
            || terms_delta.position <= -cfg.pos_threshold
            || loss_last_engineer
            || loss_last_bomb
            || loss_guard_mine);

    let one_vs_two = before[team].seats_alive < before[enemy].seats_alive
        || after[team].seats_alive < after[enemy].seats_alive;
    let weak_ally = team_has_weak_ally(&before[team], seat);
    let outnumbered = one_vs_two || weak_ally;
    let fewer_pieces_higher_top = before[team].pieces < before[enemy].pieces
        && before[team].top > before[enemy].top;

    let significant = true_regret >= cfg.regret_threshold;
    // A public-fact blunder must be decidable from public information alone:
    // a visible stronger defender/mine, or a last-line threat from a publicly
    // identified attacker. A known flag capture that the bot's own sampled
    // worlds rejected for a deeper reason is attributed to the belief view.
    let public_rule_event = known_suicide || (last_line_miss && threat_public);
    let public_tactic = significant && public_rule_event;

    let mut causes = Vec::new();
    if significant {
        if let Some(o) = &own {
            if !o.chosen_is_best {
                causes.push(Cause::OwnDecision);
            } else if public_tactic {
                causes.push(Cause::PublicTactic);
            } else {
                causes.push(Cause::HiddenInfo);
            }
        } else if public_tactic {
            causes.push(Cause::PublicTactic);
        } else {
            causes.push(Cause::HiddenInfo);
        }
        if structure_bad {
            causes.push(Cause::PositionOrForce);
        }
        if outnumbered {
            causes.push(Cause::Outnumbered);
        }
    }
    MoveAudit {
        seat,
        team: team as u8,
        chosen: mv,
        before,
        after,
        terms_delta,
        can_capture_flag: !can_capture.is_empty(),
        chosen_captures_flag: chosen_captures,
        missed_known_flag,
        missed_hidden_flag,
        known_suicide,
        chosen_hidden_target,
        chosen_target_enemy: enemy_there,
        chosen_lost_piece,
        chosen_took_piece,
        true_best_hidden_target,
        hidden_capture_after,
        hidden_flag_threat_after,
        threats_before,
        threat_public,
        defenses,
        last_line_miss,
        true_chosen,
        true_best,
        true_best_mv,
        true_regret,
        own,
        loss_last_engineer,
        loss_last_bomb,
        loss_guard_mine,
        force_edge_before: be,
        force_edge_after: ae,
        one_vs_two,
        weak_ally,
        fewer_pieces_higher_top,
        causes,
    }
}

impl MoveAudit {
    pub fn suspicious(&self) -> bool {
        !self.causes.is_empty()
    }
}
