//! Post-game attribution: full-information evidence plus each bot's own view.
//!
//! The analyzer never changes a move. It records what the true board says and
//! what the acting bot's sampled decision report says, so a loss caused by an
//! unlucky hidden piece can be separated from a tactical blunder, a public-info
//! rule error, or a resource/positioning gap that material value misses.

use junqi_core::*;

use crate::bot::{DecisionReport, TargetPreview};
use crate::eval::{terms, PosTable, Terms, Weights};
use crate::search::search_t;

/// How many pieces of each role a seat or team still has.
#[derive(Clone, Debug, Default)]
pub struct SeatProfile {
    pub alive: bool,
    pub pieces: u16,
    pub mobile: u16,
    pub big: u16,
    pub top: u8,
    pub bombs: u8,
    pub engineers: u8,
    pub mines: u8,
    pub flag_guards: u8,
    pub mobility: u32,
}

/// True-board resources and static terms of one team.
#[derive(Clone, Debug, Default)]
pub struct SideProfile {
    pub seats_alive: u8,
    pub pieces: u16,
    pub mobile: u16,
    /// Ranks 6..9: 旅长, 师长, 军长, 司令.
    pub big: u16,
    pub top: u8,
    pub bombs: u8,
    pub engineers: u8,
    pub mines: u8,
    /// Own mines on road neighbours of own flags.
    pub flag_guards: u8,
    pub mobility: u32,
    /// Relative team advantage terms from the static evaluator.
    pub material: f32,
    pub position: f32,
    pub seats: [SeatProfile; 4],
}

/// Compare two sides field by field: positive means `a` has more.
#[derive(Clone, Debug, Default)]
pub struct ForceEdge {
    pub seats: i16,
    pub pieces: i16,
    pub mobile: i16,
    pub big: i16,
    pub top: i16,
    pub bombs: i16,
    pub engineers: i16,
    pub mines: i16,
    pub flag_guards: i16,
    pub mobility: i32,
}

pub fn edge(a: &SideProfile, b: &SideProfile) -> ForceEdge {
    ForceEdge {
        seats: a.seats_alive as i16 - b.seats_alive as i16,
        pieces: a.pieces as i16 - b.pieces as i16,
        mobile: a.mobile as i16 - b.mobile as i16,
        big: a.big as i16 - b.big as i16,
        top: a.top as i16 - b.top as i16,
        bombs: a.bombs as i16 - b.bombs as i16,
        engineers: a.engineers as i16 - b.engineers as i16,
        mines: a.mines as i16 - b.mines as i16,
        flag_guards: a.flag_guards as i16 - b.flag_guards as i16,
        mobility: a.mobility as i32 - b.mobility as i32,
    }
}

/// Profile one team from the true board. Scanning occupied nodes uses
/// `pieces`, so empty board squares cost nothing.
pub fn side_profile(g: &Game, team: u8, w: &Weights) -> SideProfile {
    let mut out = SideProfile::default();
    let mut flags = [None::<u8>; 4];
    for i in 0..g.b.n {
        let p = g.owner[i];
        if p as usize >= 4 || g.teams[p as usize] != team {
            continue;
        }
        let c = g.code[i];
        if c == EMPTY {
            continue;
        }
        let s = &mut out.seats[p as usize];
        s.alive = g.alive[p as usize];
        s.pieces += 1;
        match c {
            FLAG => flags[p as usize] = Some(i as u8),
            MINE => s.mines += 1,
            BOMB => s.bombs += 1,
            _ => {
                s.mobile += 1;
                let r = rank(c);
                if r >= 6 {
                    s.big += 1;
                }
                s.top = s.top.max(r);
                if c == ENG {
                    s.engineers += 1;
                }
            }
        }
    }
    for p in 0..4usize {
        let s = &mut out.seats[p];
        if !s.alive || s.pieces == 0 {
            continue;
        }
        out.seats_alive += 1;
        out.pieces += s.pieces;
        out.mobile += s.mobile;
        out.big += s.big;
        out.top = out.top.max(s.top);
        out.bombs += s.bombs;
        out.engineers += s.engineers;
        out.mines += s.mines;
        if let Some(flag) = flags[p] {
            for &nb in &g.b.road[flag as usize] {
                if g.owner[nb as usize] == p as u8 && g.code[nb as usize] == MINE {
                    s.flag_guards += 1;
                }
            }
        }
        out.flag_guards += s.flag_guards;
        s.mobility = g.moves_for(p as u8).len() as u32;
        out.mobility += s.mobility;
    }
    let t = terms(g, team, w);
    out.material = t.material;
    out.position = t.position;
    out
}

/// Immediate flag-capturing moves available to `seat` on the true board.
pub fn flag_captures(g: &Game, seat: u8) -> Vec<Mv> {
    if g.status != Status::Playing || !g.seats[seat as usize] || !g.alive[seat as usize] {
        return Vec::new();
    }
    let team = g.teams[seat as usize];
    g.moves_for(seat)
        .into_iter()
        .filter(|m| {
            let to = m.to as usize;
            g.code[to] == FLAG
                && g.owner[to] != NOBODY
                && g.teams[g.owner[to] as usize] != team
        })
        .collect()
}

/// Immediate enemy flag captures against `team` on the true board:
/// `(attacker seat, victim seat, move)`.
pub fn team_flag_threats(g: &Game, team: u8) -> Vec<(u8, u8, Mv)> {
    let mut out = Vec::new();
    for p in 0..4u8 {
        if g.teams[p as usize] == team {
            continue;
        }
        for m in flag_captures(g, p) {
            let vic = g.owner[m.to as usize];
            if vic != NOBODY && g.teams[vic as usize] == team {
                out.push((p, vic, m));
            }
        }
    }
    out
}

/// Legal moves of `seat` that leave its team with no immediate enemy flag
/// capture on the true board. Diagnostics only: the bot never sees this.
pub fn team_defenses(g: &Game, seat: u8) -> Vec<Mv> {
    let team = g.teams[seat as usize];
    if team_flag_threats(g, team).is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for m in g.moves_for(seat) {
        let mut c = g.clone_light();
        c.turn = seat;
        c.apply_silent(m);
        if c.status != Status::Playing || team_flag_threats(&c, team).is_empty() {
            out.push(m);
        }
    }
    out
}

/// Does another seat of `mover`'s team still get a turn before `attacker` can
/// execute the flag capture? If so, skipping a defense now is not yet fatal.
pub fn team_turn_before(g: &Game, mover: u8, attacker: u8) -> bool {
    let team = g.teams[mover as usize];
    let mut p = (mover + 1) % 4;
    while p != attacker {
        if g.seats[p as usize] && g.alive[p as usize] && g.teams[p as usize] == team {
            return true;
        }
        p = (p + 1) % 4;
    }
    false
}

/// True full-information value of every legal move, including the opponent's
/// `depth`-ply reply. Uses the real pieces; zero public pools disable chance
/// nodes in the search.
pub fn true_move_scores(g: &Game, seat: u8, depth: u32, w: &Weights) -> Vec<(Mv, f32)> {
    let team = g.teams[seat as usize];
    let moves = g.moves_for(seat);
    let tbl = PosTable::new(&g.b, w);
    let pools = [[0.0f32; NUM_CODES]; 4];
    moves
        .into_iter()
        .map(|mv| {
            let mut c = g.clone_light();
            c.turn = seat;
            c.apply_silent(mv);
            let v = search_t(
                &mut c,
                depth,
                f32::NEG_INFINITY,
                f32::INFINITY,
                team,
                w,
                &tbl,
                true,
                &pools,
                false,
            );
            (mv, v)
        })
        .collect()
}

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

#[cfg(test)]
mod tests {
    use super::*;

    fn profile_test_game() -> Game {
        let b = std::sync::Arc::new(Board::new(MapKind::Four));
        let mut g = Game::with_seats(b, Visibility::Dark, [true; 4]);
        // Put minimal pieces directly to test counting, not legality of setup.
        let flag0 = g.b.hq[0][0];
        g.force_place(0, flag0, FLAG);
        let adj = g.b.road[flag0 as usize][0];
        g.force_place(0, adj, MINE);
        let other = (0..g.b.n).find(|&i| g.owner[i] == NOBODY).unwrap() as u32;
        g.force_place(0, other, CIC);
        let other2 = (0..g.b.n).find(|&i| g.owner[i] == NOBODY).unwrap() as u32;
        g.force_place(0, other2, ENG);
        g
    }

    #[test]
    fn profile_counts_roles_and_guard_mines() {
        let g = profile_test_game();
        let p = side_profile(&g, 0, &Weights::default());
        assert_eq!(p.seats_alive, 1);
        assert_eq!(p.pieces, 4);
        assert_eq!(p.mobile, 2);
        assert_eq!(p.big, 1);
        assert_eq!(p.top, 9);
        assert_eq!(p.engineers, 1);
        assert_eq!(p.mines, 1);
        assert_eq!(p.flag_guards, 1, "mine next to flag counts as guard");
        let e = edge(&p, &SideProfile::default());
        assert_eq!(e.pieces, 4);
        assert_eq!(e.seats, 1);
    }

    fn flag_capture_game(vis: Visibility) -> (Game, u32) {
        let b = std::sync::Arc::new(Board::new(MapKind::Two));
        let mut g = Game::with_seats(b, vis, [true, false, true, false]);
        let flag = g.b.hq[2][0];
        let adj = g.b.node(2, 5, 2);
        g.force_place(2, flag, FLAG);
        g.force_place(2, g.b.node(2, 1, 1), ENG);
        g.force_place(0, adj, ENG);
        g.force_place(0, g.b.node(0, 1, 1), PLT);
        g.turn = 0;
        (g, flag)
    }

    fn report_for(chosen: Mv, other: Mv, chosen_key: f32, best_key: f32) -> DecisionReport {
        let eval = |mv: Mv, key: f32| crate::bot::MoveEval {
            mv,
            key,
            mean: key,
            min: key,
            max: key,
            best_count: 1,
        };
        DecisionReport {
            seat: 0,
            samples: 2,
            depth: 3,
            moves: vec![eval(chosen, chosen_key), eval(other, best_key)],
            chosen,
            chosen_key,
            best_key,
            chosen_best_count: 1,
            target: Default::default(),
        }
    }

    #[test]
    fn known_flag_skip_is_not_public_tactic_when_own_view_rejects_it() {
        let (g, flag) = flag_capture_game(Visibility::All);
        let mv = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.to != flag)
            .expect("a non-capture move");
        let cap = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.to == flag)
            .expect("flag capture available");
        let report = report_for(mv, cap, -5.0, -5.0);
        let cfg = AuditCfg {
            regret_threshold: 1.0,
            ..AuditCfg::default()
        };
        let a = audit_move(&g, 0, mv, Some(&report), &cfg, &Weights::default());
        assert!(a.missed_known_flag);
        assert!(a.true_regret > 40.0, "skipping a winning capture costs {}", a.true_regret);
        assert_eq!(a.causes, vec![Cause::HiddenInfo]);
        assert!(!a.causes.contains(&Cause::PublicTactic));
    }

    #[test]
    fn own_decision_is_separated_from_hidden_information() {
        let (g, flag) = flag_capture_game(Visibility::All);
        let mv = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.to != flag)
            .expect("a non-capture move");
        let cap = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.to == flag)
            .expect("flag capture available");
        let report = report_for(mv, cap, -15.0, -5.0);
        let cfg = AuditCfg {
            regret_threshold: 1.0,
            ..AuditCfg::default()
        };
        let a = audit_move(&g, 0, mv, Some(&report), &cfg, &Weights::default());
        assert_eq!(a.causes, vec![Cause::OwnDecision]);
    }

    #[test]
    fn known_suicidal_attack_is_a_public_tactic() {
        let b = std::sync::Arc::new(Board::new(MapKind::Two));
        let mut g = Game::with_seats(b, Visibility::All, [true, false, true, false]);
        let target = g.b.node(2, 5, 2);
        let from = g.b.node(2, 5, 1);
        g.force_place(2, target, CIC);
        g.force_place(0, from, PLT);
        g.force_place(0, g.b.node(0, 5, 1), PLT);
        g.turn = 0;
        let mv = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.from == from && m.to == target)
            .expect("attack move");
        let cfg = AuditCfg {
            regret_threshold: 1.0,
            ..AuditCfg::default()
        };
        let a = audit_move(&g, 0, mv, None, &cfg, &Weights::default());
        assert!(a.known_suicide);
        assert!(a.true_regret >= 1.0, "regret {}", a.true_regret);
        assert!(a.causes.contains(&Cause::PublicTactic), "{:?}", a.causes);
        assert!(!a.causes.contains(&Cause::HiddenInfo));
        assert!(!a.causes.contains(&Cause::OwnDecision));
    }

    #[test]
    fn terminal_flag_capture_has_no_structural_warning() {
        let (g, flag) = flag_capture_game(Visibility::All);
        let mv = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.to == flag)
            .expect("flag capture");
        let cfg = AuditCfg {
            regret_threshold: 1.0,
            ..AuditCfg::default()
        };
        let a = audit_move(&g, 0, mv, None, &cfg, &Weights::default());
        assert!(a.chosen_captures_flag);
        assert!(!a.loss_guard_mine && !a.loss_last_engineer && !a.loss_last_bomb);
        assert!(!a.suspicious(), "unexpected causes {:?}", a.causes);
    }

    #[test]
    fn flag_threat_and_defense_helpers_agree() {
        let b = std::sync::Arc::new(Board::new(MapKind::Four));
        let mut g = Game::with_seats(b, Visibility::Dark, [true; 4]);
        let flag = g.b.hq[0][0];
        g.force_place(0, flag, FLAG);
        // Enemy engineer adjacent to the flag: legal immediate capture.
        let nb = g.b.road[flag as usize][0];
        g.force_place(1, nb, ENG);
        g.turn = 0;
        let threats = team_flag_threats(&g, 0);
        assert!(!threats.is_empty());
        assert_eq!(threats[0].0, 1);
        assert!(flag_captures(&g, 1).iter().any(|m| m.to == flag));
    }
}
