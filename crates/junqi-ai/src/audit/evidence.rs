use junqi_core::*;

use crate::eval::{terms, PosTable, Weights};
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
