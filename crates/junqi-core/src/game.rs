//! Game state, move generation, combat resolution and hidden information.

use std::mem::MaybeUninit;
use std::sync::Arc;

use crate::bits::Bits;
use crate::board::{Board, NodeKind, MAX_NODES};
use crate::piece::*;
use crate::rng::Rng;

pub const NOBODY: u8 = 4;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Visibility {
    /// 暗棋: only your own pieces are visible.
    Dark,
    /// 双明: your own and your ally's pieces are visible.
    Ally,
    /// 全明: every piece is visible.
    All,
}

impl Visibility {
    pub fn parse(s: &str) -> Option<Visibility> {
        match s {
            "dark" => Some(Visibility::Dark),
            "ally" | "double" => Some(Visibility::Ally),
            "all" | "open" => Some(Visibility::All),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Visibility::Dark => "dark",
            Visibility::Ally => "ally",
            Visibility::All => "all",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Status {
    Playing,
    Draw,
    Finished { winner: u8 },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reported {
    /// Both pieces are known, let the engine decide.
    Auto,
    Win,
    Lose,
    Both,
    Flag,
}

impl Reported {
    pub fn parse(s: &str) -> Option<Reported> {
        match s {
            "auto" | "" => Some(Reported::Auto),
            "win" | "ate" => Some(Reported::Win),
            "lose" | "eaten" => Some(Reported::Lose),
            "both" | "trade" => Some(Reported::Both),
            "flag" => Some(Reported::Flag),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Mv {
    pub from: u32,
    pub to: u32,
}

impl Mv {
    pub fn new(from: u32, to: u32) -> Mv {
        Mv { from, to }
    }
}

/// Upper bound on the legal moves of one seat. The four-country board has 129
/// nodes; an engineer that reached the shared railway can touch most of them,
/// but a whole army cannot.
pub const MAX_MOVES: usize = 384;

/// Move buffer that lives on the stack. The search visits hundreds of thousands
/// of nodes and allocating a `Vec` in each of them showed up as malloc traffic
/// in a profile (see docs/AI.md).
///
/// The array is *uninitialised* on purpose: writing `[Mv; 384]` zeroed 3 KB per
/// node, which the same profile caught as `memset`. Only the first `n` entries
/// are ever read.
pub struct MoveList {
    mv: [MaybeUninit<Mv>; MAX_MOVES],
    pub n: usize,
    /// Generation stops as soon as `n` reaches `limit`. `has_move` sets it to 1:
    /// it only needs to know whether *a* move exists, and `end_turn` runs on
    /// every applied move, i.e. twice per search node.
    limit: usize,
}

impl Default for MoveList {
    fn default() -> MoveList {
        MoveList::new()
    }
}

impl MoveList {
    pub fn new() -> MoveList {
        MoveList {
            mv: [MaybeUninit::uninit(); MAX_MOVES],
            n: 0,
            limit: MAX_MOVES,
        }
    }

    /// Stop generating after `limit` moves.
    pub fn with_limit(limit: usize) -> MoveList {
        let mut l = MoveList::new();
        l.limit = limit.min(MAX_MOVES);
        l
    }

    #[inline]
    pub fn clear(&mut self) {
        self.n = 0;
    }

    /// Push a move. Returns false when the caller's limit is reached, in which
    /// case generation must stop.
    #[inline]
    pub fn push(&mut self, m: Mv) -> bool {
        assert!(self.n < MAX_MOVES, "MoveList overflow");
        self.mv[self.n] = MaybeUninit::new(m);
        self.n += 1;
        self.n < self.limit
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    #[inline]
    pub fn get(&self, i: usize) -> Mv {
        debug_assert!(i < self.n);
        // SAFETY: only the first `n` entries are written; `Mv` is `Copy` and
        // every bit pattern is a valid `Mv`.
        unsafe { *self.mv[i].assume_init_ref() }
    }

    #[inline]
    pub fn set(&mut self, i: usize, m: Mv) {
        debug_assert!(i < self.n);
        self.mv[i] = MaybeUninit::new(m);
    }

    #[inline]
    pub fn swap(&mut self, i: usize, j: usize) {
        debug_assert!(i < self.n && j < self.n);
        self.mv.swap(i, j);
    }

    #[inline]
    pub fn as_slice(&self) -> &[Mv] {
        // SAFETY: the first `n` entries are initialised, and `Mv` has no
        // invalid bit patterns.
        unsafe { std::slice::from_raw_parts(self.mv.as_ptr() as *const Mv, self.n) }
    }

    /// Drop every move that does not capture.
    pub fn retain_captures(&mut self, g: &Game) {
        let mut k = 0;
        for i in 0..self.n {
            let m = self.get(i);
            if g.code[m.to as usize] != EMPTY {
                self.set(k, m);
                k += 1;
            }
        }
        self.n = k;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hist {
    pub player: u8,
    pub from: u32,
    pub to: u32,
    pub att: u8,
    pub def: u8,
    /// Owner of the defender. Needed in four-player games to attribute a
    /// death hint to one of the two opponents; the square alone is ambiguous
    /// after the board has changed.
    pub def_owner: u8,
    pub fight: Fight,
}

/// Viewer-specific belief constraints derived from the board and move log.
/// Pure function of the position, so one value can serve all sampled worlds
/// of a single decision.
pub struct BeliefCache {
    lo: [u8; MAX_NODES],
    no_mine: [bool; MAX_NODES],
    no_bomb: [bool; MAX_NODES],
    eng_flag: [bool; MAX_NODES],
    last_arrival: [Option<u8>; MAX_NODES],
    hints: Option<Vec<(u8, [u8; NUM_CODES])>>,
}

#[derive(Clone)]
pub struct Game {
    pub b: Arc<Board>,
    pub vis: Visibility,
    pub code: [u8; MAX_NODES],
    pub owner: [u8; MAX_NODES],
    /// Code known to everybody (0 = unknown).
    pub known: [u8; MAX_NODES],
    pub seats: [bool; 4],
    pub teams: [u8; 4],
    pub alive: [bool; 4],
    /// Nodes currently occupied by each seat's pieces. Kept in sync with
    /// `owner`/`code` so move generation and `has_move` iterate only the
    /// mover's pieces instead of scanning the whole board at every node.
    pub pieces: [Bits; 4],
    pub turn: u8,
    pub ply: u32,
    pub quiet: u32,
    pub status: Status,
    pub draw_after: u32,
    /// Reveal a flag when its 司令 dies (standard online rule).
    pub reveal_flag: bool,
    pub history: Vec<Hist>,
}

impl Game {
    pub fn new(b: Arc<Board>, vis: Visibility) -> Game {
        let four = b.camp_exists[0] && b.camp_exists[1];
        let seats = if four {
            [true; 4]
        } else {
            [true, false, true, false]
        };
        Game::with_seats(b, vis, seats)
    }

    pub fn with_seats(b: Arc<Board>, vis: Visibility, seats: [bool; 4]) -> Game {
        let teams = if seats.iter().filter(|&&s| s).count() == 4 {
            [0, 1, 0, 1]
        } else {
            let mut t = [1u8; 4];
            let mut next = 0u8;
            for p in 0..4 {
                if seats[p] {
                    t[p] = next;
                    next = 1;
                }
            }
            t
        };
        let mut alive = [false; 4];
        for p in 0..4 {
            alive[p] = seats[p];
        }
        Game {
            b,
            vis,
            code: [EMPTY; MAX_NODES],
            owner: [NOBODY; MAX_NODES],
            known: [EMPTY; MAX_NODES],
            seats,
            teams,
            alive,
            pieces: [Bits::EMPTY; 4],
            turn: 0,
            ply: 0,
            quiet: 0,
            status: Status::Playing,
            draw_after: 300,
            reveal_flag: true,
            history: Vec::new(),
        }
    }

    pub fn nplayers(&self) -> usize {
        self.seats.iter().filter(|&&s| s).count()
    }

    pub fn seated(&self, p: u8) -> bool {
        self.seats[p as usize]
    }

    /// Put a piece on the board without checks (setups and tests).
    pub fn force_place(&mut self, p: u8, node: u32, code: u8) {
        let i = node as usize;
        let old = self.owner[i];
        if old < 4 && old != p {
            self.pieces[old as usize].clear(i);
        }
        if p < 4 {
            if code == EMPTY {
                self.pieces[p as usize].clear(i);
            } else {
                self.pieces[p as usize].set(i);
            }
        }
        self.code[i] = code;
        self.owner[i] = p;
        self.known[i] = EMPTY;
    }

    pub fn clear_square(&mut self, node: u32) {
        let i = node as usize;
        let o = self.owner[i];
        if o < 4 {
            self.pieces[o as usize].clear(i);
        }
        self.code[i] = EMPTY;
        self.owner[i] = NOBODY;
        self.known[i] = EMPTY;
    }

    /// What one viewer can see at a node (0 = hidden).
    pub fn visible(&self, viewer: u8, node: usize) -> u8 {
        let c = self.code[node];
        if c == EMPTY {
            return EMPTY;
        }
        let o = self.owner[node];
        if o == viewer || self.vis == Visibility::All {
            return c;
        }
        if self.vis == Visibility::Ally && self.teams[o as usize] == self.teams[viewer as usize] {
            return c;
        }
        self.known[node]
    }

    pub fn clone_light(&self) -> Game {
        Game {
            b: self.b.clone(),
            vis: self.vis,
            code: self.code,
            owner: self.owner,
            known: self.known,
            seats: self.seats,
            teams: self.teams,
            alive: self.alive,
            pieces: self.pieces,
            turn: self.turn,
            ply: self.ply,
            quiet: self.quiet,
            status: self.status,
            draw_after: self.draw_after,
            reveal_flag: self.reveal_flag,
            history: Vec::new(),
        }
    }

    #[inline]
    fn can_land(&self, p: u8, t: usize) -> bool {
        let c = self.code[t];
        if c == EMPTY {
            return true;
        }
        // No friendly fire: the ally is not a target.
        let o = self.owner[t];
        self.teams[o as usize] != self.teams[p as usize] && self.b.nk[t] != NodeKind::Camp
    }

    /// All legal moves for the player to move.
    pub fn legal_moves(&self) -> Vec<Mv> {
        let mut list = MoveList::new();
        self.gen_into(&mut list);
        list.as_slice().to_vec()
    }

    /// Fill `out` with the legal moves of the player to move. Allocation free:
    /// the search calls this at every node.
    pub fn gen_into(&self, out: &mut MoveList) {
        out.clear();
        self.gen_inner(out, false);
    }

    /// Fill `out` with only the legal capturing moves, in the same order as
    /// `gen_into` followed by `retain_captures`. Quiescence search only needs
    /// captures, and most nodes have none.
    pub fn gen_captures_into(&self, out: &mut MoveList) {
        out.clear();
        self.gen_inner(out, true);
    }

    fn gen_inner(&self, out: &mut MoveList, captures_only: bool) {
        let p = self.turn;
        let mine = self.pieces[p as usize];
        for i in mine.iter() {
            let cd = self.code[i];
            if !is_mobile(cd) || self.b.nk[i] == NodeKind::Hq {
                continue;
            }
            let mut seen = Bits::EMPTY;
            for &t in &self.b.road[i] {
                let t = t as usize;
                if self.can_land(p, t) {
                    seen.set(t);
                    if captures_only && self.code[t] == EMPTY {
                        continue;
                    }
                    if !out.push(Mv::new(i as u32, t as u32)) {
                        return;
                    }
                }
            }
            if self.b.rail[i].is_empty() {
                continue;
            }
            if cd == ENG {
                let mut seen_walk = Bits::EMPTY;
                seen_walk.set(i);
                // Uninitialised: only `sp` entries are ever read, and zeroing
                // 129 words per engineer per node is pure waste.
                let mut stack = [MaybeUninit::<u32>::uninit(); MAX_NODES];
                let mut sp = 0usize;
                stack[sp] = MaybeUninit::new(i as u32);
                sp += 1;
                while sp > 0 {
                    sp -= 1;
                    // SAFETY: written when pushed.
                    let cur = unsafe { stack[sp].assume_init() } as usize;
                    for &nb in &self.b.rail[cur] {
                        let nb = nb as usize;
                        if seen_walk.get(nb) {
                            continue;
                        }
                        if self.code[nb] == EMPTY {
                            seen_walk.set(nb);
                            if !seen.get(nb) {
                                seen.set(nb);
                                if !captures_only && !out.push(Mv::new(i as u32, nb as u32)) {
                                    return;
                                }
                            }
                            stack[sp] = MaybeUninit::new(nb as u32);
                            sp += 1;
                        } else if self.can_land(p, nb) && !seen.get(nb) {
                            seen.set(nb);
                            if !out.push(Mv::new(i as u32, nb as u32)) {
                                return;
                            }
                        }
                    }
                }
            } else {
                for &(li, pos) in &self.b.lines_of[i] {
                    let line = &self.b.lines[li as usize];
                    let mut k = pos as usize + 1;
                    while k < line.len() {
                        let t = line[k] as usize;
                        if self.code[t] == EMPTY {
                            if !seen.get(t) {
                                seen.set(t);
                                if !captures_only && !out.push(Mv::new(i as u32, t as u32)) {
                                    return;
                                }
                            }
                        } else {
                            if self.can_land(p, t) && !seen.get(t) {
                                seen.set(t);
                                if !out.push(Mv::new(i as u32, t as u32)) {
                                    return;
                                }
                            }
                            break;
                        }
                        k += 1;
                    }
                    let mut k = pos as usize;
                    while k > 0 {
                        k -= 1;
                        let t = line[k] as usize;
                        if self.code[t] == EMPTY {
                            if !seen.get(t) {
                                seen.set(t);
                                if !captures_only && !out.push(Mv::new(i as u32, t as u32)) {
                                    return;
                                }
                            }
                        } else {
                            if self.can_land(p, t) && !seen.get(t) {
                                seen.set(t);
                                if !out.push(Mv::new(i as u32, t as u32)) {
                                    return;
                                }
                            }
                            break;
                        }
                    }
                }
            }
        }
    }

    /// Does the player to move have a legal move? Stops at the first one:
    /// `end_turn` asks this after every single move, so it must not generate a
    /// whole move list.
    pub fn has_move(&self) -> bool {
        let mut l = MoveList::with_limit(1);
        self.gen_into(&mut l);
        !l.is_empty()
    }

    fn reveal_flag_of(&mut self, p: u8) {
        if !self.reveal_flag {
            return;
        }
        for i in 0..self.b.n {
            if self.owner[i] == p && self.code[i] == FLAG {
                self.known[i] = FLAG;
            }
        }
    }

    fn remove_piece(&mut self, i: usize) {
        let c = self.code[i];
        let o = self.owner[i];
        if o < 4 {
            self.pieces[o as usize].clear(i);
        }
        if c == CIC {
            self.reveal_flag_of(o);
        }
        self.code[i] = EMPTY;
        self.owner[i] = NOBODY;
        self.known[i] = EMPTY;
    }

    pub fn eliminate(&mut self, p: u8) {
        self.alive[p as usize] = false;
        self.pieces[p as usize] = Bits::EMPTY;
        for i in 0..self.b.n {
            if self.owner[i] == p {
                self.code[i] = EMPTY;
                self.owner[i] = NOBODY;
                self.known[i] = EMPTY;
            }
        }
    }

    /// Apply a legal move and update the status. Returns what happened.
    pub fn apply(&mut self, mv: Mv) -> Hist {
        self.resolve(mv, None, true).expect("legal move")
    }

    /// Apply a legal move without appending to the move log.
    ///
    /// The search only needs the resulting position, and its clones start with
    /// an empty log, so `apply` allocated a fresh `Vec` in every node. A profile
    /// showed the malloc traffic was comparable to the move generator itself.
    pub fn apply_silent(&mut self, mv: Mv) {
        self.resolve(mv, None, false).expect("legal move");
    }

    /// Apply a move whose fight result was decided outside the engine. This is
    /// what advice mode uses when the other pieces are not known: the user
    /// reports "won", "lost", "both died" or "flag taken".
    pub fn apply_reported(&mut self, mv: Mv, rep: Reported) -> Result<Hist, String> {
        let forced = match rep {
            Reported::Auto => None,
            Reported::Win => Some(Fight::AttackerWins),
            Reported::Lose => Some(Fight::DefenderWins),
            Reported::Both => Some(Fight::BothDie),
            Reported::Flag => Some(Fight::FlagTaken),
        };
        self.resolve(mv, forced, true)
    }

    /// `apply_reported` without the move log (search only).
    pub fn apply_reported_silent(&mut self, mv: Mv, rep: Reported) -> Result<(), String> {
        let forced = match rep {
            Reported::Auto => None,
            Reported::Win => Some(Fight::AttackerWins),
            Reported::Lose => Some(Fight::DefenderWins),
            Reported::Both => Some(Fight::BothDie),
            Reported::Flag => Some(Fight::FlagTaken),
        };
        self.resolve(mv, forced, false).map(|_| ())
    }

    /// Apply a reported fight and mask every piece identity the operator did
    /// not actually know (advice mode). The board uses placeholder codes for
    /// unknown pieces, so leaving those in the public history would let the
    /// inference layer "learn" from a fake identity. The operator's own
    /// pieces stay known: they are the only codes we may reason from.
    pub fn apply_reported_as(
        &mut self,
        mv: Mv,
        rep: Reported,
        known_seat: u8,
    ) -> Result<Hist, String> {
        self.apply_reported(mv, rep)?;
        let h = self.history.last_mut().ok_or("missing history")?;
        if h.player != known_seat {
            h.att = EMPTY;
        }
        if h.def_owner != known_seat {
            h.def = EMPTY;
        }
        Ok(*h)
    }

    fn resolve(&mut self, mv: Mv, forced: Option<Fight>, record: bool) -> Result<Hist, String> {
        debug_assert!(self.is_legal(mv), "illegal move applied: {:?}", mv);
        let from = mv.from as usize;
        let to = mv.to as usize;
        let p = self.turn;
        let att = self.code[from];
        let def = self.code[to];
        if att == EMPTY || self.owner[from] != p {
            return Err("no piece of the player to move".into());
        }
        if forced.is_some() && def == EMPTY {
            return Err("target square is empty".into());
        }
        let victim = if def != EMPTY { self.owner[to] } else { NOBODY };
        let mut h = Hist {
            player: p,
            from: mv.from,
            to: mv.to,
            att,
            def,
            def_owner: victim,
            fight: Fight::Moved,
        };
        self.ply += 1;

        if def == EMPTY {
            self.code[to] = att;
            self.owner[to] = p;
            if self.known[from] != EMPTY {
                self.known[to] = self.known[from];
            }
            self.code[from] = EMPTY;
            self.owner[from] = NOBODY;
            self.known[from] = EMPTY;
            self.pieces[p as usize].clear(from);
            self.pieces[p as usize].set(to);
            self.quiet += 1;
            h.fight = Fight::Moved;
        } else {
            let f = forced.unwrap_or_else(|| fight(att, def));
            h.fight = f;
            self.quiet = 0;
            match f {
                Fight::Moved => unreachable!(),
                Fight::FlagTaken => {
                    // The attacker survives and moves onto the flag square:
                    // clearing `from` must not count as "the piece died"
                    // (that would reveal our own flag if the attacker is 司令).
                    self.clear_square(mv.from);
                    self.code[to] = att;
                    self.owner[to] = p;
                    self.known[to] = EMPTY;
                    self.pieces[p as usize].set(to);
                    self.eliminate(victim);
                }
                Fight::BothDie => {
                    self.remove_piece(from);
                    self.remove_piece(to);
                }
                Fight::AttackerWins => {
                    let seen = self.known[from];
                    self.remove_piece(to);
                    self.code[to] = att;
                    self.owner[to] = p;
                    self.known[to] = seen;
                    self.clear_square(mv.from); // the attacker lives on
                    self.pieces[p as usize].set(to);
                }
                Fight::DefenderWins => {
                    self.remove_piece(from);
                    if def == MINE {
                        self.known[to] = MINE;
                    }
                }
            }
        }
        if record {
            self.history.push(h);
        }
        self.end_turn();
        Ok(h)
    }

    fn team_has_piece(&self, t: u8) -> bool {
        (0..4).any(|p| {
            self.seats[p] && self.teams[p] == t && self.alive[p]
        })
    }

    fn team_present(&self, t: u8) -> bool {
        (0..4).any(|p| self.seats[p] && self.teams[p] == t)
    }

    fn update_status(&mut self) {
        if self.status != Status::Playing {
            return;
        }
        for t in 0..2u8 {
            if self.team_present(t) && !self.team_has_piece(t) {
                self.status = Status::Finished { winner: 1 - t };
                return;
            }
        }
        if self.quiet >= self.draw_after {
            self.status = Status::Draw;
        }
    }

    fn end_turn(&mut self) {
        self.update_status();
        if self.status != Status::Playing {
            return;
        }
        let mut guard = 0;
        loop {
            guard += 1;
            if guard > 16 {
                self.status = Status::Draw;
                return;
            }
            self.turn = (self.turn + 1) % 4;
            if !self.seats[self.turn as usize] || !self.alive[self.turn as usize] {
                continue;
            }
            if !self.has_move() {
                // A player with no legal move loses.
                let p = self.turn;
                self.eliminate(p);
                self.update_status();
                if self.status != Status::Playing {
                    return;
                }
                continue;
            }
            return;
        }
    }

    /// Is this move legal for the player to move?
    pub fn is_legal(&self, mv: Mv) -> bool {
        if mv.from as usize >= self.b.n || mv.to as usize >= self.b.n {
            return false;
        }
        if self.owner[mv.from as usize] != self.turn {
            return false;
        }
        let cd = self.code[mv.from as usize];
        if !is_mobile(cd) || self.b.nk[mv.from as usize] == NodeKind::Hq {
            return false;
        }
        let mut v = MoveList::new();
        self.gen_into(&mut v);
        v.as_slice().contains(&mv)
    }

    /// Build a fresh game with one full layout for every player.
    pub fn from_layouts(
        b: Arc<Board>,
        vis: Visibility,
        seats: [bool; 4],
        layouts: &[(u8, u32, u8)],
    ) -> Game {
        let mut g = Game::with_seats(b, vis, seats);
        for &(p, node, code) in layouts {
            g.force_place(p, node, code);
        }
        g
    }

    /// Legal moves for a specific player, ignoring the turn order.
    pub fn moves_for(&self, p: u8) -> Vec<Mv> {
        let mut t = self.clone_light();
        t.turn = p;
        let mut list = MoveList::new();
        t.gen_into(&mut list);
        list.as_slice().to_vec()
    }

    /// Sample a full position consistent with what `viewer` knows.
    pub fn determinize(&self, viewer: u8, rng: &mut Rng) -> Game {
        self.determinize_with(viewer, rng, true)
    }

    /// What the move log says about the enemy: a lower bound on the rank of a
    /// survivor, and whether it can be a mine or a bomb.
    ///
    /// Beliefs belong to a *piece*, not to a square. Replay the log in order so
    /// that when a piece leaves a square its constraint leaves with it (and is
    /// carried to the destination), instead of haunting the square forever.
    fn beliefs(
        &self,
        viewer: u8,
        bounds: bool,
    ) -> ([u8; MAX_NODES], [bool; MAX_NODES], [bool; MAX_NODES]) {
        let mut lo = [0u8; MAX_NODES];
        let mut no_mine = [false; MAX_NODES];
        let mut no_bomb = [false; MAX_NODES];
        if !bounds {
            return (lo, no_mine, no_bomb);
        }
        let my_team = self.teams[viewer as usize];
        // In dark mode we cannot see an ally's piece, so a fight involving
        // that piece says nothing about the enemy's rank. Using the true code
        // here would silently leak hidden information into the sampler.
        let attacker_known =
            |h: &Hist| h.att != EMPTY && (self.vis != Visibility::Dark || h.player == viewer);
        let defender_known =
            |h: &Hist| h.def != EMPTY && (self.vis != Visibility::Dark || h.def_owner == viewer);
        for h in &self.history {
            let from = h.from as usize;
            let to = h.to as usize;
            let enemy_attacker = self.teams[h.player as usize] != my_team;
            // The attacker leaves `from`; the occupant of `to` is about to
            // change. Drop both squares' old constraints first.
            let (carry_lo, carry_nm, carry_nb) = (lo[from], no_mine[from], no_bomb[from]);
            let (def_lo, def_nm, def_nb) = (lo[to], no_mine[to], no_bomb[to]);
            lo[from] = 0;
            no_mine[from] = false;
            no_bomb[from] = false;
            lo[to] = 0;
            no_mine[to] = false;
            no_bomb[to] = false;
            match h.fight {
                Fight::Moved | Fight::AttackerWins => {
                    if !enemy_attacker {
                        continue; // our own piece; we know it already
                    }
                    // The enemy attacker now stands on `to`, still carrying
                    // whatever a previous fight taught us about it.
                    lo[to] = carry_lo;
                    no_mine[to] = carry_nm;
                    no_bomb[to] = carry_nb;
                    if h.fight == Fight::AttackerWins {
                        // A bomb would have died too.
                        no_bomb[to] = true;
                        if rank(h.def) > 0 && defender_known(h) {
                            lo[to] = lo[to].max(rank(h.def) + 1);
                        }
                    }
                }
                Fight::DefenderWins => {
                    // Our attack failed; the enemy defender is still on `to`.
                    // If the attacker was an ally's hidden piece, its rank is
                    // unknown to us, so this fight teaches us nothing.
                    if enemy_attacker || !attacker_known(h) {
                        continue;
                    }
                    // Restore what earlier fights said about this defender:
                    // losing another attacker does not make it weaker.
                    lo[to] = def_lo;
                    no_mine[to] = def_nm;
                    no_bomb[to] = def_nb;
                    // A hidden piece that survived an attack cannot be a mine:
                    // a surviving mine is revealed to everyone by `resolve`.
                    // The sampler only sees hidden squares, so allowing a mine
                    // here would contradict information we already have.
                    no_mine[to] = true;
                    if h.att == BOMB {
                        continue; // a bomb would have died too
                    }
                    if rank(h.att) > 0 {
                        lo[to] = lo[to].max(rank(h.att) + 1);
                    }
                    no_bomb[to] = true;
                    if h.att == ENG {
                        no_mine[to] = true; // an engineer would have cleared it
                    }
                }
                Fight::BothDie | Fight::FlagTaken => {}
            }
        }
        (lo, no_mine, no_bomb)
    }

    /// Lowest rank this seat can rule out for the enemy piece on `node`.
    /// 0 means "no idea".
    pub fn rank_floor(&self, viewer: u8, node: u32) -> u8 {
        let (lo, _, _) = self.beliefs(viewer, true);
        lo[node as usize]
    }

    /// Enemy pieces that are provably engineers because they once made a
    /// railway turn (which only an engineer can). Like rank bounds, the flag
    /// follows the piece across later moves and is dropped when it dies.
    fn engineer_flags(&self, viewer: u8, bounds: bool, ally_turns: bool) -> [bool; MAX_NODES] {
        let mut eng = [false; MAX_NODES];
        if !bounds {
            return eng;
        }
        let my_team = self.teams[viewer as usize];
        for h in &self.history {
            let from = h.from as usize;
            let to = h.to as usize;
            let carried = eng[from];
            let def_eng = eng[to];
            eng[from] = false;
            eng[to] = false;
            if h.player == viewer {
                continue; // our own piece, we know it already
            }
            if !ally_turns && self.teams[h.player as usize] == my_team {
                continue; // historical: no inferences about the ally
            }
            // Beating a known mine is only possible for an engineer. This is
            // another hard read, like a railway turn. In dark mode an ally's
            // mine is not known to us, so only use our own (or visible) mine.
            let beat_known_mine = h.fight == Fight::AttackerWins
                && h.def == MINE
                && (self.vis != Visibility::Dark || h.def_owner == viewer);
            let is_eng =
                carried || beat_known_mine || self.b.is_engineer_only_move(h.from, h.to);
            match h.fight {
                Fight::Moved | Fight::AttackerWins => eng[to] = is_eng,
                Fight::DefenderWins => eng[to] = def_eng, // the defender stayed
                _ => {} // the attacker died in both-die / defender-wins
            }
        }
        eng
    }

    /// Possible codes of each enemy piece that died in a fight, from
    /// `viewer`'s information only, grouped by the player who lost the piece.
    /// We use only pieces whose code this viewer could actually see (own
    /// pieces, or allies in non-dark modes) plus the public result — never the
    /// hidden code of an unseen piece. Attributing the death to an owner is
    /// what makes this sound in four-player games too: two opponents share a
    /// team, but their piece pools are separate.
    fn death_hints(&self, viewer: u8) -> Vec<(u8, [u8; NUM_CODES])> {
        let my_team = self.teams[viewer as usize];
        let attacker_known =
            |h: &Hist| h.att != EMPTY && (self.vis != Visibility::Dark || h.player == viewer);
        let defender_known =
            |h: &Hist| h.def != EMPTY && (self.vis != Visibility::Dark || h.def_owner == viewer);
        let mut out = Vec::new();
        let mask = |cs: &[u8]| {
            let mut a = [0u8; NUM_CODES];
            for &c in cs {
                if (c as usize) < NUM_CODES {
                    a[c as usize] = 1;
                }
            }
            a
        };
        let mobile_upto = |r: u8| -> Vec<u8> {
            (ENG..=CIC).filter(|&c| rank(c) <= r).collect()
        };
        let any_mobile = || -> Vec<u8> {
            let mut v = mobile_upto(9);
            v.push(BOMB);
            v
        };
        for h in &self.history {
            if self.teams[h.player as usize] == my_team {
                // Our (or our ally's) attack. The defender is an enemy and
                // died in these outcomes. If an ally's hidden attacker is
                // unknown to us, the fight says nothing about the defender.
                if !attacker_known(h) {
                    continue;
                }
                match h.fight {
                    Fight::AttackerWins => {
                        if h.att == ENG {
                            // Only an engineer beats a mine; it would have
                            // tied another engineer, so the victim is a mine.
                            out.push((h.def_owner, mask(&[MINE])));
                        } else {
                            out.push((
                                h.def_owner,
                                mask(&mobile_upto(rank(h.att).saturating_sub(1))),
                            ));
                        }
                    }
                    Fight::BothDie => {
                        if h.att == BOMB {
                            // A bomb ties any non-flag piece, mines included.
                            let mut cs = any_mobile();
                            cs.push(MINE);
                            out.push((h.def_owner, mask(&cs)));
                        } else {
                            let mut cs: Vec<u8> = (ENG..=CIC)
                                .filter(|&c| rank(c) == rank(h.att))
                                .collect();
                            cs.push(BOMB);
                            out.push((h.def_owner, mask(&cs)));
                        }
                    }
                    Fight::FlagTaken => out.push((h.def_owner, mask(&[FLAG]))),
                    _ => {}
                }
            } else {
                // An enemy attack. The attacker died in these outcomes; the
                // defender is ours (or our ally's) and must be visible to us
                // for its rank to imply anything about the attacker.
                if !defender_known(h) {
                    continue;
                }
                match h.fight {
                    Fight::DefenderWins if h.def == MINE => {
                        // An engineer would have cleared our mine instead.
                        let mut cs: Vec<u8> = (PLT..=CIC).collect();
                        cs.push(BOMB);
                        out.push((h.player, mask(&cs)));
                    }
                    Fight::DefenderWins if h.def == BOMB => {
                        // A bomb attacker would have tied too; the attacker
                        // that died here is an ordinary mobile piece.
                        out.push((h.player, mask(&mobile_upto(9))))
                    }
                    Fight::DefenderWins => {
                        let mut cs = mobile_upto(rank(h.def).saturating_sub(1));
                        cs.push(BOMB);
                        out.push((h.player, mask(&cs)));
                    }
                    Fight::BothDie if h.def == MINE => {
                        out.push((h.player, mask(&[BOMB]))); // only a bomb trades with a mine
                    }
                    Fight::BothDie if h.def == BOMB => {
                        // Another bomb also ties; any mobile piece can be the
                        // attacker here.
                        let mut cs = any_mobile();
                        cs.push(BOMB);
                        out.push((h.player, mask(&cs)));
                    }
                    Fight::BothDie => {
                        let mut cs: Vec<u8> = (ENG..=CIC)
                            .filter(|&c| rank(c) == rank(h.def))
                            .collect();
                        cs.push(BOMB);
                        out.push((h.player, mask(&cs)));
                    }
                    _ => {}
                }
            }
        }
        out
    }

    /// Sample a position. With `bounds` set, the move log is also used to
    /// narrow the rank of enemy pieces that survived a fight.
    pub fn determinize_with(&self, viewer: u8, rng: &mut Rng, bounds: bool) -> Game {
        self.determinize_opt(viewer, rng, bounds, false)
    }

    /// As `determinize`, but also remove pieces known to have died from the
    /// sampling pool using the public fight log.
    pub fn determinize_deaths(&self, viewer: u8, rng: &mut Rng) -> Game {
        self.determinize_opt(viewer, rng, true, true)
    }

    fn determinize_opt(&self, viewer: u8, rng: &mut Rng, bounds: bool, deaths: bool) -> Game {
        self.determinize_full(viewer, rng, bounds, deaths, true)
    }

    /// Full control over each belief source, for A/B ablations.
    pub fn determinize_full(
        &self,
        viewer: u8,
        rng: &mut Rng,
        bounds: bool,
        deaths: bool,
        turns: bool,
    ) -> Game {
        self.determinize_biased(viewer, rng, bounds, deaths, turns, None)
    }

    /// As `determinize_full` with an optional multiplicative prior over
    /// (node, code). `prior[node * NUM_CODES + code]` biases how likely each
    /// hidden code is at each square; 1.0 means "no opinion". The core knows
    /// nothing about where the prior came from (e.g. a learned model).
    pub fn determinize_biased(
        &self,
        viewer: u8,
        rng: &mut Rng,
        bounds: bool,
        deaths: bool,
        turns: bool,
        prior: Option<&[f32]>,
    ) -> Game {
        self.determinize_guarded(viewer, rng, bounds, deaths, turns, prior, 1.0)
    }

    /// As `determinize_biased`, plus a *structural* prior that mines and bombs
    /// sit next to the flag. `guard` is the multiplicative weight for a
    /// mine/bomb on a road neighbour of the flag; 1.0 disables it.
    ///
    /// Uniform placement is wrong in a way that matters: humans (and every
    /// sensible generator, ours included) screen the flag with mines and a
    /// bomb, so a sampler that scatters mines over the whole back area makes
    /// the search plan against a phantom opponent. Measured: quadrupling the
    /// sample count *lost* 0.09 (docs/AI.md) — the signature of a biased
    /// belief, where more search just commits harder to the wrong plan.
    pub fn determinize_guarded(
        &self,
        viewer: u8,
        rng: &mut Rng,
        bounds: bool,
        deaths: bool,
        turns: bool,
        prior: Option<&[f32]>,
        guard: f32,
    ) -> Game {
        let cache = self.prepare_beliefs(viewer, bounds, deaths, turns);
        self.determinize_with_cache(viewer, rng, prior, guard, &cache)
    }

    /// Belief constraints that depend only on the position and the viewer,
    /// not on the RNG or the prior. A bot samples several worlds from the
    /// same position, so it builds this once per move and reuses it.
    pub fn prepare_beliefs(
        &self,
        viewer: u8,
        bounds: bool,
        deaths: bool,
        turns: bool,
    ) -> BeliefCache {
        self.prepare_beliefs_ext(viewer, bounds, deaths, turns, false)
    }

    /// Like `prepare_beliefs`, but optionally applies the public railway-turn
    /// read to hidden *ally* pieces too. In a team game the partner's moves
    /// are public: an ally piece that turned between railway lines is provably
    /// an engineer, and knowing that lets the search coordinate double-engineer
    /// (双工兵/双飞) attacks and defenses with the actual teammate pieces.
    pub fn prepare_beliefs_ext(
        &self,
        viewer: u8,
        bounds: bool,
        deaths: bool,
        turns: bool,
        ally_turns: bool,
    ) -> BeliefCache {
        let (lo, no_mine, no_bomb) = self.beliefs(viewer, bounds);
        let eng_flag = self.engineer_flags(viewer, bounds && turns, ally_turns);
        // A piece that arrived at a point by moving cannot be a mine or the
        // flag: both never move. This uses the move log as a free belief
        // update and makes the sampled positions much more realistic.
        let mut last_arrival: [Option<u8>; MAX_NODES] = [None; MAX_NODES];
        for h in &self.history {
            last_arrival[h.from as usize] = Some(NOBODY);
            // Record who actually occupies `to` after the fight, not always
            // the mover. A failed attack leaves the defender where it was, so
            // its "has moved" status must be preserved; a mutual kill empties
            // the square; otherwise the attacker moved in.
            match h.fight {
                Fight::Moved | Fight::AttackerWins | Fight::FlagTaken => {
                    last_arrival[h.to as usize] = Some(h.player)
                }
                Fight::DefenderWins => {}
                Fight::BothDie => last_arrival[h.to as usize] = Some(NOBODY),
            }
        }
        let hints = if deaths {
            Some(self.death_hints(viewer))
        } else {
            None
        };
        BeliefCache {
            lo,
            no_mine,
            no_bomb,
            eng_flag,
            last_arrival,
            hints,
        }
    }

    /// Determinize using a `BeliefCache` from `prepare_beliefs`. Gives the
    /// same result as `determinize_guarded` when the cache is prepared with
    /// the same flags.
    pub fn determinize_with_cache(
        &self,
        viewer: u8,
        rng: &mut Rng,
        prior: Option<&[f32]>,
        guard: f32,
        cache: &BeliefCache,
    ) -> Game {
        let mut g = self.clone_light();
        let BeliefCache {
            lo,
            no_mine,
            no_bomb,
            eng_flag,
            last_arrival,
            hints,
        } = cache;
        for p in 0..4u8 {
            if !self.seats[p as usize] || !self.alive[p as usize] {
                continue;
            }
            let mut avail = [0u8; NUM_CODES];
            for c in 1..NUM_CODES as u8 {
                avail[c as usize] = code_count(c);
            }
            // At most 25 pieces per seat: keep `unknown` on the stack so the
            // per-sample sampler does not allocate.
            let mut unknown = [0usize; MAX_NODES];
            let mut un = 0usize;
            for i in 0..self.b.n {
                if self.owner[i] != p {
                    continue;
                }
                let v = self.visible(viewer, i);
                if v != EMPTY {
                    avail[v as usize] = avail[v as usize].saturating_sub(1);
                } else {
                    unknown[un] = i;
                    un += 1;
                }
            }
            // Never leave a hidden square holding the true code. Every slot
            // we do not explicitly fill below must be overwritten, otherwise
            // an impossible constraint would leak the real position to the
            // sampler. We fill all slots at the end.
            for k in 0..un {
                g.code[unknown[k]] = EMPTY;
            }
            // Remove pieces known to have died. This is sound per player: the
            // defender's owner is recorded in the history, so four-player
            // games can use the same inference as two-player games.
            let is_enemy = self.teams[p as usize] != self.teams[viewer as usize];
            if is_enemy && un > 0 {
                if let Some(hs) = hints {
                    for (owner, hint) in hs {
                        if *owner != p {
                            continue;
                        }
                        let total: u32 = (1..NUM_CODES)
                            .filter(|&c| hint[c] > 0 && avail[c] > 0)
                            .map(|c| avail[c] as u32)
                            .sum();
                        if total == 0 {
                            continue;
                        }
                        let mut pick = rng.below(total);
                        for c in 1..NUM_CODES {
                            if hint[c] == 0 || avail[c] == 0 {
                                continue;
                            }
                            if (avail[c] as u32) > pick {
                                avail[c] -= 1;
                                break;
                            }
                            pick -= avail[c] as u32;
                        }
                    }
                }
            }
            if un == 0 {
                continue;
            }
            // A piece pinned to be an engineer by a railway turn or by
            // beating a known mine is certainly an engineer. Lock it in
            // before other codes can consume the engineer quota.
            // (`eng_flag` is all false when bounds are off.)
            let mut forced = [0usize; MAX_NODES];
            let mut fn_ = 0usize;
            for k in 0..un {
                let i = unknown[k];
                if eng_flag[i] && p != viewer {
                    forced[fn_] = i;
                    fn_ += 1;
                }
            }
            for k in 0..fn_ {
                if avail[ENG as usize] > 0 {
                    let idx = forced[k];
                    g.code[idx] = ENG;
                    avail[ENG as usize] -= 1;
                    if let Some(pos) = unknown[..un].iter().position(|&x| x == idx) {
                        unknown.copy_within(pos + 1..un, pos);
                        un -= 1;
                    }
                }
            }
            // Flag must sit in an own headquarters.
            let mut flag_node: Option<usize> = None;
            if avail[FLAG as usize] > 0 {
                let mut hqs = [0usize; MAX_NODES];
                let mut hn = 0usize;
                for k in 0..un {
                    let i = unknown[k];
                    if self.b.nk[i] == NodeKind::Hq && last_arrival[i] != Some(p) {
                        hqs[hn] = i;
                        hn += 1;
                    }
                }
                if hn > 0 {
                    let pick = rng.below(hn as u32) as usize;
                    let idx = hqs[pick];
                    g.code[idx] = FLAG;
                    avail[FLAG as usize] -= 1;
                    if let Some(pos) = unknown[..un].iter().position(|&x| x == idx) {
                        unknown.copy_within(pos + 1..un, pos);
                        un -= 1;
                    }
                    flag_node = Some(idx);
                }
            } else {
                // A flag we can already see is a known guard centre.
                flag_node = (0..self.b.n)
                    .find(|&i| self.owner[i] == p && self.visible(viewer, i) == FLAG);
            }
            // Road neighbours of the flag, for the structural guard prior.
            let mut near = [false; MAX_NODES];
            if let Some(f) = flag_node {
                for &nb in &self.b.road[f] {
                    near[nb as usize] = true;
                }
            }
            // Mines can only be in the last two rows. They are far more likely
            // on a road into the flag than anywhere else in the back area.
            let mut cand = [0usize; MAX_NODES];
            while avail[MINE as usize] > 0 {
                let mut cn = 0usize;
                for k in 0..un {
                    let i = unknown[k];
                    if self.b.row[i] as usize >= 5
                        && last_arrival[i] != Some(p)
                        && !no_mine[i]
                    {
                        cand[cn] = i;
                        cn += 1;
                    }
                }
                if cn == 0 {
                    break;
                }
                let idx = if guard > 1.0 {
                    let mut total = 0.0f32;
                    for k in 0..cn {
                        total += if near[cand[k]] { guard } else { 1.0 };
                    }
                    let mut pick = (rng.next_u64() as f32 / u64::MAX as f32) * total;
                    let mut chosen = None;
                    for k in 0..cn {
                        let i = cand[k];
                        pick -= if near[i] { guard } else { 1.0 };
                        if pick < 0.0 {
                            chosen = Some(i);
                            break;
                        }
                    }
                    chosen.or(Some(cand[cn - 1]))
                } else {
                    Some(cand[rng.below(cn as u32) as usize])
                };
                let idx = match idx {
                    Some(i) => i,
                    None => break,
                };
                g.code[idx] = MINE;
                avail[MINE as usize] -= 1;
                if let Some(pos) = unknown[..un].iter().position(|&x| x == idx) {
                    unknown.copy_within(pos + 1..un, pos);
                    un -= 1;
                }
            }
            avail[MINE as usize] = 0;
            // Everything else at random from what is left. These are the
            // *starting* placement rules plus what the move log proves:
            // a piece that moved is not a mine/flag, an unmoved piece on the
            // front row is not a bomb, the flag is in a headquarters and a
            // mine in the back two rows.
            for k in 0..un {
                let idx = unknown[k];
                let row = self.b.row[idx] as usize;
                let moved = last_arrival[idx] == Some(p);
                let usable = |c: usize| {
                    avail[c] > 0
                        && !(moved && (c == MINE as usize || c == FLAG as usize))
                        && (rank(c as u8) == 0 || rank(c as u8) >= lo[idx])
                        && !(no_bomb[idx] && c == BOMB as usize)
                        && !(eng_flag[idx] && c != ENG as usize)
                        && !(c == FLAG as usize && self.b.nk[idx] != NodeKind::Hq)
                        && !(c == MINE as usize && row < 5)
                        && !(c == BOMB as usize && !moved && row == 1)
                };
                let weight = |c: usize| -> f32 {
                    let mut w = avail[c] as f32;
                    if let Some(pr) = prior {
                        let q = pr[idx * NUM_CODES + c];
                        if q > 0.0 {
                            w *= q;
                        }
                    }
                    // Bombs screen the flag too: a mine sweeper that clears a
                    // mine should run into a bomb.
                    if c == BOMB as usize && near[idx] {
                        w *= guard;
                    }
                    w
                };
                let total: f32 = (1..NUM_CODES).filter(|&c| usable(c)).map(weight).sum();
                if total <= 0.0 {
                    // Inconsistent hard constraints (should not happen for a
                    // legal history). Preserve the piece count rather than
                    // exposing the true code that `clone_light` copied.
                    if let Some(c) = (1..NUM_CODES).find(|&c| avail[c] > 0) {
                        g.code[idx] = c as u8;
                        avail[c] -= 1;
                    }
                    continue;
                }
                let mut pick = (rng.next_u64() as f32 / u64::MAX as f32) * total;
                let mut chosen = 0u8;
                for c in 1..NUM_CODES {
                    if !usable(c) {
                        continue;
                    }
                    let w = weight(c);
                    if w > pick {
                        chosen = c as u8;
                        break;
                    }
                    pick -= w;
                }
                if chosen != 0 {
                    g.code[idx] = chosen;
                    avail[chosen as usize] -= 1;
                }
            }
        }
        // Determinization rewrites `code`/`owner` directly; restore the
        // per-seat occupancy index from the final board.
        g.pieces = [Bits::EMPTY; 4];
        for i in 0..g.b.n {
            let o = g.owner[i];
            if o < 4 && g.code[i] != EMPTY {
                g.pieces[o as usize].set(i);
            }
        }
        g
    }

    /// A compact JSON view for one observer, used by external adapters.
    pub fn view_json(&self, viewer: u8) -> crate::json::Json {
        use crate::json::Json;
        let (status, winner) = match self.status {
            Status::Playing => ("playing", Json::Null),
            Status::Draw => ("draw", Json::Null),
            Status::Finished { winner } => ("over", Json::num(winner as f64)),
        };
        let mut nodes = Vec::new();
        for i in 0..self.b.n {
            let c = self.visible(viewer, i);
            let o = self.owner[i];
            if c == EMPTY && o == NOBODY {
                continue;
            }
            nodes.push(Json::obj(vec![
                ("id", Json::num(i as f64)),
                ("c", Json::num(c as f64)),
                ("o", Json::num(o as f64)),
            ]));
        }
        let legal: Vec<Json> = if self.status == Status::Playing {
            self.legal_moves()
                .into_iter()
                .map(|m| Json::Arr(vec![Json::num(m.from as f64), Json::num(m.to as f64)]))
                .collect()
        } else {
            Vec::new()
        };
        let events: Vec<Json> = self
            .history
            .iter()
            .rev()
            .take(12)
            .rev()
            .map(|h| {
                let r = match h.fight {
                    Fight::Moved => "move",
                    Fight::AttackerWins => "win",
                    Fight::DefenderWins => "lose",
                    Fight::BothDie => "both",
                    Fight::FlagTaken => "flag",
                };
                Json::obj(vec![
                    ("p", Json::num(h.player as f64)),
                    ("f", Json::num(h.from as f64)),
                    ("t", Json::num(h.to as f64)),
                    ("r", Json::str(r)),
                ])
            })
            .collect();
        Json::obj(vec![
            ("map", Json::str(self.b.kind.name())),
            ("status", Json::str(status)),
            ("winner", winner),
            ("turn", Json::num(self.turn as f64)),
            ("ply", Json::num(self.ply as f64)),
            ("nodes", Json::Arr(nodes)),
            ("legal", Json::Arr(legal)),
            ("events", Json::Arr(events)),
        ])
    }

    /// Codes that are still unplaced for a player, by kind (a simple summary).
    pub fn remaining_codes(&self, p: u8) -> [u8; NUM_CODES] {
        let mut avail = [0u8; NUM_CODES];
        for c in 1..NUM_CODES as u8 {
            avail[c as usize] = code_count(c);
        }
        for i in 0..self.b.n {
            if self.owner[i] == p {
                avail[self.code[i] as usize] = avail[self.code[i] as usize].saturating_sub(1);
            }
        }
        avail
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::MapKind;
    use crate::setup;

    fn empty_game(map: MapKind) -> Game {
        Game::new(Arc::new(Board::new(map)), Visibility::All)
    }

    fn game_with(map: MapKind, vis: Visibility, seats: [bool; 4]) -> Game {
        Game::with_seats(Arc::new(Board::new(map)), vis, seats)
    }

    /// The search keeps its move list on the stack (`MoveList`), so the bound
    /// `MAX_MOVES` must really hold. Random play on the biggest map is a decent
    /// upper-bound probe: every army starts full, and engineers get loose.
    #[test]
    fn seat_occupancy_index_tracks_owner_and_code() {
        fn check(g: &Game) {
            for p in 0..4usize {
                for i in 0..g.b.n {
                    let want = g.owner[i] == p as u8 && g.code[i] != EMPTY;
                    assert_eq!(g.pieces[p].get(i), want, "seat {} node {}", p, i);
                }
            }
        }
        for map in [MapKind::Two, MapKind::Four] {
            let b = Arc::new(Board::new(map));
            let mut g = Game::new(b.clone(), Visibility::Dark);
            let mut rng = Rng::new(map as u64 + 3);
            for p in 0..4u8 {
                if g.seats[p as usize] {
                    for (n, c) in crate::setup::random_layout(&b, p, &mut rng) {
                        g.force_place(p, n, c);
                    }
                }
            }
            check(&g);
            let mut guard = 0;
            while g.status == Status::Playing && guard < 120 {
                let ms = g.legal_moves();
                if ms.is_empty() {
                    break;
                }
                let i = rng.below(ms.len() as u32) as usize;
                g.apply(ms[i]);
                check(&g);
                guard += 1;
            }
            let d = g.determinize(0, &mut rng);
            check(&d);
        }
    }

    #[test]
    fn move_list_bound_holds_on_both_maps() {
        for map in [MapKind::Two, MapKind::Four] {
            let b = Arc::new(Board::new(map));
            for seed in 0..40u64 {
                let mut g = Game::new(b.clone(), Visibility::Dark);
                let mut rng = Rng::new(seed + 1);
                for p in 0..4u8 {
                    if !g.seats[p as usize] {
                        continue;
                    }
                    for (n, c) in crate::setup::random_layout(&b, p, &mut rng) {
                        g.force_place(p, n, c);
                    }
                }
                let mut guard = 0;
                while g.status == Status::Playing && guard < 400 {
                    let ms = g.legal_moves();
                    assert!(
                        ms.len() < MAX_MOVES,
                        "{:?} seed {}: {} moves",
                        map,
                        seed,
                        ms.len()
                    );
                    assert!(!ms.is_empty());
                    let i = rng.below(ms.len() as u32) as usize;
                    g.apply(ms[i]);
                    guard += 1;
                }
            }
        }
    }

    #[test]
    fn rail_moves_cannot_jump_over_pieces() {
        // The left side line runs from one back row to the other. A piece in
        // front of the mover is attackable but not passable.
        let mut g = empty_game(MapKind::Two);
        let from = g.b.node(0, 5, 1);
        let blocker = g.b.node(0, 3, 1);
        g.force_place(0, from, CIC);
        g.force_place(2, blocker, PLT);
        let moves = g.moves_for(0);
        let can = |n: u32| moves.iter().any(|m| m.to == n);
        assert!(can(g.b.node(0, 4, 1)), "empty rail square is reachable");
        assert!(can(blocker), "the blocker can be attacked");
        assert!(!can(g.b.node(0, 2, 1)), "must not jump over a piece");
        assert!(!can(g.b.node(0, 1, 1)), "must not jump over a piece");
    }

    #[test]
    fn diagonals_exist_only_around_camps() {
        let mut g = empty_game(MapKind::Two);
        let post = g.b.node(0, 1, 2); // front row, not a camp
        g.force_place(0, post, ENG);
        let moves = g.moves_for(0);
        let can = |n: u32| moves.iter().any(|m| m.to == n);
        assert!(can(g.b.node(0, 2, 2)), "diagonal into a camp");
        assert!(!can(g.b.node(0, 2, 3)), "no diagonal between plain posts");
    }

    #[test]
    fn a_four_player_team_loses_only_when_both_seats_are_out() {
        // Seats 0/2 are team 0 and seats 1/3 are team 1. Team 1 has only its
        // two flags (the flags are immobile), so both seats are eliminated on
        // their first turn and the team loses.
        let b = Arc::new(Board::new(MapKind::Four));
        let mut g = Game::with_seats(b.clone(), Visibility::All, [true; 4]);
        g.force_place(1, g.b.hq[1][0], FLAG);
        g.force_place(3, g.b.hq[3][0], FLAG);
        g.force_place(2, g.b.hq[2][0], FLAG);
        g.force_place(0, g.b.node(0, 5, 1), ENG);
        g.turn = 0;
        let mv = g.moves_for(0)[0];
        g.apply(mv);
        assert!(!g.alive[1] && !g.alive[3], "both seats are eliminated");
        assert_eq!(g.status, Status::Finished { winner: 0 });
    }

    #[test]
    fn guarded_sampling_clusters_mines_around_the_flag() {
        // The structural prior must actually move mines onto the flag's roads;
        // otherwise the A/B result would have no mechanism behind it.
        let b = Arc::new(Board::new(MapKind::Two));
        let mut rng = Rng::new(17);
        let mut g = Game::with_seats(b.clone(), Visibility::Dark, [true, false, true, false]);
        for (n, c) in setup::random_layout(&b, 2, &mut rng) {
            g.force_place(2, n, c);
        }
        let avg = |guard: f32, rng: &mut Rng| -> f32 {
            let mut total = 0.0;
            for _ in 0..200 {
                let d = g.determinize_guarded(0, rng, true, false, true, None, guard);
                let flag = (0..d.b.n)
                    .find(|&i| d.owner[i] == 2 && d.code[i] == FLAG)
                    .expect("sampled flag");
                let guards = d.b.road[flag]
                    .iter()
                    .filter(|&&n| d.owner[n as usize] == 2 && d.code[n as usize] == MINE)
                    .count();
                total += guards as f32;
            }
            total / 200.0
        };
        let uniform = avg(1.0, &mut rng);
        let guarded = avg(6.0, &mut rng);
        assert!(
            guarded > uniform + 0.5,
            "guard prior must concentrate mines ({:.2} vs {:.2})",
            guarded,
            uniform
        );
    }

    #[test]
    fn road_and_rail_moves() {
        let mut g = empty_game(MapKind::Four);
        // North front-left corner: on the side line, the arc and the front row.
        let corner = g.b.node(0, 1, 1);
        g.force_place(0, corner, CIC);
        let moves = g.moves_for(0);
        let can = |n: u32| moves.iter().any(|m| m.to == n);
        assert!(can(g.b.node(0, 1, 3)), "along the front row");
        assert!(can(g.b.node(0, 5, 1)), "along the side line");
        assert!(can(g.b.node(2, 1, 1)), "through the centre");
        assert!(can(g.b.node(3, 5, 1)), "around the curved corner");
        assert!(!can(124u32), "no right angle turn");
    }

    #[test]
    fn engineer_turns() {
        let mut g = empty_game(MapKind::Four);
        let mid = g.b.node(0, 1, 3);
        g.force_place(0, mid, ENG);
        let moves = g.moves_for(0);
        // Node 121 is the centre top middle point; reaching it from the front
        // line middle needs one turn along the railways.
        assert!(moves.iter().any(|m| m.to == 121));
        assert!(moves.iter().any(|m| m.to == 120), "engineer turns at 121");
        g.clear_square(mid);
        g.force_place(0, mid, CIC);
        let mv = g.moves_for(0);
        assert!(!mv.iter().any(|m| m.to == 120), "others may not turn");
    }

    #[test]
    fn hq_locks_piece() {
        let mut g = empty_game(MapKind::Two);
        let hq = g.b.hq[0][0];
        g.force_place(0, hq, CIC);
        g.turn = 0;
        assert!(g.moves_for(0).is_empty());
    }

    #[test]
    fn camp_is_safe() {
        let mut g = empty_game(MapKind::Two);
        let camp = g.b.node(0, 3, 3);
        let next = g.b.road[camp as usize][0];
        g.force_place(0, camp, ENG);
        // Enemy next to the camp may not take it.
        g.force_place(2, next, CIC);
        g.turn = 2;
        let mv = g.moves_for(2);
        assert!(!mv.iter().any(|m| m.to == camp));
    }

    #[test]
    fn mine_rules() {
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let mine = g.b.node(2, 6, 1);
        g.force_place(2, mine, MINE);
        let near = g.b.node(2, 5, 1);
        g.force_place(0, near, DIV);
        g.force_place(2, g.b.node(2, 3, 1), ENG);
        let moves = g.moves_for(0);
        assert!(moves.iter().any(|m| m.to == mine), "mine is attackable");
        let mv = *moves.iter().find(|m| m.to == mine).unwrap();
        g.turn = 0;
        let h = g.apply(mv);
        assert_eq!(h.fight, Fight::DefenderWins);
        assert_eq!(g.code[mine as usize], MINE);
        assert_eq!(g.known[mine as usize], MINE, "surviving mine is revealed");
    }

    #[test]
    fn allies_are_not_targets() {
        let b = Arc::new(Board::new(MapKind::Four));
        let mut g = Game::with_seats(b.clone(), Visibility::Dark, [true; 4]);
        let near = g.b.node(2, 5, 1);
        let target = g.b.node(2, 6, 1);
        g.force_place(0, near, CIC);
        g.force_place(2, target, ENG);
        g.turn = 0;
        assert!(
            !g.moves_for(0).iter().any(|m| m.to == target),
            "seat 2 is the ally of seat 0"
        );
        // The player across the table is a target.
        g.force_place(1, target, ENG);
        g.clear_square(g.b.node(2, 6, 1));
        g.force_place(1, target, ENG);
        g.force_place(0, near, CIC);
        assert!(g.moves_for(0).iter().any(|m| m.to == target));
    }

    #[test]
    fn winning_cic_keeps_own_flag_hidden() {
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let my_flag = g.b.hq[0][0];
        let my_cic = g.b.node(0, 3, 1);
        let victim = g.b.node(2, 5, 1);
        g.force_place(0, my_flag, FLAG);
        g.force_place(0, my_cic, CIC);
        g.force_place(2, victim, PLT);
        g.turn = 0;
        let mv = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.from == my_cic && m.to == victim)
            .unwrap();
        assert_eq!(g.apply(mv).fight, Fight::AttackerWins);
        assert_eq!(
            g.known[my_flag as usize],
            EMPTY,
            "a surviving 司令 must not expose our own flag"
        );
    }

    #[test]
    fn rank_floor_follows_the_piece_not_the_square() {
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let x = g.b.node(2, 5, 1);
        let near = g.b.node(2, 4, 1);
        let y = g.b.node(2, 3, 1);
        g.force_place(0, near, PLT);
        g.force_place(2, x, DIV);
        g.turn = 0;
        let mv = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.from == near && m.to == x)
            .unwrap();
        g.apply(mv);
        assert!(g.rank_floor(0, x) > rank(PLT), "defender is stronger");

        g.turn = 2;
        let mv2 = g.moves_for(2).into_iter().find(|m| m.from == x && m.to == y).unwrap();
        g.apply(mv2);
        assert_eq!(g.rank_floor(0, x), 0, "departed piece must not haunt the old square");
        assert!(g.rank_floor(0, y) > rank(PLT), "constraint travels with the piece");
    }

    #[test]
    fn reported_fights_override_the_engine() {
        // Advice mode: the other pieces are unknown, so the user reports the
        // result and the engine has to take it as given.
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let target = g.b.node(2, 6, 1);
        let near = g.b.node(2, 5, 1);
        g.force_place(2, target, CIC);
        g.force_place(0, near, ENG);
        g.turn = 0;
        let mv = g.moves_for(0).into_iter().find(|m| m.to == target).unwrap();
        let h = g.apply_reported(mv, Reported::Win).unwrap();
        assert_eq!(h.fight, Fight::AttackerWins);
        assert_eq!(g.code[target as usize], ENG);
        assert_eq!(g.owner[target as usize], 0);
        assert_eq!(g.code[near as usize], EMPTY);

        // The other direction: the attacker dies and the defender stays put.
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let target = g.b.node(2, 6, 1);
        let near = g.b.node(2, 5, 1);
        g.force_place(2, target, ENG);
        g.force_place(0, near, CIC);
        g.turn = 0;
        let mv = g.moves_for(0).into_iter().find(|m| m.to == target).unwrap();
        let h = g.apply_reported(mv, Reported::Lose).unwrap();
        assert_eq!(h.fight, Fight::DefenderWins);
        assert_eq!(g.code[near as usize], EMPTY);
        assert_eq!(g.code[target as usize], ENG);
        assert_eq!(g.owner[target as usize], 2);
        assert_eq!(g.turn, 2, "turn passes after the reported fight");
    }

    #[test]
    fn death_hint_count_matches_enemy_deaths() {
        // Every enemy fight death produces exactly one pool hint. If the
        // count drifts, the sampler would remove too many/few pieces.
        for seed in 0..12u64 {
            let b = Arc::new(Board::new(MapKind::Two));
            let mut rng = Rng::new(seed);
            let mut g = Game::with_seats(b.clone(), Visibility::Dark, [true, false, true, false]);
            for (n, c) in setup::random_layout(&b, 0, &mut rng) {
                g.force_place(0, n, c);
            }
            for (n, c) in setup::random_layout(&b, 2, &mut rng) {
                g.force_place(2, n, c);
            }
            g.turn = 0;
            let mut ply = 0;
            while g.status == Status::Playing && ply < 500 {
                let ms = g.legal_moves();
                if ms.is_empty() {
                    break;
                }
                let mv = ms[rng.below(ms.len() as u32) as usize];
                g.apply(mv);
                ply += 1;
            }
            let hints = g.death_hints(0).len();
            let mut enemy_deaths = 0;
            for h in &g.history {
                if g.teams[h.player as usize] == g.teams[0] {
                    if matches!(
                        h.fight,
                        Fight::AttackerWins | Fight::BothDie | Fight::FlagTaken
                    ) {
                        enemy_deaths += 1;
                    }
                } else if matches!(h.fight, Fight::DefenderWins | Fight::BothDie) {
                    enemy_deaths += 1;
                }
            }
            assert_eq!(hints, enemy_deaths, "seed {} hints vs deaths", seed);
        }
    }

    #[test]
    fn death_hint_masks_always_contain_the_true_dead_piece() {
        // The sampler may choose any code inside a hint mask, but the true
        // dead code must always be one of the choices. Otherwise the pool
        // permanently loses a live piece.
        for seed in 0..12u64 {
            let b = Arc::new(Board::new(MapKind::Two));
            let mut rng = Rng::new(seed + 100);
            let mut g = Game::with_seats(b.clone(), Visibility::Dark, [true, false, true, false]);
            for (n, c) in setup::random_layout(&b, 0, &mut rng) {
                g.force_place(0, n, c);
            }
            for (n, c) in setup::random_layout(&b, 2, &mut rng) {
                g.force_place(2, n, c);
            }
            g.turn = 0;
            let mut ply = 0;
            while g.status == Status::Playing && ply < 500 {
                let ms = g.legal_moves();
                if ms.is_empty() {
                    break;
                }
                let mv = ms[rng.below(ms.len() as u32) as usize];
                g.apply(mv);
                ply += 1;
            }
            let hints = g.death_hints(0);
            let mut k = 0;
            for h in &g.history {
                let dead = if g.teams[h.player as usize] == g.teams[0] {
                    match h.fight {
                        Fight::AttackerWins | Fight::BothDie | Fight::FlagTaken => h.def,
                        _ => continue,
                    }
                } else {
                    match h.fight {
                        Fight::DefenderWins | Fight::BothDie => h.att,
                        _ => continue,
                    }
                };
                assert_eq!(hints[k].1[dead as usize], 1, "seed {} hint {}", seed, k);
                k += 1;
            }
            assert_eq!(k, hints.len());
        }
    }

    #[test]
    fn reported_history_hides_codes_the_operator_did_not_know() {
        // Advice mode uses placeholders for unknown pieces. A report must not
        // smuggle those placeholders into the public history as if they were
        // real identities.
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let ours = g.b.node(2, 5, 1);
        let target = g.b.node(2, 5, 2);
        g.force_place(0, ours, PLT);
        g.force_place(2, target, ENG); // placeholder for an unknown enemy
        g.turn = 0;
        let mv = g.moves_for(0).into_iter().find(|m| m.to == target).unwrap();
        let h = g.apply_reported_as(mv, Reported::Win, 0).unwrap();
        assert_eq!(h.att, PLT, "our own attacker is known");
        assert_eq!(h.def, EMPTY, "the enemy identity is unknown");
        assert_eq!(h.def_owner, 2);

        // An enemy attack on our piece: the defender's identity is known, the
        // attacker's is not. Rank inference from our known defender still
        // works, which is exactly what an advice bot should use.
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let ours = g.b.node(2, 5, 1);
        let target = g.b.node(2, 4, 1);
        g.force_place(0, target, PLT);
        g.force_place(2, ours, ENG); // placeholder enemy attacker
        g.turn = 2;
        let mv = g.moves_for(2).into_iter().find(|m| m.to == target).unwrap();
        let h = g.apply_reported_as(mv, Reported::Win, 0).unwrap();
        assert_eq!(h.att, EMPTY, "the enemy attacker is unknown");
        assert_eq!(h.def, PLT, "our defender is known");
        assert!(g.rank_floor(0, target) > rank(PLT));
    }

    #[test]
    fn flag_capture_ends_game() {
        let mut g = game_with(MapKind::Two, Visibility::All, [true, false, true, false]);
        let flag = g.b.hq[2][0];
        let adj = g.b.node(2, 5, 2);
        g.force_place(2, flag, FLAG);
        g.force_place(0, adj, CIC);
        let mv = g.moves_for(0).into_iter().find(|m| m.to == flag).unwrap();
        g.turn = 0;
        g.apply(mv);
        assert_eq!(g.status, Status::Finished { winner: 0 });
        assert!(!g.alive[2]);
    }

    #[test]
    fn no_move_eliminates() {
        let mut g = game_with(MapKind::Two, Visibility::All, [true, false, true, false]);
        // Player 2 has only a flag in a headquarters: no legal move.
        let flag = g.b.hq[2][0];
        g.force_place(2, flag, FLAG);
        g.force_place(0, g.b.hq[0][0], FLAG);
        g.force_place(0, g.b.node(0, 1, 1), CIC);
        g.turn = 0;
        let mv = g.moves_for(0)[0];
        g.apply(mv);
        assert!(!g.alive[2]);
        assert_eq!(g.status, Status::Finished { winner: 0 });
    }

    #[test]
    fn quiet_draw() {
        let mut g = empty_game(MapKind::Two);
        g.force_place(0, g.b.hq[0][0], FLAG);
        g.force_place(0, g.b.node(0, 3, 1), ENG);
        g.force_place(2, g.b.hq[2][0], FLAG);
        g.force_place(2, g.b.node(2, 3, 1), ENG);
        g.draw_after = 6;
        g.turn = 0;
        let mut guard = 0;
        while g.status == Status::Playing && guard < 60 {
            guard += 1;
            let moves = g.legal_moves();
            let quiet = moves.into_iter().find(|m| g.code[m.to as usize] == EMPTY);
            match quiet {
                Some(m) => {
                    g.apply(m);
                }
                None => break,
            }
        }
        assert_eq!(g.status, Status::Draw);
    }

    #[test]
    fn setup_validation() {
        let b = Board::new(MapKind::Two);
        let mut rng = Rng::new(3);
        let layout = setup::random_layout(&b, 0, &mut rng);
        assert_eq!(layout.len(), 25);
        assert!(setup::validate(&b, 0, &layout).is_ok());
    }

    #[test]
    fn determinize_bounds_enemy_rank() {
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let target = g.b.node(2, 6, 1);
        let near = g.b.node(2, 5, 1);
        g.force_place(2, target, CIC);
        g.force_place(0, near, PLT);
        g.turn = 0;
        let mv = g.moves_for(0).into_iter().find(|m| m.to == target).unwrap();
        let h = g.apply(mv);
        assert_eq!(h.fight, Fight::DefenderWins);
        let mut rng = Rng::new(5);
        for _ in 0..40 {
            let d = g.determinize(0, &mut rng);
            let c = d.code[target as usize];
            assert!(rank(c) > rank(PLT) || c == MINE, "sampled {}", c);
            assert_ne!(c, BOMB, "a bomb would have died too");
        }
    }

    #[test]
    fn determinize_uses_move_history() {
        let b = Arc::new(Board::new(MapKind::Two));
        let mut rng = Rng::new(21);
        let mut g = Game::with_seats(b.clone(), Visibility::Dark, [true, false, true, false]);
        // Give player 2 a full layout, then let one engineer walk forward.
        for (n, c) in setup::random_layout(&b, 2, &mut rng) {
            if c != MINE && c != FLAG {
                g.force_place(2, n, ENG);
            }
        }
        let target = g.b.node(2, 4, 1);
        g.clear_square(target);
        g.force_place(2, g.b.node(2, 2, 1), ARM);
        g.turn = 2;
        let from = g.b.node(2, 2, 1);
        // Walk it to a mine-allowed row (row 5) so the constraint matters.
        let step = g.b.node(2, 3, 1);
        g.clear_square(step);
        g.force_place(2, step, ARM);
        g.clear_square(from);
        g.force_place(2, from, ENG);
        g.turn = 2;
        let mv = g.moves_for(2).into_iter().find(|m| m.to == target).unwrap();
        g.apply(mv);
        assert_eq!(g.owner[target as usize], 2);
        for _ in 0..40 {
            let d = g.determinize(0, &mut rng);
            assert_ne!(d.code[target as usize], MINE, "moved piece is no mine");
            assert_ne!(d.code[target as usize], FLAG, "moved piece is no flag");
        }
    }

    #[test]
    fn death_aware_sampling_removes_a_known_dead_engineer() {
        // Our 排长 ate an enemy piece. A 排长 can only beat a 工兵, so we know
        // one of the three enemy 工兵 died even though we never saw its face.
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let ours = g.b.node(2, 5, 1);
        let victim = g.b.node(2, 4, 1);
        g.force_place(0, ours, PLT);
        g.force_place(2, victim, ENG);
        g.turn = 0;
        let mv = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.from == ours && m.to == victim)
            .unwrap();
        assert_eq!(g.apply(mv).fight, Fight::AttackerWins);
        // Our 排长 can only have eaten a 工兵, so the hint must say exactly
        // that — without reading the dead piece's real code.
        let hints = g.death_hints(0);
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].0, 2, "the south seat lost the piece");
        assert_eq!(hints[0].1[ENG as usize], 1);
        assert_eq!(hints[0].1[PLT as usize], 0);
        assert_eq!(hints[0].1[BOMB as usize], 0);
        // With three hidden enemy pieces left, at most two can be 工兵.
        g.force_place(2, g.b.node(2, 3, 1), ENG);
        g.force_place(2, g.b.node(2, 3, 2), ENG);
        g.force_place(2, g.b.node(2, 3, 3), PLT);
        let mut rng = Rng::new(9);
        for _ in 0..200 {
            let d = g.determinize_deaths(0, &mut rng);
            let n = (0..d.b.n).filter(|&i| d.owner[i] == 2 && d.code[i] == ENG).count();
            assert!(n <= 2, "death-aware pool gave {} 工兵", n);
        }
    }

    #[test]
    fn engineer_win_means_the_victim_was_a_mine() {
        // Engineer vs engineer is a tie, so an engineer that *wins* can only
        // have cleared a mine. The old hint also allowed a surviving engineer,
        // which would remove a live piece from the enemy pool.
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let ours = g.b.node(2, 5, 1);
        let victim = g.b.node(2, 5, 2);
        g.force_place(0, ours, ENG);
        g.force_place(2, victim, MINE);
        g.turn = 0;
        let mv = g.moves_for(0).into_iter().find(|m| m.to == victim).unwrap();
        assert_eq!(g.apply(mv).fight, Fight::AttackerWins);
        let hints = g.death_hints(0);
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].0, 2);
        assert_eq!(hints[0].1[MINE as usize], 1);
        assert_eq!(hints[0].1[ENG as usize], 0, "the victim cannot be an engineer");
    }

    #[test]
    fn a_bomb_tied_with_a_mine_can_have_killed_a_mine() {
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let ours = g.b.node(2, 5, 1);
        let victim = g.b.node(2, 5, 2);
        g.force_place(0, ours, BOMB);
        g.force_place(2, victim, MINE);
        g.turn = 0;
        let mv = g.moves_for(0).into_iter().find(|m| m.to == victim).unwrap();
        assert_eq!(g.apply(mv).fight, Fight::BothDie);
        let hints = g.death_hints(0);
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].0, 2);
        assert_eq!(hints[0].1[MINE as usize], 1);
        assert_eq!(hints[0].1[BOMB as usize], 1);
    }

    #[test]
    fn four_player_death_hints_belong_to_the_losing_owner() {
        let mut g = game_with(MapKind::Four, Visibility::Dark, [true; 4]);
        // Seat 0 (north) kills a 工兵 of seat 1 (east). Only east's pool may
        // lose an engineer.
        g.history.push(Hist {
            player: 0,
            from: g.b.node(0, 5, 1),
            to: g.b.node(1, 5, 1),
            att: PLT,
            def: ENG,
            def_owner: 1,
            fight: Fight::AttackerWins,
        });
        let hints = g.death_hints(0);
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].0, 1);
        assert_eq!(hints[0].1[ENG as usize], 1);
        // A sound sampler is free to remove that engineer from seat 1, and
        // must not touch the identity of any other seat.
        g.force_place(2, g.b.node(2, 6, 1), CIC);
        g.force_place(0, g.b.node(0, 6, 1), FLAG);
        g.force_place(1, g.b.node(1, 6, 1), FLAG);
        g.force_place(3, g.b.node(3, 6, 1), FLAG);
        // Keep the sampler from needing a full setup: just check the hint
        // bookkeeping above. Full sampling is covered by the two-player test.
    }

    #[test]
    fn ally_railway_turns_reveal_engineers_only_when_enabled() {
        let mut g = game_with(MapKind::Four, Visibility::Dark, [true; 4]);
        let from = g.b.node(0, 1, 3);
        let to = 120u32;
        assert!(g.b.is_engineer_only_move(from, to));
        g.history.push(Hist {
            player: 2, // ally of seat 0
            from,
            to,
            att: PLT, // must not matter: geometry alone proves engineer
            def: EMPTY,
            def_owner: NOBODY,
            fight: Fight::Moved,
        });
        assert!(!g.engineer_flags(0, true, false)[to as usize]);
        assert!(g.engineer_flags(0, true, true)[to as usize]);
        // The viewer's own pieces are known already and never need a flag.
        g.history[0].player = 0;
        assert!(!g.engineer_flags(0, true, true)[to as usize]);
    }

    #[test]
    fn hidden_fights_in_dark_mode_do_not_leak_an_allies_piece() {
        let mut g = game_with(MapKind::Four, Visibility::Dark, [true; 4]);
        let to = g.b.node(1, 5, 1);
        // Seat 2 is our ally. Its 排长 attacks east's 司令 and dies. We did
        // not see the ally's piece, so we may not infer from its rank.
        g.history.push(Hist {
            player: 2,
            from: g.b.node(2, 5, 1),
            to,
            att: PLT,
            def: CIC,
            def_owner: 1,
            fight: Fight::DefenderWins,
        });
        assert!(g.death_hints(0).is_empty(), "ally's attacker code is unknown");
        assert_eq!(g.rank_floor(0, to), 0, "do not infer from an unseen ally");
        // In a two-player game the attacker is ours and visible, so the same
        // fight *does* prove the defender is above a 排长.
        let mut h = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let to2 = h.b.node(2, 5, 1);
        h.history.push(Hist {
            player: 0,
            from: h.b.node(2, 4, 1),
            to: to2,
            att: PLT,
            def: CIC,
            def_owner: 2,
            fight: Fight::DefenderWins,
        });
        assert!(h.rank_floor(0, to2) > rank(PLT));
    }

    #[test]
    fn determinize_respects_starting_placement_and_never_leaks_a_true_code() {
        let b = Arc::new(Board::new(MapKind::Two));
        let mut g = Game::with_seats(b.clone(), Visibility::Dark, [true, false, true, false]);
        let front = g.b.node(2, 1, 1);
        g.force_place(2, front, PLT);
        let mut rng = Rng::new(31);
        for _ in 0..200 {
            let d = g.determinize(0, &mut rng);
            let c = d.code[front as usize];
            assert_ne!(c, BOMB, "an unmoved front-row piece cannot be a bomb");
            assert_ne!(c, MINE, "a front-row piece cannot be a mine");
            assert_ne!(c, FLAG, "the flag is in a headquarters");
        }
        // Make every hard-consistent code impossible for this moved defender:
        // it walked to the front, then survived our 司令's attack. A moved
        // piece is not a mine/flag, a bomb would have tied, and no rank is
        // above 司令. The fallback must still overwrite the hidden square
        // instead of leaving the true code copied by `clone_light`.
        g.history.push(Hist {
            player: 2,
            from: g.b.node(2, 2, 1),
            to: front,
            att: PLT,
            def: EMPTY,
            def_owner: NOBODY,
            fight: Fight::Moved,
        });
        g.history.push(Hist {
            player: 0,
            from: g.b.node(0, 2, 1),
            to: front,
            att: CIC,
            def: CIC,
            def_owner: 2,
            fight: Fight::DefenderWins,
        });
        for _ in 0..40 {
            let d = g.determinize_deaths(0, &mut rng);
            assert_ne!(
                d.code[front as usize], PLT,
                "an unfillable slot must not expose the true code"
            );
        }
    }

    #[test]
    fn railway_turn_pins_enemy_to_engineer() {
        // North (seat 0) is the mover, south (seat 2) watches. A north engineer
        // can turn from the front middle into star 120; no other piece can.
        let mut g = game_with(MapKind::Four, Visibility::Dark, [true, false, true, false]);
        let from = g.b.node(0, 1, 3);
        let to = 120u32;
        g.force_place(0, from, ENG);
        g.turn = 0;
        let mv = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.from == from && m.to == to)
            .expect("engineer can turn into the centre");
        assert!(g.b.is_engineer_only_move(from, to));
        g.apply(mv);
        // The south seat must infer this piece is an engineer from the move
        // alone, without ever seeing its face.
        let mut rng = Rng::new(3);
        for _ in 0..60 {
            let d = g.determinize_deaths(2, &mut rng);
            assert_eq!(d.code[to as usize], ENG, "turn-maker is pinned to 工兵");
        }
    }

    #[test]
    fn four_player_railway_turn_pins_an_enemy_to_engineer() {
        // East (seat 1) is south's (seat 2) enemy in a four-player game. The
        // same engineer-only railway turn must pin east's piece even though
        // there are two opponents with separate piece pools.
        let mut g = game_with(MapKind::Four, Visibility::Dark, [true; 4]);
        let from = g.b.node(1, 1, 3);
        let to = 120u32;
        assert!(g.b.is_engineer_only_move(from, to));
        g.force_place(1, from, ENG);
        g.turn = 1;
        let mv = g
            .moves_for(1)
            .into_iter()
            .find(|m| m.from == from && m.to == to)
            .expect("east engineer can turn into the centre");
        g.apply(mv);
        // Fill nothing else: the determinization only has to lock this node.
        let mut rng = Rng::new(5);
        for _ in 0..40 {
            let d = g.determinize_deaths(2, &mut rng);
            assert_eq!(d.code[to as usize], ENG, "east turn-maker is an engineer");
        }
    }

    #[test]
    fn determinize_keeps_visible_pieces() {
        let b = Arc::new(Board::new(MapKind::Two));
        let mut rng = Rng::new(11);
        let lay0 = setup::random_layout(&b, 0, &mut rng);
        let lay2 = setup::random_layout(&b, 2, &mut rng);
        let seats = [true, false, true, false];
        let mut g = Game::with_seats(b.clone(), Visibility::Dark, seats);
        for (n, c) in lay0 {
            g.force_place(0, n, c);
        }
        for (n, c) in lay2 {
            g.force_place(2, n, c);
        }
        let mut r2 = Rng::new(5);
        let d = g.determinize(0, &mut r2);
        for i in 0..b.n {
            if g.owner[i] == 0 {
                assert_eq!(d.code[i], g.code[i]);
            }
        }
        // Total piece counts must stay right for player 2.
        let mut cnt = [0u8; NUM_CODES];
        for i in 0..b.n {
            if d.owner[i] == 2 {
                cnt[d.code[i] as usize] += 1;
            }
        }
        for c in 1..NUM_CODES as u8 {
            assert_eq!(cnt[c as usize], code_count(c), "code {}", c);
        }
    }
}
