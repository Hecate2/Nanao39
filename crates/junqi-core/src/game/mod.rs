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
}

mod moves;
mod resolve;
mod belief;
mod view;

#[cfg(test)]
mod tests;
