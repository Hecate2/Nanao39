use super::*;

impl Game {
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
}
