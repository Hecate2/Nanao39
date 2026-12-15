use super::*;

impl Game {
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
}
