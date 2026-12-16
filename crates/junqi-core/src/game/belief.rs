use super::*;

impl Game {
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
    pub(super) fn engineer_flags(&self, viewer: u8, bounds: bool, ally_turns: bool) -> [bool; MAX_NODES] {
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
    pub(super) fn death_hints(&self, viewer: u8) -> Vec<(u8, [u8; NUM_CODES])> {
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
        self.determinize_with_cache_opt(viewer, rng, prior, guard, cache, false)
    }

    /// As `determinize_with_cache`, but when `prior_fixed` is set the
    /// multiplicative belief prior also chooses the flag's headquarters and
    /// each mine's square instead of only the remaining mobile pieces. The
    /// board model reads the whole position and predicts all codes, so
    /// ignoring its flag/mine marginals throws away part of the posterior.
    pub fn determinize_with_cache_opt(
        &self,
        viewer: u8,
        rng: &mut Rng,
        prior: Option<&[f32]>,
        guard: f32,
        cache: &BeliefCache,
        prior_fixed: bool,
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
                    let pick = if prior_fixed {
                        if let Some(pr) = prior {
                            let mut total = 0.0f32;
                            for k in 0..hn {
                                total += pr[hqs[k] * NUM_CODES + FLAG as usize].max(0.0);
                            }
                            if total > 0.0 {
                                let mut r = (rng.next_u64() as f32 / u64::MAX as f32) * total;
                                let mut c = hqs[hn - 1];
                                for k in 0..hn {
                                    let w = pr[hqs[k] * NUM_CODES + FLAG as usize].max(0.0);
                                    r -= w;
                                    if r < 0.0 {
                                        c = hqs[k];
                                        break;
                                    }
                                }
                                c
                            } else {
                                hqs[rng.below(hn as u32) as usize]
                            }
                        } else {
                            hqs[rng.below(hn as u32) as usize]
                        }
                    } else {
                        hqs[rng.below(hn as u32) as usize]
                    };
                    let idx = pick;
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
                let use_prior = prior_fixed && prior.is_some();
                let idx = if guard > 1.0 || use_prior {
                    let weight = |i: usize| -> f32 {
                        let mut w = if near[i] { guard } else { 1.0 };
                        if use_prior {
                            if let Some(pr) = prior {
                                w *= pr[i * NUM_CODES + MINE as usize].max(0.0);
                            }
                        }
                        w
                    };
                    let mut total = 0.0f32;
                    for k in 0..cn {
                        total += weight(cand[k]);
                    }
                    if total <= 0.0 {
                        Some(cand[rng.below(cn as u32) as usize])
                    } else {
                        let mut pick = (rng.next_u64() as f32 / u64::MAX as f32) * total;
                        let mut chosen = None;
                        for k in 0..cn {
                            let i = cand[k];
                            pick -= weight(i);
                            if pick < 0.0 {
                                chosen = Some(i);
                                break;
                            }
                        }
                        chosen.or(Some(cand[cn - 1]))
                    }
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
}
