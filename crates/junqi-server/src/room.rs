//! One game room: seats, layouts, the live game and bot moves.

use std::sync::{Arc, OnceLock};

use junqi_ai::belief::BeliefModel;
use junqi_ai::{Bot, GreedyBot, PimcBot, Weights, DEFAULT_BELIEF_GUARD};
use junqi_core::*;

/// Load the trained hidden-piece belief models if they are next to the server.
/// The four-player board gets its own model when present and otherwise falls
/// back to the shared one; without either file the bot uses the plain search.
fn human_layout_pool() -> Option<Arc<junqi_ai::LayoutPool>> {
    static POOL: OnceLock<Option<Arc<junqi_ai::LayoutPool>>> = OnceLock::new();
    POOL.get_or_init(|| {
        let text = std::fs::read_to_string("models/layout-human.txt").ok()?;
        junqi_ai::load_layout_pool(&text).map(Arc::new)
    })
    .clone()
}

fn with_belief(mut b: PimcBot) -> PimcBot {
    b.belief_guard = DEFAULT_BELIEF_GUARD;
    b.layout_pool = human_layout_pool();
    // The learned prior also chooses the flag HQ and mine squares (fair
    // matches: 0.539 four-player / 0.525 two-player vs uniform placement).
    b.belief_flag_mine = true;
    // Two-player map: the conditional-softmax per-piece model. v3 is trained
    // on human-layout selfplay (fair canonical 400 games: 0.63 vs the old
    // default), so it also turns on human opening layouts on the two-player
    // map (the per-camp geometry and setup rules are identical). Older installs
    // fall back to cond-two, which expects the old defensive layouts.
    let mut loaded = false;
    for (path, v3) in [("models/belief-cond-two-v3.txt", true), ("models/belief-cond-two.txt", false)] {
        if let Ok(text) = std::fs::read_to_string(path) {
            if let Some(m) = BeliefModel::load(&text) {
                b.model = Some(Arc::new(m));
                b.belief_cond_two = true;
                b.belief_lr = 1.0;
                b.layout_pool_two = v3;
                loaded = true;
                break;
            }
        }
    }
    if !loaded {
        if let Ok(text) = std::fs::read_to_string("models/belief-default.txt") {
            if let Some(m) = BeliefModel::load(&text) {
                b.model = Some(Arc::new(m));
                b.belief_lr = 1.0;
            }
        }
    }
    // Prefer the midgame-trajectory four-player model; keep belief-four.txt
    // as the fallback for installs that have not pulled the newer file.
    for path in ["models/belief-mid.txt", "models/belief-four.txt"] {
        if let Ok(text) = std::fs::read_to_string(path) {
            if let Some(m) = BeliefModel::load(&text) {
                b.model_four = Some(Arc::new(m));
                b.belief_lr = 1.0;
                break;
            }
        }
    }
    // The whole-board Transformer beats every per-piece model on the team map;
    // the two-player map keeps the per-piece prior, where the board model loses
    // head to head. Without the file the count balance stays on, because that
    // is what recovers most of the same gain for a per-piece prior.
    if let Ok(text) = std::fs::read_to_string("models/board-four.txt") {
        if let Some(m) = junqi_ai::BoardModel::load(&text) {
            b.board_four = Some(Arc::new(m));
            b.belief_lr = 1.0;
            b.belief_joint = false;
        }
    } else {
        b.belief_joint = true;
    }
    b
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SeatKind {
    Human,
    Bot,
    Open,
}

impl SeatKind {
    pub fn as_str(self) -> &'static str {
        match self {
            SeatKind::Human => "human",
            SeatKind::Bot => "bot",
            SeatKind::Open => "open",
        }
    }

    pub fn parse(s: &str) -> Option<SeatKind> {
        match s {
            "human" | "h" | "player" => Some(SeatKind::Human),
            "bot" | "ai" => Some(SeatKind::Bot),
            "open" | "none" | "" => Some(SeatKind::Open),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub struct Seat {
    pub kind: SeatKind,
    pub name: String,
    pub profile: String,
}

impl Seat {
    pub fn human(name: &str) -> Seat {
        Seat {
            kind: SeatKind::Human,
            name: name.into(),
            profile: String::new(),
        }
    }
    pub fn bot(name: &str, profile: &str) -> Seat {
        Seat {
            kind: SeatKind::Bot,
            name: name.into(),
            profile: profile.into(),
        }
    }
    pub fn open() -> Seat {
        Seat {
            kind: SeatKind::Open,
            name: "空位".into(),
            profile: String::new(),
        }
    }
}

pub struct Room {
    pub id: String,
    pub key: String,
    pub map: MapKind,
    pub vis: Visibility,
    pub board: Arc<Board>,
    pub seats: [Seat; 4],
    pub layouts: [Option<Vec<(u32, u8)>>; 4],
    pub game: Option<Game>,
    pub version: u64,
    pub created: u64,
    pub bot_ms: u64,
    /// Advice mode: the other pieces are unknown and the user reports each
    /// fight result. The engine only knows the operator's own layout.
    pub report: bool,
    /// Which seat's pieces the operator actually knows in an advice room.
    pub report_seat: usize,
    /// Position after each ply, for read-only replay and for undo. Entry 0 is
    /// the initial position; `snapshots[p]` is the position after `p` moves.
    snapshots: Vec<Game>,
    /// Earliest time the next bot move is allowed. Polling clients all ask
    /// for state, so without this two clients could advance two bot moves
    /// between two frames and the UI would have to skip an animation.
    last_tick: u64,
}

/// Minimum wall-clock spacing between automatic bot moves.
const BOT_TICK_MS: u64 = 350;

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

impl Room {
    pub fn new(id: &str, key: &str, map: MapKind, vis: Visibility, seats: [Seat; 4]) -> Room {
        Room {
            id: id.into(),
            key: key.into(),
            map,
            vis,
            board: Arc::new(Board::new(map)),
            seats,
            layouts: Default::default(),
            game: None,
            version: 1,
            created: now_ms(),
            bot_ms: 0,
            report: false,
            report_seat: 0,
            snapshots: Vec::new(),
            last_tick: 0,
        }
    }

    /// A room for advising on a real game: every seat is controlled by the
    /// operator, and every piece starts as an unknown mobile placeholder.
    pub fn observed(id: &str, key: &str, map: MapKind, vis: Visibility, seats: [Seat; 4]) -> Room {
        let mut r = Room::new(id, key, map, vis, seats);
        r.report = true;
        r.report_seat = 0;
        let mut mask = [false; 4];
        for p in 0..4 {
            mask[p] = r.board.camp_exists[p];
        }
        let mut g = Game::with_seats(r.board.clone(), vis, mask);
        for p in 0..4 {
            if !r.board.camp_exists[p] {
                continue;
            }
            for &n in &r.board.setup[p] {
                g.force_place(p as u8, n, ENG);
            }
        }
        r.snapshots.push(g.clone());
        r.game = Some(g);
        r
    }

    /// Replace one seat's pieces in an advice room (the operator's own layout).
    pub fn set_own_layout(&mut self, seat: usize, layout: &[(u32, u8)]) -> Result<(), String> {
        if !self.board.camp_exists[seat] {
            return Err("no such seat".into());
        }
        let g = self.game.as_mut().ok_or("game not started")?;
        for &(n, c) in layout {
            if !self.board.setup[seat].contains(&n) {
                return Err(format!("node {} is not a setup point", n));
            }
            if c == EMPTY || c as usize >= NUM_CODES {
                return Err(format!("bad piece code {}", c));
            }
            g.force_place(seat as u8, n, c);
        }
        self.report_seat = seat;
        self.snapshots.clear();
        self.snapshots.push(g.clone());
        self.version += 1;
        Ok(())
    }

    pub fn seat_mask(&self) -> [bool; 4] {
        let mut m = [false; 4];
        for p in 0..4 {
            m[p] = self.board.camp_exists[p] && self.seats[p].kind != SeatKind::Open;
        }
        m
    }

    /// Normal rooms only accept moves from seats a person actually controls.
    pub fn is_human_seat(&self, seat: u8) -> bool {
        self.seats
            .get(seat as usize)
            .map(|s| s.kind == SeatKind::Human)
            .unwrap_or(false)
    }

    fn bot_for(&self, seat: usize) -> Box<dyn Bot> {
        let seed = (self.version + 1)
            .wrapping_mul(6364136223846793005)
            .wrapping_add((seat as u64).wrapping_mul(1442695040888963407));
        let w = Weights::default();
        match self.seats[seat].profile.as_str() {
            "easy" => Box::new(GreedyBot::new(seed, w)),
            "hard" => Box::new(with_belief(PimcBot::new(seed, w, 2, 4))),
            // Depth 3 on both maps (16 samples on the four-player map) with
            // the trained belief model. The four-player sample count matches
            // the CLI default: 4 -> 16 scored 0.613/0.658 in two 200-game
            // fair canonical-shell matches (0.635 over 400 games).
            "master" => {
                let mut b = PimcBot::new(seed, w, 3, 8);
                b.depth_four = 3;
                b.samples_four = 16;
                Box::new(with_belief(b))
            }
            _ => Box::new(with_belief(PimcBot::new(seed, w, 2, 4))),
        }
    }

    /// Fill in bot layouts and start the game.
    pub fn start(&mut self) -> Result<(), String> {
        if self.game.is_some() {
            return Err("game already started".into());
        }
        let mask = self.seat_mask();
        for p in 0..4 {
            if self.seats[p].kind == SeatKind::Open {
                continue;
            }
            if self.seats[p].kind == SeatKind::Bot && self.layouts[p].is_none() {
                let mut rng = Rng::new((self.unique() + p as u64) | 1);
                let mut bot = self.bot_for(p);
                self.layouts[p] = Some(bot.layout(&self.board, p as u8, &mut rng));
            }
            if self.seats[p].kind == SeatKind::Human && self.layouts[p].is_none() {
                let mut rng = Rng::new((self.unique() + p as u64) | 1);
                self.layouts[p] = Some(junqi_core::heuristic_layout(&self.board, p as u8, &mut rng, 1));
            }
            if let Some(l) = &self.layouts[p] {
                validate(&self.board, p as u8, l)?;
            }
        }
        let mut g = Game::with_seats(self.board.clone(), self.vis, mask);
        for p in 0..4 {
            if let Some(l) = &self.layouts[p] {
                for &(n, c) in l {
                    g.force_place(p as u8, n, c);
                }
            }
        }
        self.snapshots.clear();
        self.snapshots.push(g.clone());
        self.game = Some(g);
        self.version += 1;
        // Do not advance bots here. The browser asks for state repeatedly and
        // `tick_bots` plays exactly one bot move per request, so every move can
        // be animated instead of jumping several plies between two frames.
        self.last_tick = now_ms();
        Ok(())
    }

    fn unique(&self) -> u64 {
        let mut h = 1469598103934665603u64;
        for b in self.id.as_bytes() {
            h = (h ^ *b as u64).wrapping_mul(1099511628211);
        }
        h ^ now_ms()
    }

    pub fn set_layout(&mut self, seat: usize, layout: Vec<(u32, u8)>) -> Result<(), String> {
        if self.game.is_some() {
            return Err("game already started".into());
        }
        if !self.board.camp_exists[seat] {
            return Err("no such seat".into());
        }
        validate(&self.board, seat as u8, &layout)?;
        self.layouts[seat] = Some(layout);
        self.version += 1;
        Ok(())
    }

    pub fn apply_with(
        &mut self,
        seat: u8,
        from: u32,
        to: u32,
        rep: Reported,
    ) -> Result<(), String> {
        let report = self.report;
        let g = self.game.as_mut().ok_or("game not started")?;
        if g.status != Status::Playing {
            return Err("game is over".into());
        }
        if g.turn != seat {
            return Err("not your turn".into());
        }
        let mv = Mv::new(from, to);
        if !g.is_legal(mv) {
            return Err("illegal move".into());
        }
        if report {
            g.apply_reported_as(mv, rep, self.report_seat as u8)?;
        } else {
            g.apply(mv);
        }
        self.version += 1;
        self.record_snapshot();
        // Give the client time to animate this move before a bot reply.
        self.last_tick = now_ms();
        Ok(())
    }

    fn record_snapshot(&mut self) {
        if let Some(g) = &self.game {
            if self.snapshots.last().map(|s| s.ply) != Some(g.ply) {
                self.snapshots.push(g.clone());
            }
        }
    }

    /// Play at most one automatic bot move, spaced by `BOT_TICK_MS`. This is
    /// called by state polling, so each request exposes a single new ply.
    pub fn tick_bots(&mut self) {
        let now = now_ms();
        if now.saturating_sub(self.last_tick) < BOT_TICK_MS {
            return;
        }
        let seat = match &self.game {
            Some(g) if g.status == Status::Playing => g.turn as usize,
            _ => return,
        };
        if self.seats[seat].kind != SeatKind::Bot {
            return;
        }
        self.last_tick = now;
        self.advance_bots(1);
    }

    /// Let bots play while it is their turn.
    pub fn advance_bots(&mut self, max_moves: u32) {
        for _ in 0..max_moves {
            let seat = match &self.game {
                Some(g) if g.status == Status::Playing => g.turn as usize,
                _ => return,
            };
            if self.seats[seat].kind != SeatKind::Bot {
                return;
            }
            let t0 = std::time::Instant::now();
            let mut bot = self.bot_for(seat);
            let mv = {
                let g = self.game.as_ref().unwrap();
                bot.choose(g, seat as u8)
            };
            self.bot_ms += t0.elapsed().as_millis() as u64;
            let Some(mv) = mv else { return };
            let next = if let Some(g) = self.game.as_mut() {
                g.apply(mv);
                g.clone()
            } else {
                return;
            };
            self.snapshots.push(next);
            self.version += 1;
        }
    }

    /// The single human seat in a human-vs-bots room, if undo is legal.
    fn undo_seat(&self) -> Option<usize> {
        if self.report {
            return None;
        }
        let mut me = None;
        for p in 0..4 {
            if self.board.camp_exists[p] && self.seats[p].kind == SeatKind::Human {
                if me.is_some() {
                    return None;
                }
                me = Some(p);
            }
        }
        let me = me?;
        for p in 0..4 {
            if p == me || !self.board.camp_exists[p] {
                continue;
            }
            if !matches!(self.seats[p].kind, SeatKind::Bot | SeatKind::Open) {
                return None;
            }
        }
        Some(me)
    }

    /// Turn an empty seat into a human seat when someone joins an online room.
    pub fn claim_seat(&mut self, seat: usize) -> Result<(), String> {
        if seat >= 4 || !self.board.camp_exists[seat] {
            return Err("no such seat".into());
        }
        match self.seats[seat].kind {
            SeatKind::Human => return Ok(()),
            SeatKind::Bot => return Err("seat is taken by a bot".into()),
            SeatKind::Open => {}
        }
        if self.game.is_some() {
            return Err("game already started".into());
        }
        self.seats[seat] = Seat::human(&format!("玩家{}", seat + 1));
        self.version += 1;
        Ok(())
    }

    pub fn can_undo(&self) -> bool {
        let Some(me) = self.undo_seat() else {
            return false;
        };
        self.game
            .as_ref()
            .map(|g| g.history.iter().any(|h| h.player as usize == me))
            .unwrap_or(false)
    }

    /// Rewind to just before the human's most recent move. This is only
    /// offered in single-human games; online games with another human would
    /// otherwise let one player roll back the other's moves.
    pub fn undo(&mut self, seat: u8) -> Result<(), String> {
        let Some(me) = self.undo_seat() else {
            return Err("只有单人对抗电脑的棋局可以悔棋".into());
        };
        if seat as usize != me {
            return Err("not your room".into());
        }
        let k = {
            let g = self.game.as_ref().ok_or("game not started")?;
            g.history
                .iter()
                .rposition(|h| h.player as usize == me)
                .ok_or("还没有可以悔的走子")?
        };
        let snap = self.snapshots.get(k).cloned().ok_or("缺少历史局面")?;
        self.snapshots.truncate(k + 1);
        self.game = Some(snap);
        self.version += 1;
        self.last_tick = now_ms();
        Ok(())
    }

    /// Best move for a seat, computed from that seat's information only, with
    /// the reason it was picked.
    pub fn advice(&self, seat: u8) -> Result<(Mv, f32, u64, junqi_ai::Explain), String> {
        let g = self.game.as_ref().ok_or("game not started")?;
        if g.status != Status::Playing {
            return Err("game is over".into());
        }
        let t0 = std::time::Instant::now();
        let mut rng = Rng::new(now_ms() | 1);
        let mut bot = PimcBot::new(now_ms() | 1, Weights::default(), 2, 4);
        let mv = bot.choose(g, seat).ok_or("no move")?;
        let ex = junqi_ai::explain(g, seat, mv, &Weights::default(), 6, &mut rng);
        Ok((mv, 0.0, t0.elapsed().as_millis() as u64, ex))
    }

    fn events_of(g: &Game) -> Json {
        let list: Vec<Json> = g
            .history
            .iter()
            .enumerate()
            .rev()
            .take(80)
            .rev()
            .map(|(i, h)| {
                let r = match h.fight {
                    Fight::Moved => "move",
                    Fight::AttackerWins => "win",
                    Fight::DefenderWins => "lose",
                    Fight::BothDie => "both",
                    Fight::FlagTaken => "flag",
                };
                Json::obj(vec![
                    ("ply", Json::num((i + 1) as f64)),
                    ("p", Json::num(h.player as f64)),
                    ("f", Json::num(h.from as f64)),
                    ("t", Json::num(h.to as f64)),
                    ("r", Json::str(r)),
                ])
            })
            .collect();
        Json::Arr(list)
    }

    pub fn state(&self, viewer: Option<u8>) -> Json {
        self.state_for(self.game.as_ref(), viewer, None)
    }

    /// State at a past ply. `ply` may be any snapshot from 0 to the latest
    /// position; an out-of-range value falls back to the live position.
    pub fn state_at(&self, viewer: Option<u8>, ply: Option<u32>) -> Json {
        if let Some(p) = ply {
            if let Some(g) = self.snapshots.get(p as usize) {
                return self.state_for(Some(g), viewer, Some(p));
            }
        }
        self.state_for(self.game.as_ref(), viewer, None)
    }

    fn state_for(&self, game: Option<&Game>, viewer: Option<u8>, review: Option<u32>) -> Json {
        let live_ply = self.game.as_ref().map(|g| g.ply).unwrap_or(0);
        let max_ply = self
            .snapshots
            .last()
            .map(|g| g.ply)
            .unwrap_or(live_ply);
        let mut out = Vec::new();
        out.push(("room", Json::str(&self.id)));
        out.push(("map", Json::str(self.map.name())));
        out.push(("vis", Json::str(self.vis.name())));
        out.push(("version", Json::num(self.version as f64)));
        out.push(("bot_ms", Json::num(self.bot_ms as f64)));
        out.push(("report", Json::Bool(self.report)));
        out.push(("livePly", Json::num(live_ply as f64)));
        out.push(("maxPly", Json::num(max_ply as f64)));
        out.push(("review", Json::Bool(review.is_some())));
        let seats: Vec<Json> = (0..4)
            .map(|p| {
                Json::obj(vec![
                    ("seat", Json::num(p as f64)),
                    ("kind", Json::str(self.seats[p].kind.as_str())),
                    ("name", Json::str(&self.seats[p].name)),
                    ("profile", Json::str(&self.seats[p].profile)),
                    ("exists", Json::Bool(self.board.camp_exists[p])),
                    ("ready", Json::Bool(self.layouts[p].is_some())),
                    (
                        "alive",
                        Json::Bool(match game {
                            Some(g) => g.alive[p],
                            None => true,
                        }),
                    ),
                ])
            })
            .collect();
        out.push(("seats", Json::Arr(seats)));
        let teams: Vec<Json> = match game {
            Some(g) => (0..4).map(|p| Json::num(g.teams[p] as f64)).collect(),
            None => (0..4).map(|p| Json::num((p % 2) as f64)).collect(),
        };
        out.push(("teams", Json::Arr(teams)));

        match game {
            None => {
                out.push(("phase", Json::str("setup")));
                out.push(("turn", Json::Null));
                out.push(("ply", Json::num(0.0)));
                out.push(("viewPly", Json::num(0.0)));
                out.push(("undoable", Json::Bool(false)));
                out.push(("legal", Json::Arr(vec![])));
                let mut nodes = Vec::new();
                for p in 0..4 {
                    if Some(p) != viewer.map(|v| v as usize) {
                        continue;
                    }
                    if let Some(l) = &self.layouts[p] {
                        for &(n, c) in l {
                            nodes.push(Json::obj(vec![
                                ("id", Json::num(n as f64)),
                                ("c", Json::num(c as f64)),
                                ("o", Json::num(p as f64)),
                                ("pub", Json::Bool(true)),
                            ]));
                        }
                    }
                }
                out.push(("nodes", Json::Arr(nodes)));
                out.push(("events", Json::Arr(vec![])));
                out.push(("winner", Json::Null));
            }
            Some(g) => {
                let phase = match g.status {
                    Status::Playing => "playing",
                    Status::Draw => "draw",
                    Status::Finished { .. } => "over",
                };
                out.push(("phase", Json::str(phase)));
                out.push(("turn", Json::num(g.turn as f64)));
                out.push(("ply", Json::num(g.ply as f64)));
                out.push(("viewPly", Json::num(g.ply as f64)));
                out.push((
                    "undoable",
                    Json::Bool(review.is_none() && self.can_undo()),
                ));
                let v = viewer.filter(|&v| v < 4);
                let mut nodes = Vec::new();
                for i in 0..g.b.n {
                    let c = match v {
                        Some(v) => g.visible(v, i),
                        None => {
                            if g.vis == Visibility::All {
                                g.code[i]
                            } else {
                                g.known[i]
                            }
                        }
                    };
                    let o = g.owner[i];
                    if c == EMPTY && o == NOBODY {
                        continue;
                    }
                    let public = g.known[i] != EMPTY;
                    nodes.push(Json::obj(vec![
                        ("id", Json::num(i as f64)),
                        ("c", Json::num(c as f64)),
                        ("o", Json::num(o as f64)),
                        ("pub", Json::Bool(public)),
                    ]));
                }
                out.push(("nodes", Json::Arr(nodes)));
                let legal: Vec<Json> = if g.status == Status::Playing
                    && review.is_none()
                    && v.map(|x| self.report || x == g.turn).unwrap_or(false)
                {
                    g.legal_moves()
                        .into_iter()
                        .map(|m| Json::Arr(vec![Json::num(m.from as f64), Json::num(m.to as f64)]))
                        .collect()
                } else {
                    Vec::new()
                };
                out.push(("legal", Json::Arr(legal)));
                out.push(("events", Self::events_of(g)));
                let winner = match g.status {
                    Status::Finished { winner } => Json::num(winner as f64),
                    _ => Json::Null,
                };
                out.push(("winner", winner));
            }
        }
        Json::Obj(out.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    }

    pub fn summary(&self) -> Json {
        let phase = match &self.game {
            None => "setup",
            Some(g) => match g.status {
                Status::Playing => "playing",
                Status::Draw => "draw",
                Status::Finished { .. } => "over",
            },
        };
        Json::obj(vec![
            ("room", Json::str(&self.id)),
            ("map", Json::str(self.map.name())),
            ("vis", Json::str(self.vis.name())),
            ("phase", Json::str(phase)),
            (
                "seats",
                Json::Arr(
                    self.seats
                        .iter()
                        .map(|s| Json::str(format!("{}:{}", s.name, s.kind.as_str())))
                        .collect(),
                ),
            ),
        ])
    }
}

/// Board geometry for the browser (nodes plus road and rail edges).
pub fn board_json(b: &Board) -> Json {
    let nodes: Vec<Json> = (0..b.n)
        .map(|i| {
            let k = match b.nk[i] {
                NodeKind::Post => "post",
                NodeKind::Camp => "camp",
                NodeKind::Hq => "hq",
            };
            Json::obj(vec![
                ("id", Json::num(i as f64)),
                ("x", Json::num(b.x[i] as f64)),
                ("y", Json::num(b.y[i] as f64)),
                ("k", Json::str(k)),
                ("home", Json::num(b.home[i] as f64)),
                ("row", Json::num(b.local_row(i as u32) as f64)),
            ])
        })
        .collect();
    let mut roads = Vec::new();
    let mut rails = Vec::new();
    for i in 0..b.n {
        for &j in &b.road[i] {
            if (i as u32) < j {
                roads.push(Json::Arr(vec![Json::num(i as f64), Json::num(j as f64)]));
            }
        }
        for &j in &b.rail[i] {
            if (i as u32) < j {
                rails.push(Json::Arr(vec![Json::num(i as f64), Json::num(j as f64)]));
            }
        }
    }
    Json::obj(vec![
        ("map", Json::str(b.kind.name())),
        ("n", Json::num(b.n as f64)),
        ("nodes", Json::Arr(nodes)),
        ("roads", Json::Arr(roads)),
        ("rails", Json::Arr(rails)),
        (
            "setup",
            Json::Arr(
                (0..4)
                    .map(|p| {
                        Json::Arr(b.setup[p].iter().map(|&n| Json::num(n as f64)).collect())
                    })
                    .collect(),
            ),
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_human_room() -> Room {
        let seats = [
            Seat::bot("bot0", "easy"),
            Seat::bot("bot1", "easy"),
            Seat::human("me"),
            Seat::bot("bot3", "easy"),
        ];
        let mut room = Room::new("test", "key", MapKind::Four, Visibility::Dark, seats);
        room.start().unwrap();
        room
    }

    fn force_human_turn(room: &mut Room, seat: u8) {
        room.game.as_mut().unwrap().turn = seat;
    }

    fn first_move(room: &Room) -> Mv {
        room.game.as_ref().unwrap().legal_moves()[0]
    }

    #[test]
    fn snapshots_track_every_ply() {
        let mut room = one_human_room();
        assert_eq!(room.snapshots.len(), 1);
        force_human_turn(&mut room, 2);
        let mv = first_move(&room);
        room.apply_with(2, mv.from, mv.to, Reported::Auto).unwrap();
        assert_eq!(room.snapshots.len(), 2);
        assert_eq!(room.snapshots[1].ply, 1);
        // A bot tick adds exactly one snapshot and one ply.
        room.last_tick = 0;
        room.tick_bots();
        assert_eq!(room.snapshots.len(), 3);
        assert_eq!(room.game.as_ref().unwrap().ply, 2);
    }

    #[test]
    fn replay_is_read_only_and_keeps_live_position() {
        let mut room = one_human_room();
        force_human_turn(&mut room, 2);
        let mv = first_move(&room);
        room.apply_with(2, mv.from, mv.to, Reported::Auto).unwrap();
        let live = room.game.as_ref().unwrap().ply;
        let past = room.state_at(Some(2), Some(0));
        assert_eq!(past.get("ply").and_then(|v| v.as_u32()), Some(0));
        assert_eq!(past.get("review").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(
            past.get("legal").and_then(|v| v.as_arr()).map(|v| v.len()),
            Some(0)
        );
        assert_eq!(room.game.as_ref().unwrap().ply, live);
    }

    #[test]
    fn undo_rewinds_to_before_the_human_move() {
        let mut room = one_human_room();
        force_human_turn(&mut room, 2);
        let mv = first_move(&room);
        room.apply_with(2, mv.from, mv.to, Reported::Auto).unwrap();
        assert!(room.can_undo());
        room.last_tick = 0;
        room.tick_bots();
        let before = room.snapshots.len();
        room.undo(2).unwrap();
        assert_eq!(room.game.as_ref().unwrap().ply, 0);
        assert_eq!(room.snapshots.len(), 1);
        assert!(room.snapshots.len() < before);
        assert!(!room.can_undo(), "the only human move was undone");
    }

    #[test]
    fn undo_is_refused_with_two_humans() {
        let seats = [
            Seat::human("a"),
            Seat::bot("bot1", "easy"),
            Seat::human("b"),
            Seat::bot("bot3", "easy"),
        ];
        let mut room = Room::new("test2", "key", MapKind::Four, Visibility::Dark, seats);
        room.start().unwrap();
        force_human_turn(&mut room, 0);
        let mv = first_move(&room);
        room.apply_with(0, mv.from, mv.to, Reported::Auto).unwrap();
        assert!(!room.can_undo());
        assert!(room.undo(0).is_err());
    }

    #[test]
    fn normal_rooms_only_have_human_moves_on_human_seats() {
        let room = one_human_room();
        assert!(room.is_human_seat(2));
        assert!(!room.is_human_seat(0));
        assert!(!room.is_human_seat(9));
    }
}
