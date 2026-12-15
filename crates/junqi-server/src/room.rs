//! One game room: seats, layouts, the live game and bot moves.

use std::sync::Arc;

use junqi_ai::belief::BeliefModel;
use junqi_ai::{Bot, GreedyBot, PimcBot, Weights, DEFAULT_BELIEF_GUARD};
use junqi_core::*;

/// Load the trained hidden-piece belief models if they are next to the server.
/// The four-player board gets its own model when present and otherwise falls
/// back to the shared one; without either file the bot uses the plain search.
fn with_belief(mut b: PimcBot) -> PimcBot {
    b.belief_guard = DEFAULT_BELIEF_GUARD;
    if let Ok(text) = std::fs::read_to_string("models/belief-default.txt") {
        if let Some(m) = BeliefModel::load(&text) {
            b.model = Some(Arc::new(m));
            b.belief_lr = 1.0;
        }
    }
    if let Ok(text) = std::fs::read_to_string("models/belief-four.txt") {
        if let Some(m) = BeliefModel::load(&text) {
            b.model_four = Some(Arc::new(m));
            b.belief_lr = 1.0;
        }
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
}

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

    fn bot_for(&self, seat: usize) -> Box<dyn Bot> {
        let seed = (self.version + 1) * 6364136223846793005 + seat as u64 * 1442695040888963407;
        let w = Weights::default();
        match self.seats[seat].profile.as_str() {
            "easy" => Box::new(GreedyBot::new(seed, w)),
            "hard" => Box::new(with_belief(PimcBot::new(seed, w, 2, 4))),
            // Depth 3 on both maps (4 samples on the four-player map) with
            // the trained belief model. On an M4 Pro this is about 16 ms/move
            // on the two-player map and 22 ms/move on the four-player map
            // with all cores; ~100 ms with two threads.
            "master" => {
                let mut b = PimcBot::new(seed, w, 3, 8);
                b.depth_four = 3;
                b.samples_four = 4;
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
        self.game = Some(g);
        self.version += 1;
        self.advance_bots(6);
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
        self.advance_bots(6);
        Ok(())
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
            if let Some(g) = self.game.as_mut() {
                g.apply(mv);
            }
            self.version += 1;
        }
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

    fn events(&self) -> Json {
        let g = match &self.game {
            Some(g) => g,
            None => return Json::Arr(vec![]),
        };
        let list: Vec<Json> = g
            .history
            .iter()
            .rev()
            .take(16)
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
        Json::Arr(list)
    }

    pub fn state(&self, viewer: Option<u8>) -> Json {
        let mut out = Vec::new();
        out.push(("room", Json::str(&self.id)));
        out.push(("map", Json::str(self.map.name())));
        out.push(("vis", Json::str(self.vis.name())));
        out.push(("version", Json::num(self.version as f64)));
        out.push(("bot_ms", Json::num(self.bot_ms as f64)));
        out.push(("report", Json::Bool(self.report)));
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
                        Json::Bool(match &self.game {
                            Some(g) => g.alive[p],
                            None => true,
                        }),
                    ),
                ])
            })
            .collect();
        out.push(("seats", Json::Arr(seats)));

        match &self.game {
            None => {
                out.push(("phase", Json::str("setup")));
                out.push(("turn", Json::Null));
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
                let v = viewer.unwrap_or(0);
                let mut nodes = Vec::new();
                for i in 0..g.b.n {
                    let c = g.visible(v, i);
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
                let legal: Vec<Json> = if g.status == Status::Playing {
                    g.legal_moves()
                        .into_iter()
                        .map(|m| Json::Arr(vec![Json::num(m.from as f64), Json::num(m.to as f64)]))
                        .collect()
                } else {
                    Vec::new()
                };
                out.push(("legal", Json::Arr(legal)));
                out.push(("events", self.events()));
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
