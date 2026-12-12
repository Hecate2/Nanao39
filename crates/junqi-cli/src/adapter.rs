//! JSON line adapter: any external program can drive the engine over
//! stdin/stdout. One request per line, one reply per line.
//!
//! Requests use `{"id":<any>,"cmd":"..."}`. Replies echo `id` and add `ok`.
//! See docs/ADAPTER.md for the full list.

use std::io::{self, BufRead, Write};
use std::sync::Arc;

use junqi_ai::{Bot, GreedyBot, MctsBot, PimcBot, RandomBot, Weights};
use junqi_core::json::Json;
use junqi_core::*;

pub fn run() {
    let mut game: Option<Game> = None;
    let stdin = io::stdin();
    let mut out = io::stdout();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        if line.trim().is_empty() {
            continue;
        }
        let req = Json::parse(&line).unwrap_or(Json::Null);
        let id = req.get("id").cloned().unwrap_or(Json::Null);
        let cmd = req.get("cmd").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if cmd == "quit" {
            let _ = writeln!(
                out,
                "{}",
                Json::obj(vec![("id", id), ("ok", Json::Bool(true))]).to_string()
            );
            let _ = out.flush();
            break;
        }
        let reply = match handle(&cmd, &req, &mut game) {
            Ok(v) => Json::obj(vec![("id", id), ("ok", Json::Bool(true)), ("data", v)]),
            Err(e) => Json::obj(vec![
                ("id", id),
                ("ok", Json::Bool(false)),
                ("error", Json::str(e)),
            ]),
        };
        if writeln!(out, "{}", reply.to_string()).is_err() {
            break;
        }
        let _ = out.flush();
    }
}

fn handle(cmd: &str, req: &Json, game: &mut Option<Game>) -> Result<Json, String> {
    match cmd {
        "new" => {
            let map =
                MapKind::parse(req.get("map").and_then(|v| v.as_str()).unwrap_or("four"))
                    .unwrap_or(MapKind::Four);
            let vis = Visibility::parse(req.get("vis").and_then(|v| v.as_str()).unwrap_or("dark"))
                .unwrap_or(Visibility::Dark);
            let seats: [bool; 4] = match req.get("seats").and_then(|v| v.as_arr()) {
                Some(a) => {
                    let mut s = [false; 4];
                    for (i, v) in a.iter().enumerate().take(4) {
                        s[i] = v.as_bool().unwrap_or(false);
                    }
                    s
                }
                None => {
                    if map == MapKind::Four {
                        [true; 4]
                    } else {
                        [true, false, true, false]
                    }
                }
            };
            let board = Arc::new(Board::new(map));
            let n = board.n;
            *game = Some(Game::with_seats(board, vis, seats));
            Ok(Json::obj(vec![
                ("map", Json::str(map.name())),
                ("vis", Json::str(vis.name())),
                ("n", Json::num(n as f64)),
            ]))
        }
        "gen_layout" => {
            let g = need(game)?;
            let seat = int(req, "seat", 0) as u8;
            let style = int(req, "style", 1) as u8;
            let mut rng = Rng::new(int(req, "seed", 7) as u64);
            let l = junqi_core::heuristic_layout(&g.b, seat, &mut rng, style);
            Ok(layout_json(&l))
        }
        "set_layout" => {
            let g = need_mut(game)?;
            let seat = int(req, "seat", 0) as u8;
            let mut n = 0;
            if let Some(arr) = req.get("layout").and_then(|v| v.as_arr()) {
                for item in arr {
                    if let Some(pair) = item.as_arr() {
                        if pair.len() == 2 {
                            if let (Some(a), Some(b)) = (pair[0].as_u32(), pair[1].as_u32()) {
                                g.force_place(seat, a, b as u8);
                                n += 1;
                            }
                        }
                    }
                }
            }
            Ok(Json::obj(vec![("placed", Json::num(n as f64))]))
        }
        "legal" => {
            let g = need(game)?;
            let seat = int(req, "seat", g.turn as i64) as u8;
            Ok(Json::Arr(
                g.moves_for(seat)
                    .into_iter()
                    .map(|m| Json::Arr(vec![Json::num(m.from as f64), Json::num(m.to as f64)]))
                    .collect(),
            ))
        }
        "move" => {
            let g = need_mut(game)?;
            let seat = int(req, "seat", g.turn as i64) as u8;
            let from = int(req, "from", 0) as u32;
            let to = int(req, "to", 0) as u32;
            if g.turn != seat {
                return Err(format!("not the turn of seat {}", seat));
            }
            if !g.is_legal(Mv::new(from, to)) {
                return Err("illegal move".to_string());
            }
            let h = g.apply(Mv::new(from, to));
            Ok(Json::obj(vec![
                ("result", Json::str(fight_name(h.fight))),
                ("state", g.view_json(seat)),
            ]))
        }
        "genmove" | "advice" => {
            let g = need(game)?;
            let seat = int(req, "seat", g.turn as i64) as u8;
            let kind = req.get("bot").and_then(|v| v.as_str()).unwrap_or("pimc2");
            let t0 = std::time::Instant::now();
            let mut bot = make_bot(kind, int(req, "seed", 5) as u64);
            match bot.choose(g, seat) {
                Some(mv) => {
                    let ms = t0.elapsed().as_millis() as u64;
                    let mut rng = Rng::new(int(req, "seed", 5) as u64 | 1);
                    let ex = junqi_ai::explain(g, seat, mv, &Weights::default(), 6, &mut rng);
                    let reasons: Vec<Json> =
                        ex.lines().into_iter().map(|l| Json::str(&l)).collect();
                    Ok(Json::obj(vec![
                        ("from", Json::num(mv.from as f64)),
                        ("to", Json::num(mv.to as f64)),
                        ("ms", Json::num(ms as f64)),
                        ("reasons", Json::Arr(reasons)),
                    ]))
                }
                None => Err("no legal move".to_string()),
            }
        }
        "state" => {
            let g = need(game)?;
            let viewer = int(req, "viewer", 0) as u8;
            Ok(g.view_json(viewer))
        }
        "eval" => {
            let g = need(game)?;
            let team = int(req, "team", 0) as u8;
            Ok(Json::obj(vec![(
                "score",
                Json::num(junqi_ai::eval(g, team, &Weights::default()) as f64),
            )]))
        }
        other => Err(format!("unknown command {}", other)),
    }
}

fn need(g: &Option<Game>) -> Result<&Game, String> {
    g.as_ref().ok_or_else(|| "send new first".to_string())
}

fn need_mut(g: &mut Option<Game>) -> Result<&mut Game, String> {
    g.as_mut().ok_or_else(|| "send new first".to_string())
}

fn int(req: &Json, key: &str, default: i64) -> i64 {
    req.get(key)
        .and_then(|v| v.as_f64())
        .map(|v| v as i64)
        .unwrap_or(default)
}

fn layout_json(l: &[(u32, u8)]) -> Json {
    Json::Arr(
        l.iter()
            .map(|&(n, c)| Json::Arr(vec![Json::num(n as f64), Json::num(c as f64)]))
            .collect(),
    )
}

fn fight_name(f: Fight) -> &'static str {
    match f {
        Fight::Moved => "move",
        Fight::AttackerWins => "win",
        Fight::DefenderWins => "lose",
        Fight::BothDie => "both",
        Fight::FlagTaken => "flag",
    }
}

fn make_bot(kind: &str, seed: u64) -> Box<dyn Bot> {
    let w = Weights::default();
    match kind {
        "random" => Box::new(RandomBot::new(seed)),
        "greedy" => Box::new(GreedyBot::new(seed, w)),
        "mcts" => Box::new(MctsBot::new(seed, 200, w)),
        "pimc1" => Box::new(PimcBot::new(seed, w, 1, 4)),
        "pimc3" => Box::new(PimcBot::new(seed, w, 3, 4)),
        _ => Box::new(PimcBot::new(seed, w, 2, 4)),
    }
}
