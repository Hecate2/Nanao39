//! Small HTTP server: web UI, rooms and human/AI games.

mod room;

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use junqi_core::json::Json;
use junqi_core::*;
use room::*;

type Rooms = Arc<Mutex<HashMap<String, Room>>>;

fn main() {
    // Cap a single AI decision at 4 threads: on M4 Pro the canonical 16-sample
    // four-player decision was fastest at 4 threads (265 ms vs 420 ms at 14
    // threads, measured with the CLI `speed` command). More rooms can still
    // run concurrently without sharing the same process-level contention.
    // JUNQI_THREADS overrides the cap for benchmarking or dedicated hosts.
    let threads = std::env::var("JUNQI_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| junqi_ai::progress::cores().min(4));
    junqi_ai::set_default_threads(threads);
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut host = "127.0.0.1".to_string();
    let mut port = 8420u16;
    let mut web = "web".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => {
                host = args.get(i + 1).cloned().unwrap_or(host);
                i += 2;
            }
            "--port" => {
                port = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(port);
                i += 2;
            }
            "--web" => {
                web = args.get(i + 1).cloned().unwrap_or(web);
                i += 2;
            }
            _ => i += 1,
        }
    }
    let rooms: Rooms = Arc::new(Mutex::new(HashMap::new()));
    let addr = format!("{}:{}", host, port);
    let listener = match TcpListener::bind(&addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("cannot listen on {}: {}", addr, e);
            std::process::exit(1);
        }
    };
    println!("junqi server on http://{} (web dir: {})", addr, web);
    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                let rooms = rooms.clone();
                let web = web.clone();
                std::thread::spawn(move || handle(s, &rooms, &web));
            }
            Err(e) => eprintln!("accept: {}", e),
        }
    }
}

fn read_request(s: &mut TcpStream) -> Option<(String, String, String)> {
    s.set_read_timeout(Some(Duration::from_secs(15))).ok()?;
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    loop {
        let n = s.read(&mut tmp).ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find(&buf, b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..pos]).to_string();
            let mut lines = head.lines();
            let first = lines.next()?;
            let mut parts = first.split_whitespace();
            let method = parts.next()?.to_string();
            let path = parts.next()?.to_string();
            let mut clen = 0usize;
            for line in lines {
                let lower = line.to_ascii_lowercase();
                if let Some(v) = lower.strip_prefix("content-length:") {
                    clen = v.trim().parse().unwrap_or(0);
                }
            }
            let body_start = pos + 4;
            while buf.len() < body_start + clen {
                let n = s.read(&mut tmp).ok()?;
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
            }
            let body = String::from_utf8_lossy(&buf[body_start..buf.len().min(body_start + clen)])
                .to_string();
            return Some((method, path, body));
        }
        if buf.len() > 1_000_000 {
            return None;
        }
    }
    None
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn respond(s: &mut TcpStream, status: &str, ctype: &str, body: &[u8]) {
    let head = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        status,
        ctype,
        body.len()
    );
    let _ = s.write_all(head.as_bytes());
    let _ = s.write_all(body);
    let _ = s.flush();
}

fn json_resp(s: &mut TcpStream, j: &Json) {
    respond(s, "200 OK", "application/json; charset=utf-8", j.to_string().as_bytes());
}

fn fail(s: &mut TcpStream, code: &str, msg: &str) {
    let j = Json::obj(vec![("error", Json::str(msg))]);
    respond(s, code, "application/json; charset=utf-8", j.to_string().as_bytes());
}

fn handle(mut s: TcpStream, rooms: &Rooms, web: &str) {
    let req = match read_request(&mut s) {
        Some(r) => r,
        None => {
            fail(&mut s, "400 Bad Request", "bad request");
            return;
        }
    };
    let (method, target, body) = req;
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target.clone(), String::new()),
    };
    let q = |k: &str| -> Option<String> {
        for pair in query.split('&') {
            let mut it = pair.splitn(2, '=');
            if it.next() == Some(k) {
                return it.next().map(|v| percent_decode(v));
            }
        }
        None
    };
    let body_j = if body.is_empty() {
        Json::Null
    } else {
        Json::parse(&body).unwrap_or(Json::Null)
    };
    let f = |k: &str| -> Option<String> {
        body_j
            .get(k)
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| q(k))
    };
    let n = |k: &str| -> Option<u32> {
        body_j
            .get(k)
            .and_then(|v| v.as_u32())
            .or_else(|| q(k).and_then(|v| v.parse().ok()))
    };

    match (method.as_str(), path.as_str()) {
        ("GET", "/api/board") => {
            let map = MapKind::parse(&q("map").unwrap_or_else(|| "four".into()))
                .unwrap_or(MapKind::Four);
            json_resp(&mut s, board_cached(map));
        }
        ("GET", "/api/rooms") => {
            let list: Vec<Json> = rooms
                .lock()
                .unwrap()
                .values()
                .filter(|r| r.created + 6 * 3600 * 1000 > now_ms())
                .map(|r| r.summary())
                .collect();
            json_resp(&mut s, &Json::Arr(list));
        }
        ("POST", "/api/rooms") => {
            let map = MapKind::parse(&f("map").unwrap_or_else(|| "four".into()))
                .unwrap_or(MapKind::Four);
            let vis = Visibility::parse(&f("vis").unwrap_or_else(|| "dark".into()))
                .unwrap_or(Visibility::Dark);
            let specs: Vec<String> = body_j
                .get("seats")
                .and_then(|v| v.as_arr())
                .map(|a| {
                    a.iter()
                        .map(|v| v.as_str().unwrap_or("").to_string())
                        .collect()
                })
                .unwrap_or_default();
            let mut seats = [
                Seat::human("你"),
                Seat::open(),
                Seat::open(),
                Seat::open(),
            ];
            if map == MapKind::Two {
                seats = [
                    Seat::human("你"),
                    Seat::open(),
                    Seat::bot("电脑", "normal"),
                    Seat::open(),
                ];
            }
            // Apply requested seats.
            for (p, spec) in specs.iter().enumerate() {
                if p >= 4 {
                    break;
                }
                let (kind, profile) = match spec.split_once(':') {
                    Some((k, pf)) => (k, pf),
                    None => (spec.as_str(), "normal"),
                };
                if !boards_exist(map)[p] {
                    continue;
                }
                seats[p] = match SeatKind::parse(kind) {
                    Some(SeatKind::Human) => Seat::human(&format!("玩家{}", p + 1)),
                    Some(SeatKind::Bot) => Seat::bot(&format!("电脑{}", p + 1), profile),
                    _ => Seat::open(),
                };
            }
            if let Some(names) = body_j.get("names").and_then(|v| v.as_arr()) {
                for (p, v) in names.iter().enumerate() {
                    if p < 4 {
                        if let Some(s) = v.as_str() {
                            seats[p].name = s.to_string();
                        }
                    }
                }
            }
            let id = random_token(4);
            let key = random_token(8);
            let mut room = Room::new(&id, &key, map, vis, seats);
            let quick = body_j
                .get("quick")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if quick {
                for p in 0..4 {
                    if room.board.camp_exists[p] && room.seats[p].kind == SeatKind::Open {
                        room.seats[p] = Seat::bot(&format!("电脑{}", p + 1), "normal");
                    }
                }
                if let Err(e) = room.start() {
                    fail(&mut s, "400 Bad Request", &e);
                    return;
                }
            }
            // The client always polls again with its real seat, but this first
            // response should not leak a bot's hand. Prefer the first human
            // seat; a pure bot room (spectator mode) returns public info only.
            let viewer = (0..4).find(|&p| {
                room.board.camp_exists[p] && room.seats[p].kind == SeatKind::Human
            });
            let state = room.state(viewer.map(|p| p as u8));
            let out = Json::obj(vec![
                ("room", Json::str(&id)),
                ("key", Json::str(&key)),
                ("state", state),
            ]);
            {
                let mut global = rooms.lock().unwrap();
                let now = now_ms();
                global.retain(|_, r| r.created + 6 * 3600 * 1000 > now);
                global.insert(id.clone(), room);
            }
            json_resp(&mut s, &out);
        }
        ("GET", "/api/state") => {
            let rid = match q("room") {
                Some(r) => r,
                None => return fail(&mut s, "400 Bad Request", "missing room"),
            };
            let mut global = rooms.lock().unwrap();
            let room = match global.get_mut(&rid) {
                Some(r) => r,
                None => return fail(&mut s, "404 Not Found", "no such room"),
            };
            // Live polls advance one bot move at a time, so the browser can
            // animate it. Replay requests (`ply`) are read-only and must not
            // change the position.
            let ply = q("ply").and_then(|v| v.parse::<u32>().ok());
            if ply.is_none() {
                room.tick_bots();
            }
            let seat = q("seat").and_then(|v| v.parse::<u8>().ok());
            json_resp(&mut s, &room.state_at(seat, ply));
        }
        ("POST", "/api/join") => {
            let rid = f("room").unwrap_or_default();
            let seat = n("seat").unwrap_or(0) as usize;
            let mut global = rooms.lock().unwrap();
            let room = match global.get_mut(&rid) {
                Some(r) => r,
                None => return fail(&mut s, "404 Not Found", "no such room"),
            };
            if let Some(k) = f("key") {
                if k != room.key {
                    return fail(&mut s, "403 Forbidden", "bad key");
                }
            }
            let viewer = if room.report {
                Some(seat as u8)
            } else {
                match room.claim_seat(seat) {
                    Ok(()) => Some(seat as u8),
                    Err(e) => return fail(&mut s, "400 Bad Request", &e),
                }
            };
            json_resp(&mut s, &room.state(viewer));
        }
        ("POST", "/api/observe") => {
            let map = MapKind::parse(&f("map").unwrap_or_else(|| "four".into()))
                .unwrap_or(MapKind::Four);
            let vis = Visibility::parse(&f("vis").unwrap_or_else(|| "dark".into()))
                .unwrap_or(Visibility::Dark);
            let id = random_token(4);
            let key = random_token(8);
            let seats = [
                Seat::human("我"),
                Seat::human("东"),
                Seat::human("南"),
                Seat::human("西"),
            ];
            let room = Room::observed(&id, &key, map, vis, seats);
            let state = room.state(Some(0));
            let out = Json::obj(vec![
                ("room", Json::str(&id)),
                ("key", Json::str(&key)),
                ("state", state),
            ]);
            {
                let mut global = rooms.lock().unwrap();
                let now = now_ms();
                global.retain(|_, r| r.created + 6 * 3600 * 1000 > now);
                global.insert(id.clone(), room);
            }
            json_resp(&mut s, &out);
        }
        ("POST", "/api/quickstart") | ("POST", "/api/start") => {
            let rid = f("room").unwrap_or_default();
            let mut global = rooms.lock().unwrap();
            let room = match global.get_mut(&rid) {
                Some(r) => r,
                None => return fail(&mut s, "404 Not Found", "no such room"),
            };
            if let Some(k) = f("key") {
                if k != room.key {
                    return fail(&mut s, "403 Forbidden", "bad key");
                }
            }
            if path == "/api/quickstart" {
                for p in 0..4 {
                    if room.board.camp_exists[p] && room.seats[p].kind == SeatKind::Open {
                        room.seats[p] = Seat::bot(&format!("电脑{}", p + 1), "normal");
                    }
                }
            }
            let viewer = n("seat")
                .map(|v| v as u8)
                .or_else(|| {
                    (0..4)
                        .find(|&p| {
                            room.board.camp_exists[p]
                                && room.seats[p].kind == SeatKind::Human
                        })
                        .map(|p| p as u8)
                });
            match room.start() {
                Ok(()) => json_resp(&mut s, &room.state(viewer)),
                Err(e) => fail(&mut s, "400 Bad Request", &e),
            }
        }
        ("POST", "/api/layout") => {
            let rid = f("room").unwrap_or_default();
            let seat = n("seat").unwrap_or(0) as usize;
            let mut global = rooms.lock().unwrap();
            let room = match global.get_mut(&rid) {
                Some(r) => r,
                None => return fail(&mut s, "404 Not Found", "no such room"),
            };
            if let Some(k) = f("key") {
                if k != room.key {
                    return fail(&mut s, "403 Forbidden", "bad key");
                }
            }
            if !room.report && !room.is_human_seat(seat as u8) {
                return fail(&mut s, "403 Forbidden", "not a human seat");
            }
            let mut layout = Vec::new();
            if let Some(arr) = body_j.get("layout").and_then(|v| v.as_arr()) {
                for item in arr {
                    if let Some(pair) = item.as_arr() {
                        if pair.len() == 2 {
                            if let (Some(a), Some(b)) = (pair[0].as_u32(), pair[1].as_u32()) {
                                layout.push((a, b as u8));
                            }
                        }
                    }
                }
            }
            if layout.is_empty() && seat < 4 {
                let mut rng = Rng::new(now_ms() | 1);
                layout = junqi_core::defensive_layout(&room.board, seat as u8, &mut rng);
            }
            let res = if room.report {
                room.set_own_layout(seat, &layout)
            } else {
                room.set_layout(seat, layout)
            };
            match res {
                Ok(()) => json_resp(&mut s, &room.state(Some(seat as u8))),
                Err(e) => fail(&mut s, "400 Bad Request", &e),
            }
        }
        ("POST", "/api/move") => {
            let rid = f("room").unwrap_or_default();
            let seat = n("seat").unwrap_or(0) as u8;
            let from = n("from").unwrap_or(0);
            let to = n("to").unwrap_or(0);
            let mut global = rooms.lock().unwrap();
            let room = match global.get_mut(&rid) {
                Some(r) => r,
                None => return fail(&mut s, "404 Not Found", "no such room"),
            };
            if let Some(k) = f("key") {
                if k != room.key {
                    return fail(&mut s, "403 Forbidden", "bad key");
                }
            }
            if !room.report && !room.is_human_seat(seat) {
                return fail(&mut s, "403 Forbidden", "not a human seat");
            }
            let rep = Reported::parse(&f("result").unwrap_or_default()).unwrap_or(Reported::Auto);
            let viewer = if room.report {
                room.report_seat as u8
            } else {
                seat
            };
            match room.apply_with(seat, from, to, rep) {
                Ok(()) => json_resp(&mut s, &room.state(Some(viewer))),
                Err(e) => fail(&mut s, "400 Bad Request", &e),
            }
        }
        ("POST", "/api/undo") => {
            let rid = f("room").unwrap_or_default();
            let seat = n("seat").unwrap_or(0) as u8;
            let mut global = rooms.lock().unwrap();
            let room = match global.get_mut(&rid) {
                Some(r) => r,
                None => return fail(&mut s, "404 Not Found", "no such room"),
            };
            if let Some(k) = f("key") {
                if k != room.key {
                    return fail(&mut s, "403 Forbidden", "bad key");
                }
            }
            match room.undo(seat) {
                Ok(()) => json_resp(&mut s, &room.state(Some(seat))),
                Err(e) => fail(&mut s, "400 Bad Request", &e),
            }
        }
        ("POST", "/api/advice") => {
            let rid = f("room").unwrap_or_default();
            let seat = n("seat").unwrap_or(0) as u8;
            let global = rooms.lock().unwrap();
            let room = match global.get(&rid) {
                Some(r) => r,
                None => return fail(&mut s, "404 Not Found", "no such room"),
            };
            match room.advice(seat) {
                Ok((mv, score, ms, ex)) => {
                    let reasons: Vec<Json> =
                        ex.lines().into_iter().map(|l| Json::str(&l)).collect();
                    let counts = |v: &Vec<(u8, u32)>| -> Json {
                        Json::Arr(
                            v.iter()
                                .map(|&(c, k)| {
                                    Json::obj(vec![
                                        ("c", Json::num(c as f64)),
                                        ("n", Json::num(k as f64)),
                                    ])
                                })
                                .collect(),
                        )
                    };
                    json_resp(
                        &mut s,
                        &Json::obj(vec![
                            ("from", Json::num(mv.from as f64)),
                            ("to", Json::num(mv.to as f64)),
                            ("score", Json::num(score as f64)),
                            ("ms", Json::num(ms as f64)),
                            ("reasons", Json::Arr(reasons)),
                            ("facts", Json::obj(vec![
                                ("samples", Json::num(ex.samples as f64)),
                                ("captures", counts(&ex.captures)),
                                ("losses", counts(&ex.losses)),
                                ("quiet", Json::num(ex.quiet as f64)),
                                ("wins", Json::num(ex.wins as f64)),
                                ("target_rank_floor", Json::num(ex.target_rank_floor as f64)),
                            ])),
                        ]),
                    )
                }
                Err(e) => fail(&mut s, "400 Bad Request", &e),
            }
        }
        ("GET", p) => serve_static(&mut s, web, p),
        _ => fail(&mut s, "404 Not Found", "unknown path"),
    }
}

fn boards_exist(map: MapKind) -> [bool; 4] {
    match map {
        MapKind::Four => [true; 4],
        MapKind::Two => [true, false, true, false],
    }
}

fn board_cached(map: MapKind) -> &'static Json {
    static FOUR: OnceLock<Json> = OnceLock::new();
    static TWO: OnceLock<Json> = OnceLock::new();
    match map {
        MapKind::Four => FOUR.get_or_init(|| board_json(&Board::new(MapKind::Four))),
        MapKind::Two => TWO.get_or_init(|| board_json(&Board::new(MapKind::Two))),
    }
}

fn serve_static(s: &mut TcpStream, web: &str, path: &str) {
    let mut name = path.trim_start_matches('/').to_string();
    if name.is_empty() {
        name = "index.html".into();
    }
    if name.contains("..") || name.contains('\\') {
        return fail(s, "400 Bad Request", "bad path");
    }
    let full = format!("{}/{}", web, name);
    match std::fs::read(&full) {
        Ok(bytes) => {
            let ctype = if name.ends_with(".html") {
                "text/html; charset=utf-8"
            } else if name.ends_with(".js") {
                "text/javascript; charset=utf-8"
            } else if name.ends_with(".css") {
                "text/css; charset=utf-8"
            } else if name.ends_with(".svg") {
                "image/svg+xml"
            } else if name.ends_with(".json") {
                "application/json"
            } else {
                "application/octet-stream"
            };
            respond(s, "200 OK", ctype, &bytes);
        }
        Err(_) => fail(s, "404 Not Found", "not found"),
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn random_token(n: usize) -> String {
    let mut rng = Rng::new(now_ms() ^ (std::process::id() as u64) << 17);
    let mut s = String::new();
    for _ in 0..n {
        let v = rng.below(36) as u8;
        s.push(if v < 10 {
            (b'0' + v) as char
        } else {
            (b'a' + v - 10) as char
        });
        rng.next_u64();
    }
    s
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            let h = std::str::from_utf8(&b[i + 1..i + 3]).ok();
            if let Some(v) = h.and_then(|h| u8::from_str_radix(h, 16).ok()) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        if b[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(b[i]);
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}
