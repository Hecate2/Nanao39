//! Human game records extracted from the mobile app (CNVCS 四国军棋).
//!
//! The decrypted text format uses the app's own board indexing:
//! `node = y * 17 + x` on the 17x17 grid, with 129 valid points. The initial
//! 129 piece values are listed in ascending `node` order. Piece codes are
//! `block * 16 + app_type`, where `block` is the seat (0 north, 1 east,
//! 2 south, 3 west) and `app_type` is `1..=12`:
//!
//! | app type | piece | engine code |
//! |---|---|---|
//! | 1 | 司令 | 12 |
//! | 2 | 军长 | 11 |
//! | 3 | 师长 | 10 |
//! | 4 | 旅长 | 9 |
//! | 5 | 团长 | 8 |
//! | 6 | 营长 | 7 |
//! | 7 | 连长 | 6 |
//! | 8 | 排长 | 5 |
//! | 9 | 工兵 | 4 |
//! | 10 | 炸弹 | 3 |
//! | 11 | 地雷 | 2 |
//! | 12 | 军旗 | 1 |
//!
//! Each action line has ten integers. A normal move is
//! `from, to, attacker, defender_or_0, result_or_0, hint, s0, s1, s2, s3`.
//! `s0..s3` are status markers for blocks 0..3: a non-zero value eliminates
//! that block (its pieces are removed from the board) after the move. An
//! event line has the first five columns zero and carries the same markers
//! in columns 6..9. The `hint` column is not reliable for ownership.

use crate::board::{Board, MapKind, NodeKind};
use crate::piece::{code_count, EMPTY, FULL_SET, NUM_CODES};

pub const APP_HEADER: &[u8] = b"cnvcssg1";
/// The four-country app grid is 17x17 with 129 valid points.
pub const APP_SIDE: u32 = 17;
pub const APP_NODES: usize = 289;
pub const APP_LAYOUT_LEN: usize = 129;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HumanMove {
    pub from: u32,
    pub to: u32,
    /// App piece code (`block * 16 + app_type`), always 1..=60.
    pub attacker: u8,
    /// App piece code, or 0 when the destination was empty.
    pub defender: u8,
    /// Surviving piece code after the action, or 0 for a trade.
    pub result: u8,
    /// Per-block status markers (0 = unchanged, non-zero = eliminated).
    pub status: [u8; 4],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HumanAction {
    Move(HumanMove),
    Event([u8; 4]),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HumanRecord {
    /// 129 app codes in ascending app-node order.
    pub layout: Vec<u8>,
    pub actions: Vec<HumanAction>,
}

/// Result of validating and replaying one record.
#[derive(Clone, Debug)]
pub struct ReplaySummary {
    /// Initial pieces placed on the engine's local Board nodes, with engine
    /// piece codes (empty setup points omitted).
    pub layout: Vec<(u32, u8)>,
    pub moves: usize,
    pub attacks: usize,
    pub events: usize,
    pub eliminations: usize,
    pub final_pieces: usize,
}

pub fn app_node(b: &Board, local: u32) -> u32 {
    (b.y[local as usize] as u32) * APP_SIDE + b.x[local as usize] as u32
}

/// All valid app nodes paired with their engine-local node id, sorted by app
/// node. For `Board::Four` this is the exact ordering of the 129 layout
/// values in a record.
pub fn app_node_map(b: &Board) -> Result<Vec<(u32, u32)>, String> {
    if b.kind != MapKind::Four || b.n != APP_LAYOUT_LEN {
        return Err("human records require the four-country board".into());
    }
    let mut v: Vec<(u32, u32)> = (0..b.n as u32).map(|i| (app_node(b, i), i)).collect();
    v.sort_unstable_by_key(|&(node, _)| node);
    Ok(v)
}

pub fn app_type(code: u8) -> u8 {
    if code == 0 {
        0
    } else {
        (code - 1) % 16 + 1
    }
}

pub fn app_block(code: u8) -> u8 {
    if code == 0 {
        u8::MAX
    } else {
        (code - 1) / 16
    }
}

pub fn to_engine_code(code: u8) -> u8 {
    match app_type(code) {
        0 => EMPTY,
        t if t <= 12 => 13 - t,
        _ => 0,
    }
}

fn valid_app_code(code: u32, allow_zero: bool) -> Result<u8, String> {
    if code == 0 {
        if allow_zero {
            return Ok(0);
        }
        return Err("unexpected zero piece code".into());
    }
    if code > 60 {
        return Err(format!("piece code {} out of range", code));
    }
    let t = (code - 1) % 16 + 1;
    if t > 12 {
        return Err(format!("piece type {} out of range", t));
    }
    Ok(code as u8)
}

fn parse_numbers(line: &[u8]) -> Result<Vec<u32>, String> {
    let mut out = Vec::new();
    for part in line.split(|&c| c == b',') {
        let part = part.trim_ascii();
        if part.is_empty() {
            return Err("empty integer field".into());
        }
        let mut v: u32 = 0;
        for &c in part {
            if !c.is_ascii_digit() {
                return Err(format!("invalid integer field {:?}", part));
            }
            v = v
                .checked_mul(10)
                .and_then(|x| x.checked_add((c - b'0') as u32))
                .ok_or_else(|| "integer overflow".to_string())?;
        }
        out.push(v);
    }
    Ok(out)
}

impl HumanRecord {
    /// Parse a decrypted record. Only the ASCII numeric lines are interpreted;
    /// the metadata line may be GBK or UTF-8 because it is skipped.
    pub fn parse(bytes: &[u8]) -> Result<HumanRecord, String> {
        let mut lines: Vec<&[u8]> = bytes
            .split(|&c| c == b'\n')
            .map(|l| l.strip_suffix(b"\r").unwrap_or(l))
            .filter(|l| !l.is_empty())
            .collect();
        if lines.len() < 2 {
            return Err("record too short".into());
        }
        if lines[0] != APP_HEADER {
            return Err(format!("bad header {:?}", String::from_utf8_lossy(lines[0])));
        }
        if !lines[1].starts_with(b"(") {
            return Err("missing metadata line".into());
        }
        lines.drain(..2);
        let mut layout: Vec<u8> = Vec::with_capacity(APP_LAYOUT_LEN);
        let mut li = 0usize;
        while layout.len() < APP_LAYOUT_LEN {
            let line = *lines.get(li).ok_or("truncated layout")?;
            let vals = parse_numbers(line)?;
            if layout.len() + vals.len() > APP_LAYOUT_LEN {
                return Err("layout has more than 129 values".into());
            }
            for v in vals {
                layout.push(valid_app_code(v, true)?);
            }
            li += 1;
        }
        let mut actions = Vec::new();
        for line in &lines[li..] {
            let v = parse_numbers(line)?;
            if v.len() != 10 {
                return Err(format!("action line has {} columns, expected 10", v.len()));
            }
            let mut status = [0u8; 4];
            for i in 0..4 {
                let s = v[6 + i];
                if s > 4 {
                    return Err(format!("status marker {} out of range", s));
                }
                status[i] = s as u8;
            }
            if v[..5].iter().all(|&x| x == 0) {
                actions.push(HumanAction::Event(status));
            } else {
                let from = v[0];
                let to = v[1];
                if from as usize >= APP_NODES || to as usize >= APP_NODES {
                    return Err(format!("node out of range: {} -> {}", from, to));
                }
                let attacker = valid_app_code(v[2], false)?;
                let defender = valid_app_code(v[3], true)?;
                let result = valid_app_code(v[4], true)?;
                actions.push(HumanAction::Move(HumanMove {
                    from,
                    to,
                    attacker,
                    defender,
                    result,
                    status,
                }));
            }
        }
        Ok(HumanRecord { layout, actions })
    }

    /// Initial layout converted to engine nodes and piece codes.
    pub fn engine_layout(&self, b: &Board) -> Result<Vec<(u32, u8)>, String> {
        let map = app_node_map(b)?;
        let mut out = Vec::with_capacity(100);
        for (i, &code) in self.layout.iter().enumerate() {
            if code != 0 {
                out.push((map[i].1, to_engine_code(code)));
            }
        }
        Ok(out)
    }

    /// Replay the record with the app's recorded outcomes. Returns an error at
    /// the first board mismatch or malformed glyph.
    pub fn replay(&self, b: &Board) -> Result<ReplaySummary, String> {
        let map = app_node_map(b)?;
        let mut board = [0u8; APP_NODES];
        let mut counts = [[0u32; NUM_CODES]; 4];
        for (i, &code) in self.layout.iter().enumerate() {
            let (app, local) = map[i];
            board[app as usize] = code;
            let is_empty_node =
                b.nk[local as usize] == NodeKind::Camp || b.home[local as usize] < 0;
            if code == 0 {
                if !is_empty_node {
                    return Err(format!("empty layout value at setup node {}", app));
                }
            } else {
                if is_empty_node {
                    return Err(format!("piece placed at camp/centre node {}", app));
                }
                let blk = app_block(code) as usize;
                let ec = to_engine_code(code);
                if ec == 0 || ec as usize >= NUM_CODES {
                    return Err(format!("bad layout code {}", code));
                }
                counts[blk][ec as usize] += 1;
            }
        }
        // Every block must be a complete legal set.
        for blk in 0..4 {
            let mut full = [0u32; NUM_CODES];
            for &c in FULL_SET.iter() {
                full[c as usize] += 1;
            }
            for c in 1..NUM_CODES {
                if counts[blk][c] != full[c] {
                    return Err(format!(
                        "block {} has {} pieces of code {}, expected {}",
                        blk, counts[blk][c], c, full[c]
                    ));
                }
            }
        }

        let remove_block = |board: &mut [u8; APP_NODES], blk: u8| -> usize {
            let mut n = 0;
            for x in board.iter_mut() {
                if *x != 0 && app_block(*x) == blk {
                    *x = 0;
                    n += 1;
                }
            }
            n
        };

        let mut moves = 0usize;
        let mut attacks = 0usize;
        let mut events = 0usize;
        let mut eliminations = 0usize;
        let mut final_pieces = self.layout.iter().filter(|&&c| c != 0).count();
        for (idx, act) in self.actions.iter().enumerate() {
            match *act {
                HumanAction::Event(status) => {
                    events += 1;
                    for (blk, &s) in status.iter().enumerate() {
                        if s != 0 {
                            eliminations += 1;
                            let n = remove_block(&mut board, blk as u8);
                            final_pieces -= n;
                        }
                    }
                }
                HumanAction::Move(ref m) => {
                    moves += 1;
                    let cur = board[m.from as usize];
                    let tgt = board[m.to as usize];
                    if cur != m.attacker {
                        return Err(format!(
                            "action {}: source {} has {}, record says {}",
                            idx, m.from, cur, m.attacker
                        ));
                    }
                    if tgt != m.defender {
                        return Err(format!(
                            "action {}: target {} has {}, record says {}",
                            idx, m.to, tgt, m.defender
                        ));
                    }
                    if m.defender == 0 {
                        if m.result != m.attacker {
                            return Err(format!(
                                "action {}: plain move result {} != attacker {}",
                                idx, m.result, m.attacker
                            ));
                        }
                        board[m.from as usize] = 0;
                        board[m.to as usize] = m.attacker;
                    } else {
                        attacks += 1;
                        let flag_captured = app_type(m.defender) == 12;
                        let def_blk = app_block(m.defender);
                        match m.result {
                            r if r == m.attacker => {
                                board[m.from as usize] = 0;
                                board[m.to as usize] = r;
                            }
                            r if r == m.defender => {
                                board[m.from as usize] = 0;
                                final_pieces -= 1;
                            }
                            0 => {
                                board[m.from as usize] = 0;
                                board[m.to as usize] = 0;
                                final_pieces -= 2;
                            }
                            r => {
                                return Err(format!(
                                    "action {}: result {} matches neither attacker {} nor defender {}",
                                    idx, r, m.attacker, m.defender
                                ));
                            }
                        }
                        if flag_captured {
                            eliminations += 1;
                            let n = remove_block(&mut board, def_blk);
                            final_pieces -= n;
                        }
                    }
                    // A status marker eliminates its block after the move.
                    for (blk, &s) in m.status.iter().enumerate() {
                        if s != 0 {
                            eliminations += 1;
                            let n = remove_block(&mut board, blk as u8);
                            final_pieces -= n;
                        }
                    }
                }
            }
        }
        Ok(ReplaySummary {
            layout: self.engine_layout(b)?,
            moves,
            attacks,
            events,
            eliminations,
            final_pieces,
        })
    }
}

/// Check that a piece code's count table matches the rules (used by tests).
pub fn layout_counts_ok(record: &HumanRecord) -> bool {
    let mut counts = [[0u32; NUM_CODES]; 4];
    for &code in &record.layout {
        if code != 0 {
            let ec = to_engine_code(code);
            if ec == 0 || ec as usize >= NUM_CODES {
                return false;
            }
            counts[app_block(code) as usize][ec as usize] += 1;
        }
    }
    counts.iter().all(|row| {
        (1..NUM_CODES).all(|c| row[c] == code_count(c as u8) as u32)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn sample_dir() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/human/sggame")
    }

    #[test]
    fn parses_basic_record_and_maps_layout() {
        let b = Board::new(MapKind::Four);
        // Minimal synthetic record: 129 zeros except one flag at the north HQ,
        // with no actions. The replay validator rejects incomplete sets, so
        // use a full real record below for replay tests.
        let mut text = Vec::new();
        text.extend_from_slice(b"cnvcssg1\n(area:test)\n");
        for i in 0..APP_LAYOUT_LEN {
            text.extend_from_slice(if i % 20 == 0 { b"1" } else { b"0" });
            if i % 5 == 4 || i + 1 == APP_LAYOUT_LEN {
                text.push(b'\n');
            } else {
                text.push(b',');
            }
        }
        text.push(b'\n');
        let rec = HumanRecord::parse(&text).unwrap();
        assert_eq!(rec.layout.len(), APP_LAYOUT_LEN);
        assert!(rec.actions.is_empty());
        assert!(rec.replay(&b).is_err());
        let map = app_node_map(&b).unwrap();
        assert_eq!(map.len(), APP_LAYOUT_LEN);
        assert!(b.kind == MapKind::Four);
    }

    #[test]
    fn rejects_bad_headers_and_columns() {
        assert!(HumanRecord::parse(b"cnvcssg1").is_err());
        assert!(HumanRecord::parse(b"bad\n(x:1)\n").is_err());
        let mut text = Vec::from(&b"cnvcssg1\n(x:1)\n"[..]);
        for i in 0..APP_LAYOUT_LEN {
            if i > 0 {
                text.push(b',');
            }
            text.push(b'0');
        }
        text.extend_from_slice(b"\n1,2,3\n");
        assert!(HumanRecord::parse(&text).is_err());
    }

    #[test]
    fn replay_all_shipped_records() {
        let dir = sample_dir();
        if !dir.exists() {
            // The corpus is kept locally and ignored by git; skip when absent.
            return;
        }
        let mut files = 0usize;
        let mut with_moves = 0usize;
        let mut total_moves = 0usize;
        let mut total_attacks = 0usize;
        let mut total_events = 0usize;
        let b = Board::new(MapKind::Four);
        let mut entries: Vec<_> = std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("read {}: {}", dir.display(), e))
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("txt"))
            .collect();
        entries.sort();
        for path in entries {
            let bytes = std::fs::read(&path).unwrap();
            let rec = HumanRecord::parse(&bytes)
                .unwrap_or_else(|e| panic!("parse {}: {}", path.display(), e));
            let sum = rec
                .replay(&b)
                .unwrap_or_else(|e| panic!("replay {}: {}", path.display(), e));
            files += 1;
            if sum.moves > 0 {
                with_moves += 1;
            }
            total_moves += sum.moves;
            total_attacks += sum.attacks;
            total_events += sum.events;
            assert_eq!(rec.layout.len(), APP_LAYOUT_LEN);
            assert_eq!(sum.layout.len() + rec.layout.iter().filter(|&&c| c == 0).count(), APP_LAYOUT_LEN);
        }
        if files == 1000 {
            assert_eq!(with_moves, 997);
            assert_eq!(total_moves, 156661);
            assert_eq!(total_attacks, 38928);
            assert_eq!(total_events, 1957);
        }
    }

    #[test]
    fn engine_layout_matches_game_pieces() {
        let dir = sample_dir().join("20260301201939.txt");
        let bytes = std::fs::read(&dir).unwrap();
        let rec = HumanRecord::parse(&bytes).unwrap();
        let b = Arc::new(Board::new(MapKind::Four));
        let layout = rec.engine_layout(&b).unwrap();
        assert_eq!(layout.len(), 100);
        let mut g = crate::Game::new(b, crate::Visibility::Dark);
        for &(node, code) in &layout {
            let p = 0; // replaced below by replay? just check force_place accepted
            g.force_place(p, node, code);
        }
        // Counts by piece type across all 4 seats must equal four full sets.
        let mut n = [0u32; NUM_CODES];
        for &(_, c) in &layout {
            n[c as usize] += 1;
        }
        for c in 1..NUM_CODES {
            assert_eq!(n[c], 4 * code_count(c as u8) as u32);
        }
    }
}

/// Engine-side replay of a human record, used before extracting samples.
///
/// `before` is called for every move with the current game state, the actor
/// seat (block) and the engine-local move, before the move is applied. This
/// keeps memory flat while allowing feature collectors to inspect each
/// decision exactly as the engine sees it.
impl HumanRecord {
    pub fn drive_game<F>(
        &self,
        g: &mut crate::Game,
        mut before: F,
    ) -> Result<(), String>
    where
        F: FnMut(&crate::Game, u8, crate::Mv),
    {
        use crate::game::Mv;
        let map = app_node_map(&g.b)?;
        let mut app_to_local = [u32::MAX; APP_NODES];
        for (i, &(app, local)) in map.iter().enumerate() {
            app_to_local[app as usize] = local;
            let code = self.layout[i];
            if code != 0 {
                let blk = app_block(code);
                g.force_place(blk, local, to_engine_code(code));
            }
        }
        for (idx, act) in self.actions.iter().enumerate() {
            match *act {
                HumanAction::Event(status) => {
                    for (blk, &s) in status.iter().enumerate() {
                        if s != 0 {
                            g.eliminate(blk as u8);
                        }
                    }
                }
                HumanAction::Move(ref m) => {
                    let from = app_to_local[m.from as usize];
                    let to = app_to_local[m.to as usize];
                    if from == u32::MAX || to == u32::MAX {
                        return Err(format!("action {}: invalid app node", idx));
                    }
                    let seat = app_block(m.attacker);
                    let mv = Mv::new(from, to);
                    g.turn = seat;
                    if !g.is_legal(mv) {
                        return Err(format!(
                            "action {}: engine rejects move {} -> {} by seat {}",
                            idx, m.from, m.to, seat
                        ));
                    }
                    before(g, seat, mv);
                    use crate::game::Reported;
                    let def_flag = m.defender != 0 && app_type(m.defender) == 12;
                    let rep = if m.defender == 0 {
                        Reported::Auto
                    } else if m.result == m.attacker {
                        if def_flag { Reported::Flag } else { Reported::Win }
                    } else if m.result == m.defender {
                        Reported::Lose
                    } else {
                        Reported::Both
                    };
                    g.apply_reported(mv, rep)
                        .map_err(|e| format!("action {}: {}", idx, e))?;
                    if def_flag && rep == Reported::Both {
                        g.eliminate(app_block(m.defender));
                    }
                    for (blk, &s) in m.status.iter().enumerate() {
                        if s != 0 {
                            g.eliminate(blk as u8);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod game_replay_tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn engine_accepts_all_human_moves() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/human/sggame");
        if !dir.exists() {
            return;
        }
        let b = Arc::new(Board::new(MapKind::Four));
        let mut entries: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("txt")).collect();
        entries.sort();
        let mut games = 0usize;
        let mut moves = 0usize;
        let mut errs = 0usize;
        for path in entries {
            let rec = HumanRecord::parse(&std::fs::read(&path).unwrap()).unwrap();
            let mut g = crate::Game::with_seats(b.clone(), crate::Visibility::Dark, [true; 4]);
            let r = rec.drive_game(&mut g, |_, _, _| { moves += 1; });
            if let Err(e) = r {
                errs += 1;
                if errs <= 10 {
                    println!("{}: {}", path.display(), e);
                }
            } else {
                games += 1;
            }
        }
        println!("engine games ok={} moves={} errs={}", games, moves, errs);
        assert_eq!(errs, 0);
    }
}
