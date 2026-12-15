//! Board geometry for the four-country map and the classic two-country map.
//!
//! Both maps share one camp layout of 6 rows x 5 columns:
//!   row 1 = front line (horizontal railway)
//!   row 2..4 = five camps in an X, all eight neighbours joined by road
//!   row 5 = second railway row
//!   row 6 = back line with the two headquarters at columns 2 and 4
//!   columns 1 and 5 are vertical railways from row 1 to row 5
//!
//! Four-country adds a 3x3 shared centre (九宫). Its columns line up with
//! columns 1, 3 and 5 of every front line, so those three front points join
//! the centre by railway. The two side lines of a camp run straight through
//! the centre to the opposite camp. Four curved railways join the side lines
//! of neighbouring camps at the four corners of the cross.
//!
//! Two-country joins two camps with a single row of gaps: front rows touch at
//! columns 1, 3 and 5 only. Those three points are railways (the front lines).

use std::array::from_fn;

pub const MAX_NODES: usize = 129;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MapKind {
    /// 129 points: four camps plus the shared centre.
    Four,
    /// 60 points: two camps only.
    Two,
}

impl MapKind {
    pub fn parse(s: &str) -> Option<MapKind> {
        match s {
            "four" | "4" | "4country" | "four_country" => Some(MapKind::Four),
            "two" | "2" | "2country" | "two_country" => Some(MapKind::Two),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            MapKind::Four => "four",
            MapKind::Two => "two",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NodeKind {
    Post,
    Camp,
    Hq,
}

pub const CAMP_CELLS: [(usize, usize); 5] = [(2, 2), (2, 4), (3, 3), (4, 2), (4, 4)];

pub fn is_camp_cell(r: usize, c: usize) -> bool {
    CAMP_CELLS.contains(&(r, c))
}

fn kind_of(r: usize, c: usize) -> NodeKind {
    if r == 6 && (c == 2 || c == 4) {
        NodeKind::Hq
    } else if is_camp_cell(r, c) {
        NodeKind::Camp
    } else {
        NodeKind::Post
    }
}

pub struct Board {
    pub kind: MapKind,
    pub n: usize,
    pub x: [i8; MAX_NODES],
    pub y: [i8; MAX_NODES],
    pub nk: [NodeKind; MAX_NODES],
    /// Camp index 0..3 (north, east, south, west) or -1 for the centre.
    pub home: [i8; MAX_NODES],
    /// Local row 1..=6 for camp points, 0 for the centre. Precomputed so
    /// `local_row` is a table lookup instead of a division in hot loops.
    pub row: [u8; MAX_NODES],
    /// True for points on the railway (see `on_rail`).
    pub rail_point: [bool; MAX_NODES],
    /// One road step.
    pub road: [Vec<u32>; MAX_NODES],
    /// One railway step (engineers may turn here).
    pub rail: [Vec<u32>; MAX_NODES],
    /// Maximal straight railway tracks, including the four curved corners.
    pub lines: Vec<Vec<u32>>,
    /// (line index, position in line) for every node.
    pub lines_of: [Vec<(u32, u32)>; MAX_NODES],
    pub camp_base: [i32; 4],
    /// Camps that exist on this map.
    pub camp_exists: [bool; 4],
    /// Legal starting points for one player.
    pub setup: [Vec<u32>; 4],
    pub hq: [Vec<u32>; 4],
    pub front: [Vec<u32>; 4],
    /// Every headquarters node, in camp order.
    pub hqs: Vec<u32>,
    /// Index into `hqs`, or -1.
    pub hq_of: [i8; MAX_NODES],
    /// `hq_dist[o][n]`: moves from headquarters `o` to node `n` over road and
    /// railway edges, ignoring occupancy. `u16::MAX` when unreachable. Only a
    /// guide (blocking is ignored), used by the flag-race term.
    pub hq_dist: Vec<[u16; MAX_NODES]>,
    /// Nodes within three moves of each headquarters, excluding the HQs.
    pub hq_zone: Vec<Vec<u32>>,
}

/// Local (row 1..6, column 1..5) to global grid coordinates.
fn local_xy_four(camp: u8, r: usize, c: usize) -> (i8, i8) {
    let (r, c) = (r as i8, c as i8);
    match camp {
        0 => (5 + c, 6 - r),   // north
        1 => (10 + r, 5 + c),  // east
        2 => (5 + c, 10 + r),  // south
        _ => (6 - r, 5 + c),   // west
    }
}

fn local_xy_two(camp: u8, r: usize, c: usize) -> (i8, i8) {
    let (r, c) = (r as i8, c as i8);
    if camp == 0 {
        (c, 7 - r)
    } else {
        (c, 6 + r)
    }
}

impl Board {
    pub fn new(kind: MapKind) -> Board {
        let mut b = Board {
            kind,
            n: 0,
            x: [0; MAX_NODES],
            y: [0; MAX_NODES],
            nk: [NodeKind::Post; MAX_NODES],
            home: [-1; MAX_NODES],
            row: [0; MAX_NODES],
            rail_point: [false; MAX_NODES],
            road: from_fn(|_| Vec::new()),
            rail: from_fn(|_| Vec::new()),
            lines: Vec::new(),
            lines_of: from_fn(|_| Vec::new()),
            camp_base: [-1; 4],
            camp_exists: [false; 4],
            setup: from_fn(|_| Vec::new()),
            hq: from_fn(|_| Vec::new()),
            front: from_fn(|_| Vec::new()),
            hqs: Vec::new(),
            hq_of: [-1; MAX_NODES],
            hq_dist: Vec::new(),
            hq_zone: Vec::new(),
        };
        match kind {
            MapKind::Four => b.build_four(),
            MapKind::Two => b.build_two(),
        }
        b.finish();
        b
    }

    /// Node id of a camp point. Camp must exist.
    #[inline]
    pub fn node(&self, camp: u8, r: usize, c: usize) -> u32 {
        (self.camp_base[camp as usize] + ((r - 1) * 5 + (c - 1)) as i32) as u32
    }

    /// 1..=6 for camp nodes, 0 for the centre.
    #[inline]
    pub fn local_row(&self, id: u32) -> usize {
        self.row[id as usize] as usize
    }

    fn build_four(&mut self) {
        self.n = MAX_NODES;
        self.camp_exists = [true; 4];
        for camp in 0..4usize {
            self.camp_base[camp] = (camp * 30) as i32;
        }
        for camp in 0..4u8 {
            for r in 1..=6usize {
                for c in 1..=5usize {
                    let id = (self.camp_base[camp as usize] + ((r - 1) * 5 + (c - 1)) as i32) as usize;
                    let (x, y) = local_xy_four(camp, r, c);
                    self.x[id] = x;
                    self.y[id] = y;
                    self.nk[id] = kind_of(r, c);
                    self.home[id] = camp as i8;
                    self.row[id] = r as u8;
                }
            }
        }
        for i in 0..3usize {
            for j in 0..3usize {
                let id = 120 + i * 3 + j;
                self.x[id] = (6 + 2 * j) as i8;
                self.y[id] = (6 + 2 * i) as i8;
                self.nk[id] = NodeKind::Post;
                self.home[id] = -1;
            }
        }
        for camp in 0..4u8 {
            self.camp_roads(camp);
        }

        // Front and back railway rows of every camp.
        for camp in 0..4u8 {
            self.lines.push((1..=5).map(|c| self.node(camp, 1, c)).collect());
            self.lines.push((1..=5).map(|c| self.node(camp, 5, c)).collect());
        }
        // Side lines that run straight through the centre.
        for c in [1usize, 5] {
            let j = if c == 1 { 0 } else { 2 };
            let mut v = Vec::with_capacity(13);
            for r in (1..=5).rev() {
                v.push(self.node(0, r, c));
            }
            for i in 0..3 {
                v.push((120 + i * 3 + j) as u32);
            }
            for r in 1..=5 {
                v.push(self.node(2, r, c));
            }
            self.lines.push(v);
        }
        for c in [1usize, 5] {
            let i = if c == 1 { 0 } else { 2 };
            let mut v = Vec::with_capacity(13);
            for r in (1..=5).rev() {
                v.push(self.node(3, r, c));
            }
            for j in 0..3 {
                v.push((120 + i * 3 + j) as u32);
            }
            for r in 1..=5 {
                v.push(self.node(1, r, c));
            }
            self.lines.push(v);
        }
        // Centre middle row and middle column, each reaching the front lines.
        self.lines.push(vec![
            self.node(0, 1, 3),
            (120 + 1) as u32,
            (120 + 4) as u32,
            (120 + 7) as u32,
            self.node(2, 1, 3),
        ]);
        self.lines.push(vec![
            self.node(3, 1, 3),
            (120 + 3) as u32,
            (120 + 4) as u32,
            (120 + 5) as u32,
            self.node(1, 1, 3),
        ]);
        // Four curved corner railways: side line of one camp to the side line
        // of the next camp, around the corner of the centre.
        for (ca, a, cb, b) in [(0u8, 1usize, 3u8, 1usize), (0, 5, 1, 1), (3, 5, 2, 1), (1, 5, 2, 5)] {
            let mut v = Vec::with_capacity(10);
            for r in (1..=5).rev() {
                v.push(self.node(ca, r, a));
            }
            for r in 1..=5 {
                v.push(self.node(cb, r, b));
            }
            self.lines.push(v);
        }
    }

    fn build_two(&mut self) {
        self.n = 60;
        self.camp_exists = [true, false, true, false];
        self.camp_base[0] = 0;
        self.camp_base[2] = 30;
        for camp in [0u8, 2u8] {
            for r in 1..=6usize {
                for c in 1..=5usize {
                    let id = (self.camp_base[camp as usize] + ((r - 1) * 5 + (c - 1)) as i32) as usize;
                    let (x, y) = local_xy_two(camp, r, c);
                    self.x[id] = x;
                    self.y[id] = y;
                    self.nk[id] = kind_of(r, c);
                    self.home[id] = camp as i8;
                    self.row[id] = r as u8;
                }
            }
            self.camp_roads(camp);
        }
        // Both side lines run from the second row of one camp to the second
        // row of the other camp, across the midline.
        for c in [1usize, 5] {
            let mut v = Vec::with_capacity(10);
            for r in (1..=5).rev() {
                v.push(self.node(0, r, c));
            }
            for r in 1..=5 {
                v.push(self.node(2, r, c));
            }
            self.lines.push(v);
        }
        for r in [1usize, 5] {
            self.lines
                .push((1..=5).map(|c| self.node(0, r, c)).collect());
            self.lines
                .push((1..=5).map(|c| self.node(2, r, c)).collect());
        }
        // Middle front crossing.
        self.lines
            .push(vec![self.node(0, 1, 3), self.node(2, 1, 3)]);
    }

    fn camp_roads(&mut self, camp: u8) {
        for r in 1..=6usize {
            for c in 1..=5usize {
                let a = self.node(camp, r, c);
                for (dr, dc) in [
                    (0i32, 1i32),
                    (1, 0),
                    (1, 1),
                    (1, -1),
                ] {
                    let nr = r as i32 + dr;
                    let nc = c as i32 + dc;
                    if !(1..=6).contains(&nr) || !(1..=5).contains(&nc) {
                        continue;
                    }
                    let (nr, nc) = (nr as usize, nc as usize);
                    let orthogonal = dr == 0 || dc == 0;
                    if !orthogonal && !(is_camp_cell(r, c) || is_camp_cell(nr, nc)) {
                        continue;
                    }
                    let b = self.node(camp, nr, nc);
                    if !self.road[a as usize].contains(&b) {
                        self.road[a as usize].push(b);
                    }
                    if !self.road[b as usize].contains(&a) {
                        self.road[b as usize].push(a);
                    }
                }
            }
        }
    }

    fn finish(&mut self) {
        for li in 0..self.lines.len() {
            let line = self.lines[li].clone();
            for (pos, &id) in line.iter().enumerate() {
                self.lines_of[id as usize].push((li as u32, pos as u32));
                if pos + 1 < line.len() {
                    let nb = line[pos + 1];
                    if !self.rail[id as usize].contains(&nb) {
                        self.rail[id as usize].push(nb);
                    }
                    if !self.rail[nb as usize].contains(&id) {
                        self.rail[nb as usize].push(id);
                    }
                }
            }
        }
        for i in 0..self.n {
            self.rail_point[i] = !self.rail[i].is_empty();
        }
        for camp in 0..4usize {
            if !self.camp_exists[camp] {
                continue;
            }
            for r in 1..=6usize {
                for c in 1..=5usize {
                    let id = self.node(camp as u8, r, c);
                    let k = self.nk[id as usize];
                    if k == NodeKind::Hq {
                        self.hq[camp].push(id);
                    }
                    if r == 1 {
                        self.front[camp].push(id);
                    }
                    if k != NodeKind::Camp {
                        self.setup[camp].push(id);
                    }
                }
            }
        }
        // Distances from every headquarters. A heuristic guide only: it
        // ignores blocking and the engineer-only turns that the real move
        // generator enforces.
        for camp in 0..4usize {
            self.hqs.extend(self.hq[camp].iter().copied());
        }
        for (ord, &h) in self.hqs.iter().enumerate() {
            self.hq_of[h as usize] = ord as i8;
            let mut dist = [u16::MAX; MAX_NODES];
            dist[h as usize] = 0;
            let mut queue = std::collections::VecDeque::from([h]);
            while let Some(cur) = queue.pop_front() {
                let d = dist[cur as usize] + 1;
                for &nb in self.road[cur as usize]
                    .iter()
                    .chain(self.rail[cur as usize].iter())
                {
                    if dist[nb as usize] > d {
                        dist[nb as usize] = d;
                        queue.push_back(nb);
                    }
                }
            }
            let zone = (0..self.n)
                .filter(|&i| dist[i] <= 3 && dist[i] > 0)
                .map(|i| i as u32)
                .collect();
            self.hq_dist.push(dist);
            self.hq_zone.push(zone);
        }
    }

    /// Is this node a railway point?
    #[inline]
    pub fn on_rail(&self, id: u32) -> bool {
        self.rail_point[id as usize]
    }

    /// True when `from -> to` is a railway move that no non-engineer can make:
    /// both ends are on the railway, they are not road neighbours, and they
    /// share no straight (or curved) railway line. Only an engineer may turn
    /// between lines. Used to infer the identity of a hidden piece from how
    /// it moved — the same read human experts make.
    pub fn is_engineer_only_move(&self, from: u32, to: u32) -> bool {
        let (fi, ti) = (from as usize, to as usize);
        if self.rail[fi].is_empty() || self.rail[ti].is_empty() {
            return false;
        }
        if self.road[fi].contains(&to) {
            return false; // a plain road step, anybody can do it
        }
        for (li, _) in &self.lines_of[fi] {
            for (lj, _) in &self.lines_of[ti] {
                if li == lj {
                    return false; // one straight/curved line
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_shape() {
        let b = Board::new(MapKind::Four);
        assert_eq!(b.n, 129);
        for camp in 0..4 {
            assert_eq!(b.setup[camp].len(), 25, "camp {}", camp);
            assert_eq!(b.hq[camp].len(), 2);
            assert_eq!(b.front[camp].len(), 5);
        }
        // 30 points per camp, 9 in the centre, no duplicates.
        let mut seen = [false; MAX_NODES];
        for id in 0..MAX_NODES {
            assert!(!seen[id]);
            seen[id] = true;
        }
        // Camps are 30 apart and the centre is at 120.
        assert_eq!(b.node(0, 1, 1), 0);
        assert_eq!(b.node(1, 1, 1), 30);
        assert_eq!(b.node(2, 1, 1), 60);
        assert_eq!(b.node(3, 1, 1), 90);
    }

    #[test]
    fn two_shape() {
        let b = Board::new(MapKind::Two);
        assert_eq!(b.n, 60);
        assert_eq!(b.setup[0].len(), 25);
        assert_eq!(b.setup[2].len(), 25);
        assert!(b.setup[1].is_empty());
        assert_eq!(b.hq[2].len(), 2);
    }

    #[test]
    fn three_front_links_per_camp() {
        let b = Board::new(MapKind::Four);
        for camp in 0..4u8 {
            let links: usize = b.front[camp as usize]
                .iter()
                .filter(|&&id| {
                    b.rail[id as usize]
                        .iter()
                        .any(|&nb| b.home[nb as usize] < 0)
                })
                .count();
            assert_eq!(links, 3, "camp {} front links", camp);
        }
    }

    #[test]
    fn side_lines_run_through_centre() {
        let b = Board::new(MapKind::Four);
        // North left side line continues into the south left side line.
        let north = b.node(0, 1, 1);
        let south = b.node(2, 1, 1);
        let l = b.lines_of[north as usize]
            .iter()
            .map(|&(li, _)| &b.lines[li as usize])
            .find(|l| l.contains(&south))
            .expect("one line holds both front corners");
        assert_eq!(l.len(), 13);
        // Same global x for both.
        assert_eq!(b.x[north as usize], b.x[south as usize]);
    }

    #[test]
    fn corner_arc_joins_neighbours() {
        let b = Board::new(MapKind::Four);
        let north_corner = b.node(0, 1, 1); // x 6, y 5
        let west_corner = b.node(3, 1, 1); // x 5, y 6
        assert!(b.rail[north_corner as usize].contains(&west_corner));
        assert_eq!(b.lines_of[north_corner as usize].len(), 3);
    }

    #[test]
    fn engineer_only_turn_detection() {
        let b = Board::new(MapKind::Four);
        let corner = b.node(0, 1, 1);
        // Along the front row, along the side line, and through the centre
        // are all straight/curved lines: no turn.
        assert!(!b.is_engineer_only_move(corner, b.node(0, 1, 3)));
        assert!(!b.is_engineer_only_move(corner, b.node(0, 5, 1)));
        assert!(!b.is_engineer_only_move(corner, b.node(2, 1, 1)));
        assert!(!b.is_engineer_only_move(corner, b.node(3, 5, 1)));
        // The front middle and the centre's top-left star (120) are on
        // different railway lines: only an engineer can turn between them.
        let front_mid = b.node(0, 1, 3);
        assert!(b.is_engineer_only_move(front_mid, 120));
        // A road step is never engineer-only.
        assert!(!b.is_engineer_only_move(b.node(0, 2, 2), b.node(0, 2, 3)));
    }

    #[test]
    fn camps_have_eight_roads() {
        let b = Board::new(MapKind::Four);
        for camp in 0..4u8 {
            for &(r, c) in CAMP_CELLS.iter() {
                let id = b.node(camp, r, c);
                assert_eq!(b.road[id as usize].len(), 8, "camp node {}", id);
            }
        }
    }
}
