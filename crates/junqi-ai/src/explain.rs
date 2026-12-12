//! Why the engine picked a move.
//!
//! The engine plays by sampling the hidden pieces, so an honest explanation
//! says what the samples showed: what was eaten, what came back, and how each
//! part of the score changed. Nothing here changes how the move is chosen.

use junqi_core::*;

use crate::eval::{terms, Terms, Weights};

pub struct Explain {
    pub samples: u32,
    /// Average score change of the four parts, from the seat's view.
    pub delta: Terms,
    /// Enemy pieces this move takes, and in how many samples.
    pub captures: Vec<(u8, u32)>,
    /// Our pieces the best enemy reply takes, and in how many samples.
    pub losses: Vec<(u8, u32)>,
    /// Samples where the move takes nothing.
    pub quiet: u32,
    /// What the move log says about the enemy piece on the target square.
    pub target_rank_floor: u8,
    /// Samples where the move ends the game in our favour.
    pub wins: u32,
}

/// The best enemy answer to `mv`, by our material after it.
fn worst_reply(g: &Game, team: u8, w: &Weights) -> Option<(Mv, u8)> {
    if g.status != Status::Playing || g.teams[g.turn as usize] == team {
        return None;
    }
    let mut best: Option<(Mv, u8, f32)> = None;
    for mv in g.legal_moves() {
        let taken = g.code[mv.to as usize];
        let mut c = g.clone_light();
        c.apply(mv);
        let v = terms(&c, team, w).material;
        if best.map(|(_, _, b)| v < b).unwrap_or(true) {
            best = Some((mv, taken, v));
        }
    }
    best.map(|(mv, taken, _)| (mv, taken))
}

pub fn explain(
    g: &Game,
    seat: u8,
    mv: Mv,
    w: &Weights,
    samples: u32,
    rng: &mut Rng,
) -> Explain {
    let team = g.teams[seat as usize];
    let samples = samples.max(1);
    let mut out = Explain {
        samples,
        delta: Terms::default(),
        captures: Vec::new(),
        losses: Vec::new(),
        quiet: 0,
        target_rank_floor: if g.owner[mv.to as usize] != NOBODY
            && g.teams[g.owner[mv.to as usize] as usize] != team
        {
            g.rank_floor(seat, mv.to)
        } else {
            0
        },
        wins: 0,
    };
    let add = |list: &mut Vec<(u8, u32)>, c: u8| {
        if let Some(e) = list.iter_mut().find(|(x, _)| *x == c) {
            e.1 += 1;
        } else {
            list.push((c, 1));
        }
    };
    for _ in 0..samples {
        let det = g.determinize_with(seat, rng, true);
        let before = terms(&det, team, w);
        let mut c = det.clone_light();
        c.turn = seat;
        c.apply(mv);
        let after = terms(&c, team, w);
        out.delta.material += after.material - before.material;
        out.delta.position += after.position - before.position;
        out.delta.risk += after.risk - before.risk;
        out.delta.flag += after.flag - before.flag;
        match c.status {
            Status::Finished { winner } if winner == team => {
                out.wins += 1;
                continue;
            }
            Status::Finished { .. } => continue,
            _ => {}
        }
        let taken = c.history.last().map(|h| h.def).unwrap_or(EMPTY);
        if taken != EMPTY {
            add(&mut out.captures, taken);
        } else {
            out.quiet += 1;
        }
        if let Some((_, eaten)) = worst_reply(&c, team, w) {
            if eaten != EMPTY && eaten != FLAG {
                add(&mut out.losses, eaten);
            }
        }
    }
    out
}

impl Explain {
    /// Plain sentences, in the order that matters most.
    pub fn lines(&self) -> Vec<String> {
        let mut v = Vec::new();
        let n = self.samples;
        let mut caps: Vec<&(u8, u32)> = self.captures.iter().collect();
        caps.sort_by(|a, b| b.1.cmp(&a.1));
        for (c, k) in caps.iter().take(2) {
            v.push(format!("{}/{} 个采样里吃掉对方的{}", k, n, NAMES[*c as usize]));
        }
        let mut lost: Vec<&(u8, u32)> = self.losses.iter().collect();
        lost.sort_by(|a, b| b.1.cmp(&a.1));
        for (c, k) in lost.iter().take(2) {
            v.push(format!("{} 个采样里会被反吃（我方{}）", k, NAMES[*c as usize]));
        }
        if self.wins > 0 {
            v.push(format!("{} 个采样里这一步直接拿下军旗", self.wins));
        }
        if self.target_rank_floor > 0 {
            v.push(format!(
                "交手记录表明目标格的敌子至少是{}",
                NAMES[rank_name_index(self.target_rank_floor)]
            ));
        }
        if self.quiet == n {
            v.push("不接触对方：纯粹的位置调整".to_string());
        }
        let d = &self.delta;
        let mut parts: Vec<(&str, f32)> = vec![
            ("子力", d.material / n as f32),
            ("位置", d.position / n as f32),
            ("被威胁", d.risk / n as f32),
            ("军旗", d.flag / n as f32),
        ];
        parts.sort_by(|a, b| b.1.abs().partial_cmp(&a.1.abs()).unwrap());
        for (name, val) in parts.iter().take(2) {
            if val.abs() >= 1.0 {
                v.push(format!("{}分 {}（{:+.0}）", name, if *val > 0.0 { "上升" } else { "下降" }, val));
            }
        }
        v
    }
}

/// Rank (1..9) to the NAMES index of the weakest piece with that rank.
fn rank_name_index(r: u8) -> usize {
    (r + 3) as usize
}
