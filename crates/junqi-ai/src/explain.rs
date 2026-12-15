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
    /// What the samples put on an unknown enemy square we move into, and how
    /// often. This is where "it could be a bomb" becomes visible.
    pub target_codes: Vec<(u8, u32)>,
    /// Enemy replies that eat the moved piece: (from, to, count).
    pub replies: Vec<(u32, u32, u32)>,
}

/// Can an enemy piece take the piece we just moved to `node`? Only the moved
/// piece counts: counting *any* enemy capture on the board made every quiet
/// move look like it "gets eaten next move". Returns the first such reply.
fn reply_takes(g: &Game, team: u8, node: u32, mine: u8) -> Option<(u32, u32)> {
    if g.status != Status::Playing || g.code[node as usize] != mine {
        return None;
    }
    for p in 0..4u8 {
        if !g.seats[p as usize] || !g.alive[p as usize] || g.teams[p as usize] == team {
            continue;
        }
        if let Some(m) = g.moves_for(p).into_iter().find(|m| m.to == node) {
            return Some((m.from, m.to));
        }
    }
    None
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
        target_codes: Vec::new(),
        replies: Vec::new(),
    };
    let add = |list: &mut Vec<(u8, u32)>, c: u8| {
        if let Some(e) = list.iter_mut().find(|(x, _)| *x == c) {
            e.1 += 1;
        } else {
            list.push((c, 1));
        }
    };
    let enemy_target = g.owner[mv.to as usize] != NOBODY
        && g.teams[g.owner[mv.to as usize] as usize] != team;
    for _ in 0..samples {
        let det = g.determinize_with(seat, rng, true);
        if enemy_target {
            let c = det.code[mv.to as usize];
            if c != EMPTY {
                add(&mut out.target_codes, c);
            }
        }
        let before = terms(&det, team, w);
        let mut c = det.clone_light();
        c.turn = seat;
        c.apply(mv);
        let after = terms(&c, team, w);
        out.delta.material += after.material - before.material;
        out.delta.position += after.position - before.position;
        out.delta.risk += after.risk - before.risk;
        out.delta.flag += after.flag - before.flag;
        out.delta.coop += after.coop - before.coop;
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
        let mine = g.code[mv.from as usize];
        if let Some((from, to)) = reply_takes(&c, team, mv.to, mine) {
            add(&mut out.losses, mine);
            if let Some(e) = out.replies.iter_mut().find(|(f, t, _)| *f == from && *t == to) {
                e.2 += 1;
            } else {
                out.replies.push((from, to, 1));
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
        let mut codes: Vec<&(u8, u32)> = self.target_codes.iter().collect();
        codes.sort_by(|a, b| b.1.cmp(&a.1));
        if !codes.is_empty() {
            let seen: u32 = self.target_codes.iter().map(|x| x.1).sum();
            let mut s = String::from("目标格在采样里是：");
            let mut rest = seen;
            for (i, (c, k)) in codes.iter().take(2).enumerate() {
                if i > 0 {
                    s.push_str("、");
                }
                s.push_str(&format!("{} {}/{}", NAMES[*c as usize], k, seen));
                rest -= *k;
            }
            if rest > 0 {
                s.push_str(&format!("、其它 {}/{}", rest, seen));
            }
            v.push(s);
        }
        let mut rep: Vec<&(u32, u32, u32)> = self.replies.iter().collect();
        rep.sort_by(|a, b| b.2.cmp(&a.2));
        if let Some((from, to, k)) = rep.first() {
            v.push(format!("常见反击：从 {} 到 {}（{} 个采样）", from, to, k));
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
            ("配合", d.coop / n as f32),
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn says_what_the_samples_put_on_the_target() {
        let b = Arc::new(Board::new(MapKind::Two));
        let mut g = Game::with_seats(b, Visibility::Dark, [true, false, true, false]);
        let ours = g.b.node(2, 5, 1);
        let theirs = g.b.node(2, 5, 2);
        g.force_place(0, ours, CIC);
        g.force_place(2, theirs, BOMB);
        g.turn = 0;
        let mv = Mv {
            from: ours,
            to: theirs,
        };
        let mut rng = Rng::new(3);
        let ex = explain(&g, 0, mv, &Weights::default(), 6, &mut rng);
        let seen: u32 = ex.target_codes.iter().map(|x| x.1).sum();
        assert_eq!(seen, 6, "every sample puts a piece on an enemy square");
        let lines = ex.lines();
        assert!(!lines.is_empty());
        for l in &lines {
            println!("{}", l);
        }
    }
}

/// Rank (1..9) to the NAMES index of the weakest piece with that rank.
fn rank_name_index(r: u8) -> usize {
    (r + 3) as usize
}
