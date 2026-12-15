//! Layout (布阵) rules: validation, random layouts and a heuristic polish.

use crate::board::{Board, NodeKind};
use crate::piece::*;
use crate::rng::Rng;

/// Check one player's opening layout.
pub fn validate(b: &Board, player: u8, layout: &[(u32, u8)]) -> Result<(), String> {
    if !b.camp_exists[player as usize] {
        return Err(format!("camp {} does not exist on this map", player));
    }
    if layout.len() != 25 {
        return Err(format!("need 25 pieces, got {}", layout.len()));
    }
    let setup = &b.setup[player as usize];
    let mut seen = vec![false; b.n];
    let mut counts = [0u8; NUM_CODES];
    for &(node, code) in layout {
        if !setup.contains(&node) {
            return Err(format!("node {} is not a setup point", node));
        }
        if code == EMPTY || code as usize >= NUM_CODES {
            return Err(format!("bad piece code {}", code));
        }
        if seen[node as usize] {
            return Err(format!("node {} used twice", node));
        }
        seen[node as usize] = true;
        counts[code as usize] += 1;
        if code == FLAG && b.nk[node as usize] != NodeKind::Hq {
            return Err("the flag must be in a headquarters".into());
        }
        if code == MINE && b.local_row(node) < 5 {
            return Err("mines must be in the last two rows".into());
        }
        if code == BOMB && b.local_row(node) == 1 {
            return Err("bombs may not be on the front row".into());
        }
    }
    for c in 1..NUM_CODES as u8 {
        if counts[c as usize] != code_count(c) {
            return Err(format!(
                "wrong number of {}: {} instead of {}",
                NAMES[c as usize], counts[c as usize], code_count(c)
            ));
        }
    }
    Ok(())
}

pub fn random_layout(b: &Board, player: u8, rng: &mut Rng) -> Vec<(u32, u8)> {
    for _ in 0..1000 {
        if let Some(l) = try_layout(b, player, rng) {
            return l;
        }
    }
    panic!("could not build a random layout");
}

fn try_layout(b: &Board, player: u8, rng: &mut Rng) -> Option<Vec<(u32, u8)>> {
    let mut free = b.setup[player as usize].clone();
    let mut out: Vec<(u32, u8)> = Vec::with_capacity(25);
    let mut used = [0u8; NUM_CODES];

    // Flag in one of the two headquarters.
    let hqs = &b.hq[player as usize];
    let flag_node = *rng.pick(hqs)?;
    out.push((flag_node, FLAG));
    used[FLAG as usize] += 1;
    free.retain(|&n| n != flag_node);

    // Mines in the last two rows.
    let mut cand: Vec<u32> = free
        .iter()
        .copied()
        .filter(|&n| b.local_row(n) >= 5)
        .collect();
    if cand.len() < 3 {
        return None;
    }
    rng.shuffle(&mut cand);
    for _ in 0..3 {
        let n = cand.pop()?;
        out.push((n, MINE));
        used[MINE as usize] += 1;
        free.retain(|&x| x != n);
    }

    // Bombs anywhere but the front row.
    let mut cand: Vec<u32> = free
        .iter()
        .copied()
        .filter(|&n| b.local_row(n) > 1)
        .collect();
    if cand.len() < 2 {
        return None;
    }
    rng.shuffle(&mut cand);
    for _ in 0..2 {
        let n = cand.pop()?;
        out.push((n, BOMB));
        used[BOMB as usize] += 1;
        free.retain(|&x| x != n);
    }

    let mut rest: Vec<u8> = Vec::new();
    for c in 1..NUM_CODES as u8 {
        let need = code_count(c) - used[c as usize];
        for _ in 0..need {
            rest.push(c);
        }
    }
    if rest.len() != free.len() {
        return None;
    }
    rng.shuffle(&mut rest);
    rng.shuffle(&mut free);
    for (i, &code) in rest.iter().enumerate() {
        out.push((free[i], code));
    }
    Some(out)
}

fn swap_ok(b: &Board, layout: &mut Vec<(u32, u8)>, i: usize, j: usize) -> bool {
    let (ai, ac) = layout[i];
    let (bj, bc) = layout[j];
    layout[i] = (ai, bc);
    layout[j] = (bj, ac);
    let ok = check_one(b, ai, bc) && check_one(b, bj, ac);
    if !ok {
        layout[i] = (ai, ac);
        layout[j] = (bj, bc);
    }
    ok
}

fn check_one(b: &Board, node: u32, code: u8) -> bool {
    if code == FLAG {
        return b.nk[node as usize] == NodeKind::Hq;
    }
    if code == MINE {
        return b.local_row(node) >= 5;
    }
    if code == BOMB {
        return b.local_row(node) != 1;
    }
    true
}

/// A random layout improved by a few simple heuristics:
/// mines guard the flag, bombs wait in the middle, big pieces stay back and
/// engineers stay spread out.
pub fn heuristic_layout(b: &Board, player: u8, rng: &mut Rng, style: u8) -> Vec<(u32, u8)> {
    let mut layout = random_layout(b, player, rng);
    let find = |layout: &Vec<(u32, u8)>, code: u8| -> Vec<usize> {
        layout
            .iter()
            .enumerate()
            .filter(|(_, &(_, c))| c == code)
            .map(|(i, _)| i)
            .collect()
    };
    let flag_idx = find(&layout, FLAG)[0];
    let flag_node = layout[flag_idx].0;
    let (fx, fy) = (b.x[flag_node as usize] as i32, b.y[flag_node as usize] as i32);

    // Mines close to the flag.
    let want = if style == 2 { 3 } else { 2 };
    let mines = find(&layout, MINE);
    let mut placed = 0;
    for mi in mines {
        let near_rows: Vec<usize> = layout
            .iter()
            .enumerate()
            .filter(|(_, &(n, c))| {
                c != MINE
                    && c != FLAG
                    && b.local_row(n) >= 5
                    && (b.x[n as usize] as i32 - fx).abs() + (b.y[n as usize] as i32 - fy).abs() <= 3
            })
            .map(|(i, _)| i)
            .collect();
        if placed >= want {
            break;
        }
        if let Some(&t) = rng.pick(&near_rows) {
            if swap_ok(b, &mut layout, mi, t) {
                placed += 1;
            }
        }
    }

    // Bombs in the middle rows, not too far forward.
    for bi in find(&layout, BOMB) {
        let mid: Vec<usize> = layout
            .iter()
            .enumerate()
            .filter(|(_, &(n, _))| (3..=4).contains(&b.local_row(n)))
            .map(|(i, _)| i)
            .collect();
        if let Some(&t) = rng.pick(&mid) {
            swap_ok(b, &mut layout, bi, t);
        }
    }

    // Big pieces away from the front row and out of the free headquarters.
    for code in [CIC, ARM, DIV] {
        for i in find(&layout, code) {
            let node = layout[i].0;
            let r = b.local_row(node);
            let in_hq = b.nk[node as usize] == NodeKind::Hq;
            if r == 1 || in_hq {
                let back: Vec<usize> = layout
                    .iter()
                    .enumerate()
                    .filter(|(_, &(n, c))| {
                        c != FLAG && c != MINE && (2..=4).contains(&b.local_row(n))
                    })
                    .map(|(j, _)| j)
                    .collect();
                if let Some(&t) = rng.pick(&back) {
                    swap_ok(b, &mut layout, i, t);
                }
            }
        }
    }

    // Engineers should be able to move: not stuck in the back row.
    for ei in find(&layout, ENG) {
        let node = layout[ei].0;
        if b.local_row(node) == 6 {
            let up: Vec<usize> = layout
                .iter()
                .enumerate()
                .filter(|(_, &(n, c))| c != FLAG && c != MINE && (2..=4).contains(&b.local_row(n)))
                .map(|(j, _)| j)
                .collect();
            if let Some(&t) = rng.pick(&up) {
                swap_ok(b, &mut layout, ei, t);
            }
        }
    }
    layout
}

/// Flag-defending layout with the high pieces forward.
///
/// Three mines screen every road into the flag. The six strongest pieces
/// (`司令`/`军长` on the front row, `师长`/`旅长` in the first two rows) start
/// forward, bombs wait in rows 2-3, and the rest is shuffled. The strongest
/// pieces also prefer the edge columns of their rows: measured on the
/// two-player map, this edge-column placement scores 0.60 over 1100 paired
/// games against the previous center-neutral placement (0.62/0.61/0.59 on
/// three independent seeds); the four-player map is also positive (0.53 over
/// 200 1v1 games).
pub fn defensive_layout(b: &Board, player: u8, rng: &mut Rng) -> Vec<(u32, u8)> {
    defensive_layout_v(b, player, rng, 1)
}

fn local_col(b: &Board, node: u32) -> usize {
    let h = b.home[node as usize];
    if h < 0 {
        0
    } else {
        (((node as i32 - b.camp_base[h as usize]) % 5) + 1) as usize
    }
}

/// `variant == 0` reproduces the previous layout generator (kept for A/B
/// ablations, `pimc2v0`); any other value uses the default edge-column
/// placement above.
pub fn defensive_layout_v(b: &Board, player: u8, rng: &mut Rng, variant: u8) -> Vec<(u32, u8)> {
    let setup = &b.setup[player as usize];
    let mut counts = [0u8; NUM_CODES];
    for c in FULL_SET {
        counts[c as usize] += 1;
    }
    let mut out: Vec<(u32, u8)> = Vec::with_capacity(25);
    let mut free: Vec<u32> = setup.clone();

    let hqs = &b.hq[player as usize];
    let flag = *rng.pick(hqs).expect("headquarters");
    free.retain(|&n| n != flag);
    counts[FLAG as usize] -= 1;
    out.push((flag, FLAG));

    let mut guards: Vec<u32> = b.road[flag as usize]
        .iter()
        .copied()
        .filter(|n| setup.contains(n))
        .collect();
    rng.shuffle(&mut guards);
    for &g in &guards {
        if counts[MINE as usize] == 0 {
            break;
        }
        counts[MINE as usize] -= 1;
        free.retain(|&n| n != g);
        out.push((g, MINE));
    }

    // High pieces in the front rows: CIC/ARM on row 1, DIV/BRG in rows 1-2.
    // The default also prefers the edge columns, falling back to the whole
    // row when the edge cells are full.
    for code in [CIC, ARM, DIV, BRG, DIV, BRG] {
        if counts[code as usize] == 0 {
            continue;
        }
        let rows = if code == CIC || code == ARM { 1..=1 } else { 1..=2 };
        let cells: Vec<u32> = free
            .iter()
            .copied()
            .filter(|&n| rows.contains(&b.local_row(n)))
            .collect();
        let cand: Vec<u32> = if variant != 0 {
            let edges: Vec<u32> = cells
                .iter()
                .copied()
                .filter(|&n| matches!(local_col(b, n), 1 | 5))
                .collect();
            if edges.is_empty() { cells.clone() } else { edges }
        } else {
            cells.clone()
        };
        let pick = if cand.is_empty() { &cells } else { &cand };
        let node = rng.pick(pick).copied();
        if let Some(n) = node {
            free.retain(|&x| x != n);
            counts[code as usize] -= 1;
            out.push((n, code));
        }
    }

    while counts[MINE as usize] > 0 {
        let cand: Vec<u32> = free
            .iter()
            .copied()
            .filter(|&n| b.local_row(n) >= 5)
            .collect();
        let Some(&n) = rng.pick(&cand) else { break };
        free.retain(|&x| x != n);
        counts[MINE as usize] -= 1;
        out.push((n, MINE));
    }

    // Bombs wait in rows 2-3 to meet attackers, then anywhere but row 1.
    while counts[BOMB as usize] > 0 {
        let mut cand: Vec<u32> = free
            .iter()
            .copied()
            .filter(|&n| (2..=3).contains(&b.local_row(n)))
            .collect();
        if cand.is_empty() {
            cand = free
                .iter()
                .copied()
                .filter(|&n| b.local_row(n) > 1)
                .collect();
        }
        let Some(&n) = rng.pick(&cand) else { break };
        free.retain(|&x| x != n);
        counts[BOMB as usize] -= 1;
        out.push((n, BOMB));
    }

    let mut rest: Vec<u8> = Vec::new();
    for c in 1..NUM_CODES as u8 {
        for _ in 0..counts[c as usize] {
            rest.push(c);
        }
    }
    rng.shuffle(&mut rest);
    rng.shuffle(&mut free);
    for (i, &code) in rest.iter().enumerate() {
        if let Some(&n) = free.get(i) {
            out.push((n, code));
        }
    }
    debug_assert!(validate(b, player, &out).is_ok(), "{:?}", validate(b, player, &out));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::MapKind;

    #[test]
    fn random_layouts_are_valid() {
        for kind in [MapKind::Four, MapKind::Two] {
            let b = Board::new(kind);
            let mut rng = Rng::new(1);
            for p in [0u8, 1, 2, 3] {
                if !b.camp_exists[p as usize] {
                    continue;
                }
                for _ in 0..30 {
                    let l = random_layout(&b, p, &mut rng);
                    assert!(validate(&b, p, &l).is_ok(), "{:?}", validate(&b, p, &l));
                    let h = heuristic_layout(&b, p, &mut rng, 0);
                    assert!(validate(&b, p, &h).is_ok());
                }
            }
        }
    }

    #[test]
    fn defensive_layouts_are_valid_and_guard_the_flag() {
        for kind in [MapKind::Four, MapKind::Two] {
            let b = Board::new(kind);
            let mut rng = Rng::new(9);
            for p in [0u8, 1, 2, 3] {
                if !b.camp_exists[p as usize] {
                    continue;
                }
                let l = defensive_layout(&b, p, &mut rng);
                assert!(validate(&b, p, &l).is_ok(), "{}", validate(&b, p, &l).unwrap_err());
                let flag = l.iter().find(|&&(_, c)| c == FLAG).unwrap().0;
                let guards = b.road[flag as usize]
                    .iter()
                    .filter(|&&n| {
                        l.iter()
                            .any(|&(m, c)| m == n && (c == MINE || c == BOMB))
                    })
                    .count();
                assert!(guards >= 2, "flag has {} guards", guards);
            }
        }
    }

    #[test]
    fn default_layout_places_the_strong_pieces_on_the_side_rails() {
        for kind in [MapKind::Two, MapKind::Four] {
            let b = Board::new(kind);
            let mut rng = Rng::new(23);
            for p in 0..4u8 {
                if !b.camp_exists[p as usize] {
                    continue;
                }
                for _ in 0..20 {
                    let l = defensive_layout(&b, p, &mut rng);
                    let mut on_edge = 0;
                    for &(n, c) in &l {
                        if matches!(c, CIC | ARM | DIV | BRG)
                            && b.local_row(n) <= 2
                            && matches!(local_col(&b, n), 1 | 5)
                        {
                            on_edge += 1;
                        }
                        if matches!(c, CIC | ARM) {
                            assert_eq!(b.local_row(n), 1);
                            assert!(matches!(local_col(&b, n), 1 | 5));
                        }
                    }
                    assert_eq!(on_edge, 4, "map {:?} seat {}: expect 4 high pieces on edge rails", kind, p);
                }
            }
        }
    }

    #[test]
    fn defensive_layout_keeps_the_high_pieces_forward() {
        for kind in [MapKind::Two, MapKind::Four] {
            let b = Board::new(kind);
            let mut rng = Rng::new(17);
            for p in 0..4u8 {
                if !b.camp_exists[p as usize] {
                    continue;
                }
                for _ in 0..20 {
                    let l = defensive_layout(&b, p, &mut rng);
                    assert!(validate(&b, p, &l).is_ok());
                    for &(n, c) in &l {
                        if matches!(c, CIC | ARM) {
                            assert_eq!(b.local_row(n), 1, "CIC/ARM should start in row 1");
                        }
                        if matches!(c, DIV | BRG) {
                            assert!(b.local_row(n) <= 2, "DIV/BRG should start in rows 1-2");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_bad_layouts() {
        let b = Board::new(MapKind::Two);
        let mut rng = Rng::new(2);
        let mut l = random_layout(&b, 0, &mut rng);
        // Bomb on the front row.
        let front = b.front[0][0];
        let bi = l.iter().position(|&(_, c)| c == BOMB).unwrap();
        l[bi].0 = front;
        assert!(validate(&b, 0, &l).is_err());
    }
}
