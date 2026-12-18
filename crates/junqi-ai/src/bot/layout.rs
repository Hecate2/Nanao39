use super::*;

/// Structure score of an opening layout, from that seat's point of view.
pub fn layout_score(b: &Board, seat: u8, layout: &[(u32, u8)], w: &Weights) -> f32 {
    let _ = seat;
    let mut flag = None;
    let mut s = 0.0;
    for &(n, c) in layout {
        if c == FLAG {
            flag = Some(n);
        }
        let r = b.local_row(n);
        match c {
            CIC | ARM | DIV => {
                if r == 1 {
                    s -= 25.0;
                }
                if b.nk[n as usize] == NodeKind::Hq {
                    s -= 60.0;
                }
            }
            BOMB => {
                if (3..=4).contains(&r) {
                    s += 10.0;
                }
            }
            ENG => {
                if r == 6 {
                    s -= 8.0;
                }
            }
            MINE => s += w.mat[MINE as usize] * 0.02,
            _ => {}
        }
    }
    if let Some(f) = flag {
        let mut guards = 0;
        for &(n, c) in layout {
            if (c == MINE || c == BOMB) && b.road[f as usize].contains(&n) {
                guards += 1;
            }
        }
        s += guards as f32 * 40.0;
    }
    s
}


/// Human opening layouts mapped to local camp cells `(r-1)*5 + (c-1)`
/// (0..29, camps omitted) and engine piece codes. Used by the four-player
/// layout experiment; each line is a list of `cell:code` pairs.
pub type LayoutPool = Vec<Vec<(u8, u8)>>;

pub fn load_layout_pool(text: &str) -> Option<LayoutPool> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    if lines.next()?.trim() != "HLAYOUT 1" {
        return None;
    }
    let mut out = Vec::new();
    for line in lines {
        let mut v: Vec<(u8, u8)> = Vec::with_capacity(25);
        for part in line.split(',') {
            let (a, b) = part.split_once(':')?;
            let cell: u8 = a.trim().parse().ok()?;
            let code: u8 = b.trim().parse().ok()?;
            if cell >= 30 || code == 0 || code as usize >= NUM_CODES {
                return None;
            }
            v.push((cell, code));
        }
        if v.len() != 25 {
            return None;
        }
        v.sort_unstable();
        out.push(v);
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Sample one human template uniformly, with an optional left-right mirror
/// (the camp layout is symmetric, so a mirrored layout is still legal).
pub fn sample_layout_pool(pool: &LayoutPool, b: &Board, seat: u8, rng: &mut Rng) -> Vec<(u32, u8)> {
    let idx = rng.below(pool.len() as u32) as usize;
    let mirror = rng.below(2) == 0;
    let mut out = Vec::with_capacity(25);
    for &(cell, code) in &pool[idx] {
        let r = (cell / 5 + 1) as usize;
        let mut c = (cell % 5 + 1) as usize;
        if mirror {
            c = 6 - c;
        }
        out.push((b.node(seat, r, c), code));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn human_layout_pool_round_trip_and_sample_is_valid() {
        let b = Arc::new(Board::new(MapKind::Four));
        let mut rng = Rng::new(7);
        let l = junqi_core::heuristic_layout(&b, 0, &mut rng, 1);
        let mut text = String::from("HLAYOUT 1\n");
        for (i, &(n, c)) in l.iter().enumerate() {
            if i > 0 {
                text.push(',');
            }
            let cell = n as u8;
            text.push_str(&format!("{}:{}", cell, c));
        }
        text.push('\n');
        let pool = load_layout_pool(&text).expect("pool parses");
        assert_eq!(pool.len(), 1);
        let mut rng = Rng::new(11);
        for _ in 0..8 {
            let out = sample_layout_pool(&pool, &b, 2, &mut rng);
            assert!(junqi_core::setup::validate(&b, 2, &out).is_ok());
        }
        assert!(load_layout_pool("wrong\n").is_none());
    }
}
