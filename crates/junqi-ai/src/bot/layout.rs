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

