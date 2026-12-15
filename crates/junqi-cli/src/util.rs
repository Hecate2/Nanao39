use junqi_ai::*;
use junqi_core::*;

pub(crate) fn arg(args: &[String], key: &str, default: &str) -> String {
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == key {
            if let Some(v) = it.next() {
                return v.clone();
            }
        }
        if let Some(rest) = a.strip_prefix(&format!("{}=", key)) {
            return rest.to_string();
        }
    }
    default.to_string()
}

pub(crate) fn num<T: std::str::FromStr>(args: &[String], key: &str, default: T) -> T {
    arg(args, key, "").parse().unwrap_or(default)
}


/// Human-readable label for a board node: camp+local row/col (e.g. N23) or
/// centre coordinate C(x,y). Observation only.
pub(crate) fn node_label(b: &Board, n: u32) -> String {
    let home = b.home[n as usize];
    if home >= 0 {
        let k = (n as i32 - b.camp_base[home as usize]) as usize;
        let camp = ["N", "E", "S", "W"][home as usize];
        format!("{}{}{}", camp, k / 5 + 1, k % 5 + 1)
    } else {
        format!("C({},{})", b.x[n as usize], b.y[n as usize])
    }
}


pub(crate) fn fmt_side(p: &SideProfile) -> String {
    format!(
        "子{} 动{} 大{} 顶{} 炸{} 工{} 雷{} 守{} 步{}",
        p.pieces, p.mobile, p.big, p.top, p.bombs, p.engineers, p.mines, p.flag_guards, p.mobility
    )
}

pub(crate) fn fmt_edge(e: &ForceEdge) -> String {
    format!(
        "席{:+} 子{:+} 动{:+} 大{:+} 顶{:+} 炸{:+} 工{:+} 雷{:+} 守{:+} 步{:+}",
        e.seats,
        e.pieces,
        e.mobile,
        e.big,
        e.top,
        e.bombs,
        e.engineers,
        e.mines,
        e.flag_guards,
        e.mobility
    )
}

pub(crate) fn fmt_move(g: &Game, mv: Mv) -> String {
    format!(
        "{} {}->{}",
        NAMES[g.code[mv.from as usize] as usize],
        node_label(&g.b, mv.from),
        node_label(&g.b, mv.to)
    )
}

pub(crate) fn cause_name(c: Cause) -> &'static str {
    match c {
        Cause::PublicTactic => "公开战术失误",
        Cause::HiddenInfo => "隐藏信息偏差",
        Cause::OwnDecision => "自身决策聚合",
        Cause::PositionOrForce => "结构/力量退化",
        Cause::Outnumbered => "少打多/弱队友",
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arg_accepts_both_forms_and_default() {
        let a = vec!["--games".to_string(), "8".to_string(), "--seed=7".to_string()];
        assert_eq!(arg(&a, "--games", "2"), "8");
        assert_eq!(arg(&a, "--seed", "1"), "7");
        assert_eq!(arg(&a, "--missing", "d"), "d");
    }

    #[test]
    fn node_labels_use_camp_and_center_coordinates() {
        let b = Board::new(MapKind::Four);
        let n = b.camp_base[0] as u32;
        assert_eq!(node_label(&b, n), "N11");
        let center = (0..b.n).find(|&i| b.home[i] < 0).expect("centre node");
        assert!(node_label(&b, center as u32).starts_with("C("));
    }
}
