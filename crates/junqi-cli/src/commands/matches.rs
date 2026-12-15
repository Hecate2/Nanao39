
use junqi_ai::*;
use junqi_core::*;

use crate::bots::*;
use crate::util::*;

pub(crate) fn match_pair(args: &[String]) {
    let games: u32 = num(args, "--games", 8);
    let map = MapKind::parse(&arg(args, "--map", "two")).expect("bad map");
    let vis = Visibility::parse(&arg(args, "--vis", "dark")).expect("bad vis");
    let ka = arg(args, "--a", "greedy");
    let kb = arg(args, "--b", "pimc");
    // Replication: repeat a headline match with another independent seed.
    // Without --seed the historical defaults are kept so old tables reproduce
    // bit for bit.
    let (sa, sb, arena) = match args.iter().position(|x| x == "--seed") {
        Some(i) => {
            let s: u64 = args.get(i + 1).and_then(|v| v.parse().ok()).expect("--seed");
            (s, s ^ 6, s)
        }
        None => (3, 9, 4242),
    };
    let mut a = make(&ka, sa);
    let mut b = make(&kb, sb);
    let st = match_bots(a.as_mut(), b.as_mut(), map, vis, games, arena, 400);
    println!(
        "{} vs {}  map={} vis={}  score {:.2}  (+{} ={} -{})  {:>6.1} vs {:>6.1} ms  avg {} plies",
        ka,
        kb,
        map.name(),
        vis.name(),
        st.score_a(),
        st.a_wins,
        st.draws,
        st.b_wins,
        st.ms_a,
        st.ms_b,
        st.plies / st.games.max(1)
    );
    println!(
        "  ends: flag {} wipe {} draw {} maxply {}",
        st.flag_wins,
        st.wipes,
        st.draws,
        st.maxply
    );
}

/// Four seat match: team A on north+south, team B on east+west.
pub(crate) fn team_match(args: &[String]) {
    let games: u32 = num(args, "--games", 6);
    let vis = Visibility::parse(&arg(args, "--vis", "dark")).expect("bad vis");
    let ka = arg(args, "--a", "pimc");
    let kb = arg(args, "--b", "greedy");
    let seed: u64 = num(args, "--seed", 900u64);
    let (mut aw, mut bw, mut dr) = (0u32, 0u32, 0u32);
    let mut ms = 0.0f64;
    for i in 0..games {
        let mut s0 = make(&ka, seed + 100 + i as u64);
        let mut s1 = make(&kb, seed + 200 + i as u64);
        let mut s2 = make(&ka, seed + 300 + i as u64);
        let mut s3 = make(&kb, seed + 400 + i as u64);
        let r = junqi_ai::arena::play_game4(
            s0.as_mut(),
            s1.as_mut(),
            s2.as_mut(),
            s3.as_mut(),
            vis,
            seed + i as u64 * 17,
            400,
        );
        ms += r.ms_a;
        match r.winner {
            Some(0) => aw += 1,
            Some(1) => bw += 1,
            _ => dr += 1,
        }
    }
    println!(
        "team match: north+south {} vs east+west {}  ({} games, vis={})  wins {} - {} draws {}  avg {:.1} ms/move",
        ka,
        kb,
        games,
        vis.name(),
        aw,
        bw,
        dr,
        ms / games.max(1) as f64
    );
}

