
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
    let jobs: usize = num(args, "--jobs", 1usize).max(1);
    let st = if jobs <= 1 || games <= 2 {
        let mut a = make(&ka, sa);
        let mut b = make(&kb, sb);
        match_bots(a.as_mut(), b.as_mut(), map, vis, games, arena, 400)
    } else {
        // Independent pairs in parallel. Each pair builds fresh bots from
        // deterministic seeds; the aggregate is the same regardless of the
        // order the workers finish in.
        let pairs = games.div_ceil(2) as usize;
        let next = std::sync::atomic::AtomicUsize::new(0);
        let parts: Vec<MatchStats> = std::thread::scope(|sc| {
            let mut hs = Vec::new();
            for _ in 0..jobs.min(pairs) {
                let next = &next;
                let ka = ka.as_str();
                let kb = kb.as_str();
                hs.push(sc.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let p = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if p >= pairs {
                            break;
                        }
                        let seed = arena.wrapping_add(p as u64 * 7919);
                        let mut a = make(ka, sa.wrapping_add(p as u64 * 0x9E37_79B9_7F4A_7C15));
                        let mut b = make(kb, sb.wrapping_add(p as u64 * 0x9E37_79B9_7F4A_7C15));
                        let want = if p == pairs - 1 && games % 2 == 1 {
                            1
                        } else {
                            2
                        };
                        local.push(match_bots(a.as_mut(), b.as_mut(), map, vis, want, seed, 400));
                    }
                    local
                }));
            }
            hs.into_iter().map(|h| h.join().expect("match worker")).flatten().collect()
        });
        let mut st = MatchStats::default();
        for p in parts {
            st.ms_a = (st.ms_a * st.games as f64 + p.ms_a * p.games as f64) / (st.games + p.games) as f64;
            st.ms_b = (st.ms_b * st.games as f64 + p.ms_b * p.games as f64) / (st.games + p.games) as f64;
            st.games += p.games;
            st.a_wins += p.a_wins;
            st.b_wins += p.b_wins;
            st.draws += p.draws;
            st.plies += p.plies;
            st.flag_wins += p.flag_wins;
            st.wipes += p.wipes;
            st.maxply += p.maxply;
        }
        st
    };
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
    // A four-player decision uses one thread per sampled world (4 by default),
    // so one game leaves most of a many-core machine idle. `--jobs` runs
    // independent games concurrently; seeds are per game, so results are
    // identical to a serial run.
    let jobs: usize = num(args, "--jobs", 1usize).max(1).min(games.max(1) as usize);
    // Team 0 (north+south) moves first every round and wins ~0.548 of mirror
    // games (800 greedy mirrors: 0.549/0.541). `--fair` pairs each game with
    // the same seed and layouts but the two teams swapped, so side bias and
    // layout luck cancel instead of inflating A's score by ~0.05.
    let fair = args.iter().any(|a| a == "--fair");
    let play_one = |i: u32| -> (Option<bool>, f64) {
        let pair = if fair { i / 2 } else { i };
        let swapped = fair && i % 2 == 1;
        let (mut s0, mut s1, mut s2, mut s3) = if swapped {
            (
                make(&kb, seed + 100 + pair as u64),
                make(&ka, seed + 200 + pair as u64),
                make(&kb, seed + 300 + pair as u64),
                make(&ka, seed + 400 + pair as u64),
            )
        } else {
            (
                make(&ka, seed + 100 + pair as u64),
                make(&kb, seed + 200 + pair as u64),
                make(&ka, seed + 300 + pair as u64),
                make(&kb, seed + 400 + pair as u64),
            )
        };
        let r = junqi_ai::arena::play_game4(
            s0.as_mut(),
            s1.as_mut(),
            s2.as_mut(),
            s3.as_mut(),
            vis,
            seed + pair as u64 * 17,
            400,
        );
        // Winner is a team index (0 = seats 0+2, 1 = seats 1+3).
        let a_won = if swapped {
            r.winner.map(|w| w == 1)
        } else {
            r.winner.map(|w| w == 0)
        };
        (a_won, r.ms_a)
    };
    let results: Vec<(Option<bool>, f64)> = if jobs <= 1 {
        (0..games).map(play_one).collect()
    } else {
        // Pull-queue workers: every slot immediately takes the next game when
        // it finishes, instead of waiting on the oldest game in index order.
        let next = std::sync::atomic::AtomicU32::new(0);
        let parts: Vec<Vec<(u32, Option<bool>, f64)>> = std::thread::scope(|sc| {
            let mut hs = Vec::with_capacity(jobs);
            for _ in 0..jobs {
                let next = &next;
                let f = &play_one;
                hs.push(sc.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= games {
                            break;
                        }
                        let (w, ms) = f(i);
                        local.push((i, w, ms));
                    }
                    local
                }));
            }
            hs.into_iter()
                .map(|h| h.join().expect("team game worker"))
                .collect()
        });
        let mut merged: Vec<(u32, Option<bool>, f64)> =
            parts.into_iter().flatten().collect();
        merged.sort_by_key(|(idx, _, _)| *idx);
        merged.into_iter().map(|(_, w, ms)| (w, ms)).collect()
    };
    let (mut aw, mut bw, mut dr) = (0u32, 0u32, 0u32);
    let mut ms = 0.0f64;
    for (w, m) in results {
        ms += m;
        match w {
            Some(true) => aw += 1,
            Some(false) => bw += 1,
            None => dr += 1,
        }
    }
    println!(
        "team match: {} vs {}  ({} games, vis={}, jobs={}{})  A wins {} - B wins {} draws {}  score {:.3}  avg {:.1} ms/move",
        ka,
        kb,
        games,
        vis.name(),
        jobs,
        if fair { ", fair" } else { "" },
        aw,
        bw,
        dr,
        (aw as f32 + 0.5 * dr as f32) / games.max(1) as f32,
        ms / games.max(1) as f64
    );
}

