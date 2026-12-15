use std::sync::Arc;

use junqi_ai::*;
use junqi_core::*;

use crate::bots::*;
use crate::util::*;

/// Play a full-visibility four-player game with dark-information bots and
/// print the true move log, flag captures and immediate flag threats. This is
/// an observation/explanation aid: the bots still only see their own seat.
pub(crate) fn review(args: &[String]) {
    let games: u32 = num(args, "--games", 1);
    let seed0: u64 = num(args, "--seed", 101);
    let max_ply: u32 = num(args, "--max-ply", 400);
    let ka = arg(args, "--bot-a", "pimc");
    let kb = arg(args, "--bot-b", "pimc");
    let why = args.iter().any(|a| a == "--why");
    let mut known_suicides = 0u32;
    let mut lost_attacks = 0u32;
    let mut plies = 0u32;
    let mut missed_flags = 0u32;
    let mut threat_turns = 0u32;
    let mut forced_turns = 0u32;
    let mut def_avail_turns = 0u32;
    let mut def_taken_turns = 0u32;
    let mut ally_avail_turns = 0u32;
    let mut ally_taken_turns = 0u32;
    let mut real_misses = 0u32;
    for gi in 0..games {
        let seed = seed0 + gi as u64 * 17;
        let board = Arc::new(Board::new(MapKind::Four));
        let mut g = Game::with_seats(board.clone(), Visibility::Dark, [true; 4]);
        let kinds = [ka.as_str(), kb.as_str(), ka.as_str(), kb.as_str()];
        let mut bots: Vec<Box<dyn Bot>> = (0..4)
            .map(|p| make(kinds[p], seed + 100 * p as u64))
            .collect();
        for p in 0..4usize {
            let mut rng = Rng::new(seed ^ (p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let l = bots[p].layout(&board, p as u8, &mut rng);
            for (n, c) in l {
                g.force_place(p as u8, n, c);
            }
        }
        println!(
            "===== game {} seed {}  N/S={} vs E/W={} =====",
            gi, seed, ka, kb
        );
        for p in 0..4u8 {
            let flag = (0..g.b.n).find(|&i| g.owner[i] == p && g.code[i] == FLAG);
            if let Some(f) = flag {
                println!(
                    "  seat {} (team {}) flag {}",
                    p,
                    g.teams[p as usize],
                    node_label(&g.b, f as u32)
                );
            }
        }
        let mut ply = 0u32;
        let mut wrng = Rng::new(seed ^ 0xA5A5_5A5A_1234_5678);
        while g.status == Status::Playing && ply < max_ply {
            let seat = g.turn;
            let team = g.teams[seat as usize];
            let before_threats = team_flag_threats(&g, team);
            let defenses = if before_threats.is_empty() {
                Vec::new()
            } else {
                team_defenses(&g, seat)
            };
            let ally_threat = before_threats.iter().any(|&(_, vic, _)| vic != seat);
            let can_take_flag = flag_captures(&g, seat);
            let mv = match bots[seat as usize].choose(&g, seat) {
                Some(m) => m,
                None => {
                    println!("  seat {} has no move", seat);
                    break;
                }
            };
            let piece = g.code[mv.from as usize];
            let took_flag = can_take_flag
                .iter()
                .any(|m| m.from == mv.from && m.to == mv.to);
            let missed_flag = !can_take_flag.is_empty() && !took_flag;
            let defended = defenses.iter().any(|m| m.from == mv.from && m.to == mv.to);
            let mut real_miss = false;
            if !before_threats.is_empty() && !defenses.is_empty() && !defended && !took_flag {
                let mut c = g.clone_light();
                c.turn = seat;
                c.apply(mv);
                real_miss = team_flag_threats(&c, team)
                    .iter()
                    .any(|&(att, _, _)| !team_turn_before(&g, seat, att));
            }
            if missed_flag {
                missed_flags += 1;
            }
            if real_miss {
                real_misses += 1;
            }
            if !before_threats.is_empty() {
                threat_turns += 1;
                if defenses.is_empty() {
                    forced_turns += 1;
                } else {
                    def_avail_turns += 1;
                    if ally_threat {
                        ally_avail_turns += 1;
                    }
                    if defended || took_flag {
                        def_taken_turns += 1;
                        if ally_threat {
                            ally_taken_turns += 1;
                        }
                    }
                }
                let desc: Vec<String> = before_threats
                    .iter()
                    .map(|&(att, vic, m)| {
                        let known = g.visible(seat, m.from as usize) == g.code[m.from as usize];
                        format!(
                            "seat {} 军旗<-s{}({}) {}@{}",
                            vic,
                            att,
                            if known { "威胁子已知" } else { "威胁子未知" },
                            NAMES[g.code[m.from as usize] as usize],
                            node_label(&g.b, m.from)
                        )
                    })
                    .collect();
                println!("    [告急] 行动前 {}；真实可解围着法 {} 个", desc.join("; "), defenses.len());
                let show: Vec<String> = defenses
                    .iter()
                    .take(3)
                    .map(|m| format!("{} {}->{}", NAMES[g.code[m.from as usize] as usize], node_label(&g.b, m.from), node_label(&g.b, m.to)))
                    .collect();
                if defenses.is_empty() {
                    println!("    [防守] 没有着法能立即解除威胁");
                } else if defended || took_flag {
                    println!("    [防守] 走了可解围着法: {}", show.join(", "));
                } else if real_miss {
                    println!("    !!! [漏防] 有 {} 个可解围着法却走别的: {}", defenses.len(), show.join(", "));
                } else {
                    println!("    [待援] 未立即解围，但我方后续回合仍可补防: {}", show.join(", "));
                }
            }
            let enemy_there = g.owner[mv.to as usize] != NOBODY
                && g.teams[g.owner[mv.to as usize] as usize] != team;
            let target_floor = if enemy_there { g.rank_floor(seat, mv.to) } else { 0 };
            let target_known = g.visible(seat, mv.to as usize);
            if enemy_there {
                let dead = if target_known == MINE {
                    piece != ENG
                } else if target_known == FLAG {
                    false
                } else {
                    piece != BOMB && rank(piece) > 0 && target_floor > rank(piece)
                };
                if dead {
                    known_suicides += 1;
                    println!(
                        "    !!! [已知送死] 我方{}打公开信息已知更强的目标格（至少{}）",
                        NAMES[piece as usize],
                        if target_known == MINE { "地雷".to_string() } else { NAMES[(target_floor + 3) as usize].to_string() }
                    );
                }
            }
            if why {
                let ex = junqi_ai::explain(&g, seat, mv, &Weights::default(), 6, &mut wrng);
                for l in ex.lines() {
                    println!("      · {}", l);
                }
            }
            let h = g.apply(mv);
            plies += 1;
            if h.fight == Fight::DefenderWins {
                lost_attacks += 1;
            }
            let res = match h.fight {
                Fight::Moved => String::new(),
                Fight::AttackerWins => format!("吃掉 {}@{}", NAMES[h.def as usize], node_label(&g.b, mv.to)),
                Fight::DefenderWins => format!("撞死在 {}（对方 {} 存活）", NAMES[h.def as usize], NAMES[h.def as usize]),
                Fight::BothDie => format!("与 {} 同归于尽", NAMES[h.def as usize]),
                Fight::FlagTaken => format!("扛走军旗！淘汰 seat {}", h.def_owner),
            };
            println!(
                "{:>3} s{}(T{}) {} {}->{}  {}",
                ply + 1,
                seat,
                g.teams[seat as usize],
                NAMES[piece as usize],
                node_label(&g.b, mv.from),
                node_label(&g.b, mv.to),
                res
            );
            if missed_flag {
                println!(
                    "    !!! 可以直接扛旗却走了别的着法（可扛: {}）",
                    can_take_flag
                        .iter()
                        .map(|m| format!("{}({})->{}", NAMES[g.code[m.from as usize] as usize], node_label(&g.b, m.from), node_label(&g.b, m.to)))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
            }
            if g.status != Status::Playing {
                if let Status::Finished { winner } = g.status {
                    println!("  finished: winner team {}", winner);
                } else {
                    println!("  finished: draw");
                }
                break;
            }
            // Immediate flag threats after the move.
            let mut threats: Vec<(u8, u8, Mv)> = Vec::new();
            for p in 0..4u8 {
                for m in flag_captures(&g, p) {
                    let victim = g.owner[m.to as usize];
                    if victim != NOBODY {
                        threats.push((p, victim, m));
                    }
                }
            }
            for (att, vic, m) in &threats {
                println!(
                    "    [威胁] seat {}(T{}) 军旗可被 seat {}(T{}) 立即扛走: {}@{}->{}",
                    vic,
                    g.teams[*vic as usize],
                    att,
                    g.teams[*att as usize],
                    NAMES[g.code[m.from as usize] as usize],
                    node_label(&g.b, m.from),
                    node_label(&g.b, m.to)
                );
            }
            ply += 1;
        }
        if g.status == Status::Playing {
            println!("  stopped at ply {} (playing)", ply);
        }
    }
    println!(
        "summary: {} games, {} plies, {} lost attacks, {} known-suicidal attacks, {} missed immediate flag captures; \
threat turns {} (answerable {}, answered {}, last-line skipped {}) forced {}; ally-flag turns answerable {}, answered {}",
        games,
        plies,
        lost_attacks,
        known_suicides,
        missed_flags,
        threat_turns,
        def_avail_turns,
        def_taken_turns,
        real_misses,
        forced_turns,
        ally_avail_turns,
        ally_taken_turns
    );
}

