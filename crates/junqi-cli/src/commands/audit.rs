use std::sync::Arc;

use junqi_ai::*;
use junqi_core::*;

use crate::bots::*;
use crate::util::*;

#[derive(Default)]
struct AuditTotals {
    decisions: u32,
    plies: u32,
    significant: u32,
    causes: [u32; 5],
    cause_regret: [f64; 5],
    own_decision: u32,
    hidden_info: u32,
    public_tactic: u32,
    position_or_force: u32,
    outnumbered: u32,
    missed_known_flag: u32,
    missed_hidden_flag: u32,
    known_suicide: u32,
    last_line_miss: u32,
    public_threat_turns: u32,
    loss_last_engineer: u32,
    loss_last_bomb: u32,
    loss_guard_mine: u32,
    no_report: u32,
    regret_sum: f64,
    severe_200: u32,
    huge_1000: u32,
    terminal_swing: u32,
    one_vs_two: u32,
    weak_ally: u32,
    fewer_pieces_higher_top: u32,
    sig_hidden_target: u32,
    sig_hidden_target_lost: u32,
    sig_best_hidden_target: u32,
    sig_hidden_capture_after: u32,
    sig_hidden_flag_after: u32,
    sig_sample_outlier: u32,
    sig_target_enemy: [u32; 3],
    sig_target_empty: [u32; 3],
    sig_target_enemy_sampled_win_only: u32,
    winners: [u32; 2],
    draws: u32,
    weight_by_seat: [u32; 4],
    weight_causes: [[u32; 5]; 4],
}

/// Post-game audit: replay canonical games while recording both the true
/// open-information board and each bot's sampled decision report. Prints an
/// attribution for suspicious decisions and aggregate frequencies. The bots
/// never receive any of the true-board diagnostics.
pub(crate) fn audit_games(args: &[String]) {
    let games: u32 = num(args, "--games", 1);
    let seed0: u64 = num(args, "--seed", 101);
    let max_ply: u32 = num(args, "--max-ply", 400);
    let ka = arg(args, "--bot-a", "pimc");
    let kb = arg(args, "--bot-b", "pimc");
    let mut cfg = AuditCfg::default();
    cfg.true_depth = num(args, "--true-depth", cfg.true_depth);
    cfg.regret_threshold = num(args, "--regret", cfg.regret_threshold);
    cfg.pos_threshold = num(args, "--pos", cfg.pos_threshold);
    let show_all = args.iter().any(|a| a == "--all");
    let show_moves: usize = num(args, "--moves", 0);
    let only_ply: u32 = num(args, "--only-ply", 0);
    let w = Weights::default();
    let mut tot = AuditTotals::default();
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
            "===== audit game {} seed {}  N/S={} vs E/W={} =====",
            gi, seed, ka, kb
        );
        let mut ply = 0u32;
        while g.status == Status::Playing && ply < max_ply {
            let seat = g.turn;
            let team = g.teams[seat as usize];
            let ply_now = ply + 1;
            let mv = match bots[seat as usize].choose(&g, seat) {
                Some(m) => m,
                None => {
                    println!("  stopping ply {}: seat {} has no move", ply_now, seat);
                    break;
                }
            };
            let report = bots[seat as usize].decision_report();
            let aud = audit_move(&g, seat, mv, report.as_ref(), &cfg, &w);
            tot.decisions += 1;
            tot.weight_by_seat[seat as usize] += 1;
            tot.regret_sum += aud.true_regret.min(500.0) as f64;
            if aud.true_chosen.abs() > 100_000.0 || aud.true_best.abs() > 100_000.0 {
                tot.terminal_swing += 1;
            }
            if aud.true_regret >= cfg.regret_threshold {
                tot.significant += 1;
                if aud.true_regret >= 200.0 {
                    tot.severe_200 += 1;
                }
                if aud.true_regret >= 1000.0 {
                    tot.huge_1000 += 1;
                }
                if aud.one_vs_two {
                    tot.one_vs_two += 1;
                }
                if aud.weak_ally {
                    tot.weak_ally += 1;
                }
                if aud.fewer_pieces_higher_top {
                    tot.fewer_pieces_higher_top += 1;
                }
                if aud.chosen_hidden_target {
                    tot.sig_hidden_target += 1;
                    if aud.chosen_lost_piece {
                        tot.sig_hidden_target_lost += 1;
                    }
                }
                if aud.true_best_hidden_target {
                    tot.sig_best_hidden_target += 1;
                }
                if aud.hidden_capture_after {
                    tot.sig_hidden_capture_after += 1;
                }
                if aud.hidden_flag_threat_after {
                    tot.sig_hidden_flag_after += 1;
                }
                if let Some(o) = &aud.own {
                    let outlier = (o.chosen_max > 100_000.0
                        && o.chosen_mean < o.chosen_max * 0.5)
                        || (o.chosen_min < -100_000.0
                            && o.chosen_mean > o.chosen_min * 0.5);
                    if outlier {
                        tot.sig_sample_outlier += 1;
                    }
                    let bucket = if o.target.enemy == 0 {
                        0
                    } else if o.target.enemy == o.samples {
                        2
                    } else {
                        1
                    };
                    if aud.chosen_target_enemy {
                        tot.sig_target_enemy[bucket] += 1;
                        if o.target.enemy > 0
                            && o.target.win == o.target.enemy
                            && o.target.lose == 0
                            && o.target.trade == 0
                            && o.target.flag == 0
                        {
                            tot.sig_target_enemy_sampled_win_only += 1;
                        }
                    } else {
                        tot.sig_target_empty[bucket] += 1;
                    }
                }
            }
            if aud.own.is_none() {
                tot.no_report += 1;
            }
            for &c in &aud.causes {
                let idx = match c {
                    Cause::PublicTactic => 0,
                    Cause::HiddenInfo => 1,
                    Cause::OwnDecision => 2,
                    Cause::PositionOrForce => 3,
                    Cause::Outnumbered => 4,
                };
                tot.causes[idx] += 1;
                tot.cause_regret[idx] += aud.true_regret.min(500.0) as f64;
                tot.weight_causes[seat as usize][idx] += 1;
            }
            if aud.causes.contains(&Cause::PublicTactic) {
                tot.public_tactic += 1;
            }
            if aud.causes.contains(&Cause::HiddenInfo) {
                tot.hidden_info += 1;
            }
            if aud.causes.contains(&Cause::OwnDecision) {
                tot.own_decision += 1;
            }
            if aud.causes.contains(&Cause::PositionOrForce) {
                tot.position_or_force += 1;
            }
            if aud.causes.contains(&Cause::Outnumbered) {
                tot.outnumbered += 1;
            }
            if aud.missed_known_flag {
                tot.missed_known_flag += 1;
            }
            if aud.missed_hidden_flag {
                tot.missed_hidden_flag += 1;
            }
            if aud.known_suicide {
                tot.known_suicide += 1;
            }
            if aud.last_line_miss {
                tot.last_line_miss += 1;
            }
            if aud.threat_public {
                tot.public_threat_turns += 1;
            }
            if aud.loss_last_engineer {
                tot.loss_last_engineer += 1;
            }
            if aud.loss_last_bomb {
                tot.loss_last_bomb += 1;
            }
            if aud.loss_guard_mine {
                tot.loss_guard_mine += 1;
            }

            if (show_all || aud.suspicious()) && (only_ply == 0 || only_ply == ply_now) {
                let tag = if aud.suspicious() { "可疑" } else { "通常" };
                let causes: Vec<&str> = aud.causes.iter().map(|&c| cause_name(c)).collect();
                let cause_txt = if causes.is_empty() {
                    "-".to_string()
                } else {
                    causes.join("+")
                };
                println!(
                    "  ply {:>3} s{}(T{}) [{}] {} | 归因: {}",
                    ply_now,
                    seat,
                    team,
                    tag,
                    fmt_move(&g, mv),
                    cause_txt
                );
                println!(
                    "      真值: chosen {:+.1} best {:+.1} ({}), regret {:.1}",
                    aud.true_chosen,
                    aud.true_best,
                    fmt_move(&g, aud.true_best_mv),
                    aud.true_regret
                );
                if show_moves > 0 {
                    if let Some(r) = &report {
                        let mut ms: Vec<_> = r.moves.iter().collect();
                        ms.sort_by(|a, b| b.key.partial_cmp(&a.key).unwrap_or(std::cmp::Ordering::Equal));
                        for m in ms.into_iter().take(show_moves) {
                            println!(
                                "      自视着法: {} key {:+.1} mean {:+.1} min {:+.1} max {:+.1} 最优{}/{}",
                                fmt_move(&g, m.mv),
                                m.key,
                                m.mean,
                                m.min,
                                m.max,
                                m.best_count,
                                r.samples
                            );
                        }
                    }
                }
                if let Some(o) = &aud.own {
                    let alt = o
                        .best_alt
                        .as_ref()
                        .map(|(m, k, mean, min)| {
                            format!(
                                "{} key {:+.1} mean {:+.1} min {:+.1}",
                                fmt_move(&g, *m),
                                k,
                                mean,
                                min
                            )
                        })
                        .unwrap_or_else(|| "无".to_string());
                    println!(
                        "      自视目标: 空{} 敌{} (胜{} 负{} 兑{} 旗{} 其它{} 共{}样本)",
                        o.target.empty,
                        o.target.enemy,
                        o.target.win,
                        o.target.lose,
                        o.target.trade,
                        o.target.flag,
                        o.target.other,
                        o.samples
                    );
                    println!(
                        "      自视: n={} d={} chosen_key {:+.1} best_key {:+.1} mean {:+.1} min {:+.1} max {:+.1} 样本最优 {}/{} chosen_is_best={} best_alt: {}",
                        o.samples,
                        o.depth,
                        o.chosen_key,
                        o.best_key,
                        o.chosen_mean,
                        o.chosen_min,
                        o.chosen_max,
                        o.chosen_best_count,
                        o.samples,
                        o.chosen_is_best,
                        alt
                    );
                } else {
                    println!("      自视: 无决策报告（非采样搜索 bot）");
                }
                let own = team as usize;
                let opp = 1 - own;
                println!(
                    "      力量前: 我[{}] 敌[{}] | 对敌差: {}",
                    fmt_side(&aud.before[own]),
                    fmt_side(&aud.before[opp]),
                    fmt_edge(&aud.force_edge_before)
                );
                println!(
                    "      力量后: 我[{}] 敌[{}] | 对敌差: {}",
                    fmt_side(&aud.after[own]),
                    fmt_side(&aud.after[opp]),
                    fmt_edge(&aud.force_edge_after)
                );
                println!(
                    "      静态变化: 子料 {:+.1} 位置 {:+.1} 风险 {:+.1} 旗 {:+.1} 协同 {:+.1}",
                    aud.terms_delta.material,
                    aud.terms_delta.position,
                    aud.terms_delta.risk,
                    aud.terms_delta.flag,
                    aud.terms_delta.coop
                );
                let mut events: Vec<String> = Vec::new();
                if aud.can_capture_flag {
                    events.push(format!(
                        "可扛旗={} 走扛旗={} 漏已知旗={} 漏隐藏旗={}",
                        aud.can_capture_flag,
                        aud.chosen_captures_flag,
                        aud.missed_known_flag,
                        aud.missed_hidden_flag
                    ));
                }
                if aud.known_suicide {
                    events.push("公开已知送死".to_string());
                }
                if !aud.threats_before.is_empty() {
                    events.push(format!(
                        "旗威胁={} 有解围={} 公开威胁子={} 最后防线漏防={}",
                        aud.threats_before.len(),
                        aud.defenses.len(),
                        aud.threat_public,
                        aud.last_line_miss
                    ));
                }
                if aud.loss_last_engineer {
                    events.push("丢最后工兵".to_string());
                }
                if aud.loss_last_bomb {
                    events.push("丢最后炸弹".to_string());
                }
                if aud.loss_guard_mine {
                    events.push("丢旗旁雷".to_string());
                }
                if aud.one_vs_two {
                    events.push("1v2/席位劣势".to_string());
                }
                if aud.weak_ally {
                    events.push("弱队友".to_string());
                }
                if aud.fewer_pieces_higher_top {
                    events.push("子数少但顶子大".to_string());
                }
                if aud.chosen_hidden_target {
                    events.push("打未知军衔敌子".to_string());
                }
                if aud.chosen_lost_piece {
                    events.push("己方减子".to_string());
                }
                if aud.chosen_took_piece {
                    events.push("吃子".to_string());
                }
                if aud.true_best_hidden_target {
                    events.push("真值最优也打未知军衔敌子".to_string());
                }
                if aud.hidden_capture_after {
                    events.push("走后有未知敌子可吃我".to_string());
                }
                if aud.hidden_flag_threat_after {
                    events.push("走后有未知敌子威胁旗".to_string());
                }
                if let Some(o) = &aud.own {
                    let outlier = (o.chosen_max > 100_000.0
                        && o.chosen_mean < o.chosen_max * 0.5)
                        || (o.chosen_min < -100_000.0
                            && o.chosen_mean > o.chosen_min * 0.5);
                    if outlier {
                        events.push("采样极值主导".to_string());
                    }
                }
                if !events.is_empty() {
                    println!("      事件: {}", events.join("; "));
                }
            }
            let _ = g.apply(mv);
            ply += 1;
        }
        tot.plies += ply;
        if g.status == Status::Playing {
            println!("  stopped at ply {} (playing)", ply);
        } else if let Status::Finished { winner } = g.status {
            tot.winners[winner as usize] += 1;
            println!("  finished: winner team {}", winner);
        } else {
            tot.draws += 1;
            println!("  finished: draw");
        }
    }
    println!(
        "=== audit summary: {} decisions over {} plies; sig(regret>={:.0})={}; severe>=200={} huge>=1000={} terminal_swing={}; avg_regret(cap500)={:.1}; no_report={}; winners T0/T1={}/{} draws={} ===",
        tot.decisions,
        tot.plies,
        cfg.regret_threshold,
        tot.significant,
        tot.severe_200,
        tot.huge_1000,
        tot.terminal_swing,
        tot.regret_sum / tot.decisions.max(1) as f64,
        tot.no_report,
        tot.winners[0],
        tot.winners[1],
        tot.draws
    );
    let names = [
        "公开战术失误",
        "隐藏信息偏差",
        "自身决策聚合",
        "结构/力量退化",
        "少打多/弱队友",
    ];
    for i in 0..5 {
        println!(
            "  {:<12} count={:<5} avg_regret(cap500)={:.1}",
            names[i],
            tot.causes[i],
            tot.cause_regret[i] / tot.causes[i].max(1) as f64
        );
    }
    println!(
        "  sig context: one_vs_two={} weak_ally={} fewer_pieces_higher_top={}",
        tot.one_vs_two, tot.weak_ally, tot.fewer_pieces_higher_top
    );
    println!(
        "  sig hidden detail: hidden_target={} hidden_target_lost={} best_hidden_target={} hidden_capture_after={} hidden_flag_after={} sample_outlier={}",
        tot.sig_hidden_target,
        tot.sig_hidden_target_lost,
        tot.sig_best_hidden_target,
        tot.sig_hidden_capture_after,
        tot.sig_hidden_flag_after,
        tot.sig_sample_outlier
    );
    println!(
        "  sig target samples (0 / partial / all enemy): true_enemy={:?} true_not_enemy={:?} enemy_and_sampled_win_only={}",
        tot.sig_target_enemy, tot.sig_target_empty, tot.sig_target_enemy_sampled_win_only
    );
    println!(
        "  public={} hidden={} own={} position_force={} outnumbered={}",
        tot.public_tactic,
        tot.hidden_info,
        tot.own_decision,
        tot.position_or_force,
        tot.outnumbered
    );
    println!(
        "  events: missed_known_flag={} missed_hidden_flag={} known_suicide={} last_line_miss={} public_threat_turns={}",
        tot.missed_known_flag,
        tot.missed_hidden_flag,
        tot.known_suicide,
        tot.last_line_miss,
        tot.public_threat_turns
    );
    println!(
        "  resources: loss_last_engineer={} loss_last_bomb={} loss_guard_mine={}",
        tot.loss_last_engineer, tot.loss_last_bomb, tot.loss_guard_mine
    );
    println!(
        "  by seat: decisions={:?} causes={:?}",
        tot.weight_by_seat, tot.weight_causes
    );
}

