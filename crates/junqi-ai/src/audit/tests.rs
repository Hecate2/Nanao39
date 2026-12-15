use super::*;
use crate::bot::DecisionReport;
use crate::eval::Weights;
use junqi_core::*;


    fn profile_test_game() -> Game {
        let b = std::sync::Arc::new(Board::new(MapKind::Four));
        let mut g = Game::with_seats(b, Visibility::Dark, [true; 4]);
        // Put minimal pieces directly to test counting, not legality of setup.
        let flag0 = g.b.hq[0][0];
        g.force_place(0, flag0, FLAG);
        let adj = g.b.road[flag0 as usize][0];
        g.force_place(0, adj, MINE);
        let other = (0..g.b.n).find(|&i| g.owner[i] == NOBODY).unwrap() as u32;
        g.force_place(0, other, CIC);
        let other2 = (0..g.b.n).find(|&i| g.owner[i] == NOBODY).unwrap() as u32;
        g.force_place(0, other2, ENG);
        g
    }

    #[test]
    fn profile_counts_roles_and_guard_mines() {
        let g = profile_test_game();
        let p = side_profile(&g, 0, &Weights::default());
        assert_eq!(p.seats_alive, 1);
        assert_eq!(p.pieces, 4);
        assert_eq!(p.mobile, 2);
        assert_eq!(p.big, 1);
        assert_eq!(p.top, 9);
        assert_eq!(p.engineers, 1);
        assert_eq!(p.mines, 1);
        assert_eq!(p.flag_guards, 1, "mine next to flag counts as guard");
        let e = edge(&p, &SideProfile::default());
        assert_eq!(e.pieces, 4);
        assert_eq!(e.seats, 1);
    }

    fn flag_capture_game(vis: Visibility) -> (Game, u32) {
        let b = std::sync::Arc::new(Board::new(MapKind::Two));
        let mut g = Game::with_seats(b, vis, [true, false, true, false]);
        let flag = g.b.hq[2][0];
        let adj = g.b.node(2, 5, 2);
        g.force_place(2, flag, FLAG);
        g.force_place(2, g.b.node(2, 1, 1), ENG);
        g.force_place(0, adj, ENG);
        g.force_place(0, g.b.node(0, 1, 1), PLT);
        g.turn = 0;
        (g, flag)
    }

    fn report_for(chosen: Mv, other: Mv, chosen_key: f32, best_key: f32) -> DecisionReport {
        let eval = |mv: Mv, key: f32| crate::bot::MoveEval {
            mv,
            key,
            mean: key,
            min: key,
            max: key,
            best_count: 1,
        };
        DecisionReport {
            seat: 0,
            samples: 2,
            depth: 3,
            moves: vec![eval(chosen, chosen_key), eval(other, best_key)],
            chosen,
            chosen_key,
            best_key,
            chosen_best_count: 1,
            target: Default::default(),
        }
    }

    #[test]
    fn known_flag_skip_is_not_public_tactic_when_own_view_rejects_it() {
        let (g, flag) = flag_capture_game(Visibility::All);
        let mv = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.to != flag)
            .expect("a non-capture move");
        let cap = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.to == flag)
            .expect("flag capture available");
        let report = report_for(mv, cap, -5.0, -5.0);
        let cfg = AuditCfg {
            regret_threshold: 1.0,
            ..AuditCfg::default()
        };
        let a = audit_move(&g, 0, mv, Some(&report), &cfg, &Weights::default());
        assert!(a.missed_known_flag);
        assert!(a.true_regret > 40.0, "skipping a winning capture costs {}", a.true_regret);
        assert_eq!(a.causes, vec![Cause::HiddenInfo]);
        assert!(!a.causes.contains(&Cause::PublicTactic));
    }

    #[test]
    fn own_decision_is_separated_from_hidden_information() {
        let (g, flag) = flag_capture_game(Visibility::All);
        let mv = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.to != flag)
            .expect("a non-capture move");
        let cap = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.to == flag)
            .expect("flag capture available");
        let report = report_for(mv, cap, -15.0, -5.0);
        let cfg = AuditCfg {
            regret_threshold: 1.0,
            ..AuditCfg::default()
        };
        let a = audit_move(&g, 0, mv, Some(&report), &cfg, &Weights::default());
        assert_eq!(a.causes, vec![Cause::OwnDecision]);
    }

    #[test]
    fn known_suicidal_attack_is_a_public_tactic() {
        let b = std::sync::Arc::new(Board::new(MapKind::Two));
        let mut g = Game::with_seats(b, Visibility::All, [true, false, true, false]);
        let target = g.b.node(2, 5, 2);
        let from = g.b.node(2, 5, 1);
        g.force_place(2, target, CIC);
        g.force_place(0, from, PLT);
        g.force_place(0, g.b.node(0, 5, 1), PLT);
        g.turn = 0;
        let mv = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.from == from && m.to == target)
            .expect("attack move");
        let cfg = AuditCfg {
            regret_threshold: 1.0,
            ..AuditCfg::default()
        };
        let a = audit_move(&g, 0, mv, None, &cfg, &Weights::default());
        assert!(a.known_suicide);
        assert!(a.true_regret >= 1.0, "regret {}", a.true_regret);
        assert!(a.causes.contains(&Cause::PublicTactic), "{:?}", a.causes);
        assert!(!a.causes.contains(&Cause::HiddenInfo));
        assert!(!a.causes.contains(&Cause::OwnDecision));
    }

    #[test]
    fn terminal_flag_capture_has_no_structural_warning() {
        let (g, flag) = flag_capture_game(Visibility::All);
        let mv = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.to == flag)
            .expect("flag capture");
        let cfg = AuditCfg {
            regret_threshold: 1.0,
            ..AuditCfg::default()
        };
        let a = audit_move(&g, 0, mv, None, &cfg, &Weights::default());
        assert!(a.chosen_captures_flag);
        assert!(!a.loss_guard_mine && !a.loss_last_engineer && !a.loss_last_bomb);
        assert!(!a.suspicious(), "unexpected causes {:?}", a.causes);
    }

    #[test]
    fn flag_threat_and_defense_helpers_agree() {
        let b = std::sync::Arc::new(Board::new(MapKind::Four));
        let mut g = Game::with_seats(b, Visibility::Dark, [true; 4]);
        let flag = g.b.hq[0][0];
        g.force_place(0, flag, FLAG);
        // Enemy engineer adjacent to the flag: legal immediate capture.
        let nb = g.b.road[flag as usize][0];
        g.force_place(1, nb, ENG);
        g.turn = 0;
        let threats = team_flag_threats(&g, 0);
        assert!(!threats.is_empty());
        assert_eq!(threats[0].0, 1);
        assert!(flag_captures(&g, 1).iter().any(|m| m.to == flag));
    }
