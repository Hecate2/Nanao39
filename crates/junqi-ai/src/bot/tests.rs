    use super::*;
    use std::sync::Arc;

    fn game() -> Game {
        let b = Arc::new(Board::new(MapKind::Two));
        Game::with_seats(b, Visibility::All, [true, false, true, false])
    }

    #[test]
    fn bot_takes_the_flag() {
        let mut g = game();
        let flag = g.b.hq[2][0];
        let adj = g.b.node(2, 5, 2);
        g.force_place(2, flag, FLAG);
        // The opponent needs a mobile piece, or any move ends the game by
        // "no legal move" before the flag matters.
        g.force_place(2, g.b.node(2, 1, 1), ENG);
        g.force_place(0, adj, ENG);
        g.turn = 0;
        for depth in [1u32, 2, 3] {
            let mut bot = PimcBot::new(1, Weights::default(), depth, 2);
            let mv = bot.choose(&g, 0).expect("a move");
            assert_eq!(mv.to, flag, "depth {} picks {:?}", depth, mv);
        }
    }

    #[test]
    fn bot_avoids_a_losing_trade() {
        // Our 司令 can take an enemy 排长, but an enemy 司令 recaptures it.
        let mut g = game();
        let plt = g.b.node(2, 5, 2);
        let cic = g.b.node(2, 4, 2);
        let ours = g.b.node(2, 5, 1);
        g.force_place(2, plt, PLT);
        g.force_place(2, cic, CIC);
        g.force_place(0, ours, CIC);
        g.turn = 0;
        for depth in [2u32, 3] {
            let mut bot = PimcBot::new(1, Weights::default(), depth, 4);
            let mv = bot.choose(&g, 0).expect("a move");
            assert_ne!(mv.to, plt, "depth {} eats the bait {:?}", depth, mv);
        }
    }

    #[test]
    fn default_layout_guards_the_flag_on_the_two_player_map() {
        let two = Board::new(MapKind::Two);
        let mut bot = PimcBot::new(7, Weights::default(), 2, 4);
        assert!(bot.auto_defensive);
        let l = bot.layout(&two, 0, &mut Rng::new(3));
        assert!(validate(&two, 0, &l).is_ok());
        let flag = l.iter().find(|&&(_, c)| c == FLAG).unwrap().0;
        let guards = two.road[flag as usize]
            .iter()
            .filter(|&&n| {
                l.iter()
                    .any(|&(m, c)| m == n && (c == MINE || c == BOMB))
            })
            .count();
        assert!(guards >= 2, "flag has {} guards", guards);
    }

    #[test]
    fn auto_defensive_applies_to_the_four_player_map() {
        let four = Board::new(MapKind::Four);
        let mut a = PimcBot::new(7, Weights::default(), 2, 4);
        let l = a.layout(&four, 0, &mut Rng::new(5));
        assert!(validate(&four, 0, &l).is_ok());
        for &(n, c) in &l {
            if matches!(c, CIC | ARM) {
                assert_eq!(four.local_row(n), 1);
            }
            if matches!(c, DIV | BRG) {
                assert!(four.local_row(n) <= 2);
            }
        }
    }

    #[test]
    fn clipped_mean_caps_terminal_sample_scores() {
        let mean = Decide::Mean;
        let clipped = Decide::ClippedMean(2000);
        for (v, expect) in [(1_000_000.0, 2000.0), (-999_781.0, -2000.0), (35.0, 35.0)] {
            assert_eq!(mean.sample_score(v), v);
            assert_eq!(clipped.sample_score(v), expect);
        }
        let mut g = game();
        let plt = g.b.node(2, 5, 2);
        let cic = g.b.node(2, 4, 2);
        let ours = g.b.node(2, 5, 1);
        g.force_place(2, plt, PLT);
        g.force_place(2, cic, CIC);
        g.force_place(0, ours, CIC);
        g.turn = 0;
        let mut bot = PimcBot::new(1, Weights::default(), 2, 4);
        bot.decide = clipped;
        let mv = bot.choose(&g, 0).expect("a move");
        let r = bot.decision_report().expect("decision report");
        assert_eq!(r.chosen, mv);
        let chosen = r.moves.iter().find(|m| m.mv == mv).unwrap();
        assert!((chosen.key - r.chosen_key).abs() < 0.001);
    }

    #[test]
    fn decision_report_matches_the_chosen_move_and_samples() {
        let mut g = game();
        let plt = g.b.node(2, 5, 2);
        let cic = g.b.node(2, 4, 2);
        let ours = g.b.node(2, 5, 1);
        g.force_place(2, plt, PLT);
        g.force_place(2, cic, CIC);
        g.force_place(0, ours, CIC);
        g.turn = 0;
        let mut bot = PimcBot::new(1, Weights::default(), 2, 4);
        let mv = bot.choose(&g, 0).expect("a move");
        let r = bot.decision_report().expect("sampled bots report their decision");
        assert_eq!(r.seat, 0);
        assert_eq!(r.depth, 2);
        assert_eq!(r.samples, 4);
        assert_eq!(r.chosen, mv);
        assert_eq!(r.moves.len(), g.moves_for(0).len());
        let chosen = r
            .moves
            .iter()
            .find(|m| m.mv.from == mv.from && m.mv.to == mv.to)
            .expect("chosen move in report");
        assert!((chosen.key - r.chosen_key).abs() < 0.001);
        assert_eq!(chosen.best_count, r.chosen_best_count);
        let max_key = r
            .moves
            .iter()
            .map(|m| m.key)
            .fold(f32::NEG_INFINITY, f32::max);
        assert!((r.best_key - max_key).abs() < 0.001);
        let t = r.target;
        assert_eq!(
            t.empty + t.enemy + t.other,
            r.samples,
            "every sampled world classifies the target once"
        );
        assert!(t.enemy >= t.win + t.lose + t.trade + t.flag);
    }

    #[test]
    fn deeper_search_sees_a_capture() {
        // One ply sees the pawn; two plies see that taking it loses the 司令.
        let mut g = game();
        let plt = g.b.node(2, 5, 2);
        let cic = g.b.node(2, 4, 2);
        let ours = g.b.node(2, 5, 1);
        g.force_place(2, plt, PLT);
        g.force_place(2, cic, CIC);
        g.force_place(0, ours, ARM);
        g.turn = 0;
        let mut shallow = PimcBot::new(1, Weights::default(), 1, 1);
        assert_eq!(shallow.choose(&g, 0).unwrap().to, plt, "one ply takes it");
    }
