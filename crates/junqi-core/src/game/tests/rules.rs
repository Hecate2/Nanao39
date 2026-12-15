use super::*;

    #[test]
    fn seat_occupancy_index_tracks_owner_and_code() {
        fn check(g: &Game) {
            for p in 0..4usize {
                for i in 0..g.b.n {
                    let want = g.owner[i] == p as u8 && g.code[i] != EMPTY;
                    assert_eq!(g.pieces[p].get(i), want, "seat {} node {}", p, i);
                }
            }
        }
        for map in [MapKind::Two, MapKind::Four] {
            let b = Arc::new(Board::new(map));
            let mut g = Game::new(b.clone(), Visibility::Dark);
            let mut rng = Rng::new(map as u64 + 3);
            for p in 0..4u8 {
                if g.seats[p as usize] {
                    for (n, c) in crate::setup::random_layout(&b, p, &mut rng) {
                        g.force_place(p, n, c);
                    }
                }
            }
            check(&g);
            let mut guard = 0;
            while g.status == Status::Playing && guard < 120 {
                let ms = g.legal_moves();
                if ms.is_empty() {
                    break;
                }
                let i = rng.below(ms.len() as u32) as usize;
                g.apply(ms[i]);
                check(&g);
                guard += 1;
            }
            let d = g.determinize(0, &mut rng);
            check(&d);
        }
    }

    #[test]
    fn move_list_bound_holds_on_both_maps() {
        for map in [MapKind::Two, MapKind::Four] {
            let b = Arc::new(Board::new(map));
            for seed in 0..40u64 {
                let mut g = Game::new(b.clone(), Visibility::Dark);
                let mut rng = Rng::new(seed + 1);
                for p in 0..4u8 {
                    if !g.seats[p as usize] {
                        continue;
                    }
                    for (n, c) in crate::setup::random_layout(&b, p, &mut rng) {
                        g.force_place(p, n, c);
                    }
                }
                let mut guard = 0;
                while g.status == Status::Playing && guard < 400 {
                    let ms = g.legal_moves();
                    assert!(
                        ms.len() < MAX_MOVES,
                        "{:?} seed {}: {} moves",
                        map,
                        seed,
                        ms.len()
                    );
                    assert!(!ms.is_empty());
                    let i = rng.below(ms.len() as u32) as usize;
                    g.apply(ms[i]);
                    guard += 1;
                }
            }
        }
    }

    #[test]
    fn rail_moves_cannot_jump_over_pieces() {
        // The left side line runs from one back row to the other. A piece in
        // front of the mover is attackable but not passable.
        let mut g = empty_game(MapKind::Two);
        let from = g.b.node(0, 5, 1);
        let blocker = g.b.node(0, 3, 1);
        g.force_place(0, from, CIC);
        g.force_place(2, blocker, PLT);
        let moves = g.moves_for(0);
        let can = |n: u32| moves.iter().any(|m| m.to == n);
        assert!(can(g.b.node(0, 4, 1)), "empty rail square is reachable");
        assert!(can(blocker), "the blocker can be attacked");
        assert!(!can(g.b.node(0, 2, 1)), "must not jump over a piece");
        assert!(!can(g.b.node(0, 1, 1)), "must not jump over a piece");
    }

    #[test]
    fn diagonals_exist_only_around_camps() {
        let mut g = empty_game(MapKind::Two);
        let post = g.b.node(0, 1, 2); // front row, not a camp
        g.force_place(0, post, ENG);
        let moves = g.moves_for(0);
        let can = |n: u32| moves.iter().any(|m| m.to == n);
        assert!(can(g.b.node(0, 2, 2)), "diagonal into a camp");
        assert!(!can(g.b.node(0, 2, 3)), "no diagonal between plain posts");
    }

    #[test]
    fn a_four_player_team_loses_only_when_both_seats_are_out() {
        // Seats 0/2 are team 0 and seats 1/3 are team 1. Team 1 has only its
        // two flags (the flags are immobile), so both seats are eliminated on
        // their first turn and the team loses.
        let b = Arc::new(Board::new(MapKind::Four));
        let mut g = Game::with_seats(b.clone(), Visibility::All, [true; 4]);
        g.force_place(1, g.b.hq[1][0], FLAG);
        g.force_place(3, g.b.hq[3][0], FLAG);
        g.force_place(2, g.b.hq[2][0], FLAG);
        g.force_place(0, g.b.node(0, 5, 1), ENG);
        g.turn = 0;
        let mv = g.moves_for(0)[0];
        g.apply(mv);
        assert!(!g.alive[1] && !g.alive[3], "both seats are eliminated");
        assert_eq!(g.status, Status::Finished { winner: 0 });
    }

    #[test]
    fn guarded_sampling_clusters_mines_around_the_flag() {
        // The structural prior must actually move mines onto the flag's roads;
        // otherwise the A/B result would have no mechanism behind it.
        let b = Arc::new(Board::new(MapKind::Two));
        let mut rng = Rng::new(17);
        let mut g = Game::with_seats(b.clone(), Visibility::Dark, [true, false, true, false]);
        for (n, c) in setup::random_layout(&b, 2, &mut rng) {
            g.force_place(2, n, c);
        }
        let avg = |guard: f32, rng: &mut Rng| -> f32 {
            let mut total = 0.0;
            for _ in 0..200 {
                let d = g.determinize_guarded(0, rng, true, false, true, None, guard);
                let flag = (0..d.b.n)
                    .find(|&i| d.owner[i] == 2 && d.code[i] == FLAG)
                    .expect("sampled flag");
                let guards = d.b.road[flag]
                    .iter()
                    .filter(|&&n| d.owner[n as usize] == 2 && d.code[n as usize] == MINE)
                    .count();
                total += guards as f32;
            }
            total / 200.0
        };
        let uniform = avg(1.0, &mut rng);
        let guarded = avg(6.0, &mut rng);
        assert!(
            guarded > uniform + 0.5,
            "guard prior must concentrate mines ({:.2} vs {:.2})",
            guarded,
            uniform
        );
    }

    #[test]
    fn road_and_rail_moves() {
        let mut g = empty_game(MapKind::Four);
        // North front-left corner: on the side line, the arc and the front row.
        let corner = g.b.node(0, 1, 1);
        g.force_place(0, corner, CIC);
        let moves = g.moves_for(0);
        let can = |n: u32| moves.iter().any(|m| m.to == n);
        assert!(can(g.b.node(0, 1, 3)), "along the front row");
        assert!(can(g.b.node(0, 5, 1)), "along the side line");
        assert!(can(g.b.node(2, 1, 1)), "through the centre");
        assert!(can(g.b.node(3, 5, 1)), "around the curved corner");
        assert!(!can(124u32), "no right angle turn");
    }

    #[test]
    fn engineer_turns() {
        let mut g = empty_game(MapKind::Four);
        let mid = g.b.node(0, 1, 3);
        g.force_place(0, mid, ENG);
        let moves = g.moves_for(0);
        // Node 121 is the centre top middle point; reaching it from the front
        // line middle needs one turn along the railways.
        assert!(moves.iter().any(|m| m.to == 121));
        assert!(moves.iter().any(|m| m.to == 120), "engineer turns at 121");
        g.clear_square(mid);
        g.force_place(0, mid, CIC);
        let mv = g.moves_for(0);
        assert!(!mv.iter().any(|m| m.to == 120), "others may not turn");
    }

    #[test]
    fn hq_locks_piece() {
        let mut g = empty_game(MapKind::Two);
        let hq = g.b.hq[0][0];
        g.force_place(0, hq, CIC);
        g.turn = 0;
        assert!(g.moves_for(0).is_empty());
    }

    #[test]
    fn camp_is_safe() {
        let mut g = empty_game(MapKind::Two);
        let camp = g.b.node(0, 3, 3);
        let next = g.b.road[camp as usize][0];
        g.force_place(0, camp, ENG);
        // Enemy next to the camp may not take it.
        g.force_place(2, next, CIC);
        g.turn = 2;
        let mv = g.moves_for(2);
        assert!(!mv.iter().any(|m| m.to == camp));
    }

    #[test]
    fn mine_rules() {
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let mine = g.b.node(2, 6, 1);
        g.force_place(2, mine, MINE);
        let near = g.b.node(2, 5, 1);
        g.force_place(0, near, DIV);
        g.force_place(2, g.b.node(2, 3, 1), ENG);
        let moves = g.moves_for(0);
        assert!(moves.iter().any(|m| m.to == mine), "mine is attackable");
        let mv = *moves.iter().find(|m| m.to == mine).unwrap();
        g.turn = 0;
        let h = g.apply(mv);
        assert_eq!(h.fight, Fight::DefenderWins);
        assert_eq!(g.code[mine as usize], MINE);
        assert_eq!(g.known[mine as usize], MINE, "surviving mine is revealed");
    }

    #[test]
    fn allies_are_not_targets() {
        let b = Arc::new(Board::new(MapKind::Four));
        let mut g = Game::with_seats(b.clone(), Visibility::Dark, [true; 4]);
        let near = g.b.node(2, 5, 1);
        let target = g.b.node(2, 6, 1);
        g.force_place(0, near, CIC);
        g.force_place(2, target, ENG);
        g.turn = 0;
        assert!(
            !g.moves_for(0).iter().any(|m| m.to == target),
            "seat 2 is the ally of seat 0"
        );
        // The player across the table is a target.
        g.force_place(1, target, ENG);
        g.clear_square(g.b.node(2, 6, 1));
        g.force_place(1, target, ENG);
        g.force_place(0, near, CIC);
        assert!(g.moves_for(0).iter().any(|m| m.to == target));
    }

    #[test]
    fn winning_cic_keeps_own_flag_hidden() {
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let my_flag = g.b.hq[0][0];
        let my_cic = g.b.node(0, 3, 1);
        let victim = g.b.node(2, 5, 1);
        g.force_place(0, my_flag, FLAG);
        g.force_place(0, my_cic, CIC);
        g.force_place(2, victim, PLT);
        g.turn = 0;
        let mv = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.from == my_cic && m.to == victim)
            .unwrap();
        assert_eq!(g.apply(mv).fight, Fight::AttackerWins);
        assert_eq!(
            g.known[my_flag as usize],
            EMPTY,
            "a surviving 司令 must not expose our own flag"
        );
    }

    #[test]
    fn rank_floor_follows_the_piece_not_the_square() {
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let x = g.b.node(2, 5, 1);
        let near = g.b.node(2, 4, 1);
        let y = g.b.node(2, 3, 1);
        g.force_place(0, near, PLT);
        g.force_place(2, x, DIV);
        g.turn = 0;
        let mv = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.from == near && m.to == x)
            .unwrap();
        g.apply(mv);
        assert!(g.rank_floor(0, x) > rank(PLT), "defender is stronger");

        g.turn = 2;
        let mv2 = g.moves_for(2).into_iter().find(|m| m.from == x && m.to == y).unwrap();
        g.apply(mv2);
        assert_eq!(g.rank_floor(0, x), 0, "departed piece must not haunt the old square");
        assert!(g.rank_floor(0, y) > rank(PLT), "constraint travels with the piece");
    }

    #[test]
    fn reported_fights_override_the_engine() {
        // Advice mode: the other pieces are unknown, so the user reports the
        // result and the engine has to take it as given.
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let target = g.b.node(2, 6, 1);
        let near = g.b.node(2, 5, 1);
        g.force_place(2, target, CIC);
        g.force_place(0, near, ENG);
        g.turn = 0;
        let mv = g.moves_for(0).into_iter().find(|m| m.to == target).unwrap();
        let h = g.apply_reported(mv, Reported::Win).unwrap();
        assert_eq!(h.fight, Fight::AttackerWins);
        assert_eq!(g.code[target as usize], ENG);
        assert_eq!(g.owner[target as usize], 0);
        assert_eq!(g.code[near as usize], EMPTY);

        // The other direction: the attacker dies and the defender stays put.
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let target = g.b.node(2, 6, 1);
        let near = g.b.node(2, 5, 1);
        g.force_place(2, target, ENG);
        g.force_place(0, near, CIC);
        g.turn = 0;
        let mv = g.moves_for(0).into_iter().find(|m| m.to == target).unwrap();
        let h = g.apply_reported(mv, Reported::Lose).unwrap();
        assert_eq!(h.fight, Fight::DefenderWins);
        assert_eq!(g.code[near as usize], EMPTY);
        assert_eq!(g.code[target as usize], ENG);
        assert_eq!(g.owner[target as usize], 2);
        assert_eq!(g.turn, 2, "turn passes after the reported fight");
    }

    #[test]
    fn death_hint_count_matches_enemy_deaths() {
        // Every enemy fight death produces exactly one pool hint. If the
        // count drifts, the sampler would remove too many/few pieces.
        for seed in 0..12u64 {
            let b = Arc::new(Board::new(MapKind::Two));
            let mut rng = Rng::new(seed);
            let mut g = Game::with_seats(b.clone(), Visibility::Dark, [true, false, true, false]);
            for (n, c) in setup::random_layout(&b, 0, &mut rng) {
                g.force_place(0, n, c);
            }
            for (n, c) in setup::random_layout(&b, 2, &mut rng) {
                g.force_place(2, n, c);
            }
            g.turn = 0;
            let mut ply = 0;
            while g.status == Status::Playing && ply < 500 {
                let ms = g.legal_moves();
                if ms.is_empty() {
                    break;
                }
                let mv = ms[rng.below(ms.len() as u32) as usize];
                g.apply(mv);
                ply += 1;
            }
            let hints = g.death_hints(0).len();
            let mut enemy_deaths = 0;
            for h in &g.history {
                if g.teams[h.player as usize] == g.teams[0] {
                    if matches!(
                        h.fight,
                        Fight::AttackerWins | Fight::BothDie | Fight::FlagTaken
                    ) {
                        enemy_deaths += 1;
                    }
                } else if matches!(h.fight, Fight::DefenderWins | Fight::BothDie) {
                    enemy_deaths += 1;
                }
            }
            assert_eq!(hints, enemy_deaths, "seed {} hints vs deaths", seed);
        }
    }

    #[test]
    fn death_hint_masks_always_contain_the_true_dead_piece() {
        // The sampler may choose any code inside a hint mask, but the true
        // dead code must always be one of the choices. Otherwise the pool
        // permanently loses a live piece.
        for seed in 0..12u64 {
            let b = Arc::new(Board::new(MapKind::Two));
            let mut rng = Rng::new(seed + 100);
            let mut g = Game::with_seats(b.clone(), Visibility::Dark, [true, false, true, false]);
            for (n, c) in setup::random_layout(&b, 0, &mut rng) {
                g.force_place(0, n, c);
            }
            for (n, c) in setup::random_layout(&b, 2, &mut rng) {
                g.force_place(2, n, c);
            }
            g.turn = 0;
            let mut ply = 0;
            while g.status == Status::Playing && ply < 500 {
                let ms = g.legal_moves();
                if ms.is_empty() {
                    break;
                }
                let mv = ms[rng.below(ms.len() as u32) as usize];
                g.apply(mv);
                ply += 1;
            }
            let hints = g.death_hints(0);
            let mut k = 0;
            for h in &g.history {
                let dead = if g.teams[h.player as usize] == g.teams[0] {
                    match h.fight {
                        Fight::AttackerWins | Fight::BothDie | Fight::FlagTaken => h.def,
                        _ => continue,
                    }
                } else {
                    match h.fight {
                        Fight::DefenderWins | Fight::BothDie => h.att,
                        _ => continue,
                    }
                };
                assert_eq!(hints[k].1[dead as usize], 1, "seed {} hint {}", seed, k);
                k += 1;
            }
            assert_eq!(k, hints.len());
        }
    }

    #[test]
    fn reported_history_hides_codes_the_operator_did_not_know() {
        // Advice mode uses placeholders for unknown pieces. A report must not
        // smuggle those placeholders into the public history as if they were
        // real identities.
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let ours = g.b.node(2, 5, 1);
        let target = g.b.node(2, 5, 2);
        g.force_place(0, ours, PLT);
        g.force_place(2, target, ENG); // placeholder for an unknown enemy
        g.turn = 0;
        let mv = g.moves_for(0).into_iter().find(|m| m.to == target).unwrap();
        let h = g.apply_reported_as(mv, Reported::Win, 0).unwrap();
        assert_eq!(h.att, PLT, "our own attacker is known");
        assert_eq!(h.def, EMPTY, "the enemy identity is unknown");
        assert_eq!(h.def_owner, 2);

        // An enemy attack on our piece: the defender's identity is known, the
        // attacker's is not. Rank inference from our known defender still
        // works, which is exactly what an advice bot should use.
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let ours = g.b.node(2, 5, 1);
        let target = g.b.node(2, 4, 1);
        g.force_place(0, target, PLT);
        g.force_place(2, ours, ENG); // placeholder enemy attacker
        g.turn = 2;
        let mv = g.moves_for(2).into_iter().find(|m| m.to == target).unwrap();
        let h = g.apply_reported_as(mv, Reported::Win, 0).unwrap();
        assert_eq!(h.att, EMPTY, "the enemy attacker is unknown");
        assert_eq!(h.def, PLT, "our defender is known");
        assert!(g.rank_floor(0, target) > rank(PLT));
    }

    #[test]
    fn flag_capture_ends_game() {
        let mut g = game_with(MapKind::Two, Visibility::All, [true, false, true, false]);
        let flag = g.b.hq[2][0];
        let adj = g.b.node(2, 5, 2);
        g.force_place(2, flag, FLAG);
        g.force_place(0, adj, CIC);
        let mv = g.moves_for(0).into_iter().find(|m| m.to == flag).unwrap();
        g.turn = 0;
        g.apply(mv);
        assert_eq!(g.status, Status::Finished { winner: 0 });
        assert!(!g.alive[2]);
    }

    #[test]
    fn no_move_eliminates() {
        let mut g = game_with(MapKind::Two, Visibility::All, [true, false, true, false]);
        // Player 2 has only a flag in a headquarters: no legal move.
        let flag = g.b.hq[2][0];
        g.force_place(2, flag, FLAG);
        g.force_place(0, g.b.hq[0][0], FLAG);
        g.force_place(0, g.b.node(0, 1, 1), CIC);
        g.turn = 0;
        let mv = g.moves_for(0)[0];
        g.apply(mv);
        assert!(!g.alive[2]);
        assert_eq!(g.status, Status::Finished { winner: 0 });
    }

    #[test]
    fn quiet_draw() {
        let mut g = empty_game(MapKind::Two);
        g.force_place(0, g.b.hq[0][0], FLAG);
        g.force_place(0, g.b.node(0, 3, 1), ENG);
        g.force_place(2, g.b.hq[2][0], FLAG);
        g.force_place(2, g.b.node(2, 3, 1), ENG);
        g.draw_after = 6;
        g.turn = 0;
        let mut guard = 0;
        while g.status == Status::Playing && guard < 60 {
            guard += 1;
            let moves = g.legal_moves();
            let quiet = moves.into_iter().find(|m| g.code[m.to as usize] == EMPTY);
            match quiet {
                Some(m) => {
                    g.apply(m);
                }
                None => break,
            }
        }
        assert_eq!(g.status, Status::Draw);
    }

    #[test]
    fn setup_validation() {
        let b = Board::new(MapKind::Two);
        let mut rng = Rng::new(3);
        let layout = setup::random_layout(&b, 0, &mut rng);
        assert_eq!(layout.len(), 25);
        assert!(setup::validate(&b, 0, &layout).is_ok());
    }

