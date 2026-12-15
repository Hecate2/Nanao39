use super::*;

    #[test]
    fn determinize_bounds_enemy_rank() {
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let target = g.b.node(2, 6, 1);
        let near = g.b.node(2, 5, 1);
        g.force_place(2, target, CIC);
        g.force_place(0, near, PLT);
        g.turn = 0;
        let mv = g.moves_for(0).into_iter().find(|m| m.to == target).unwrap();
        let h = g.apply(mv);
        assert_eq!(h.fight, Fight::DefenderWins);
        let mut rng = Rng::new(5);
        for _ in 0..40 {
            let d = g.determinize(0, &mut rng);
            let c = d.code[target as usize];
            assert!(rank(c) > rank(PLT) || c == MINE, "sampled {}", c);
            assert_ne!(c, BOMB, "a bomb would have died too");
        }
    }

    #[test]
    fn determinize_uses_move_history() {
        let b = Arc::new(Board::new(MapKind::Two));
        let mut rng = Rng::new(21);
        let mut g = Game::with_seats(b.clone(), Visibility::Dark, [true, false, true, false]);
        // Give player 2 a full layout, then let one engineer walk forward.
        for (n, c) in setup::random_layout(&b, 2, &mut rng) {
            if c != MINE && c != FLAG {
                g.force_place(2, n, ENG);
            }
        }
        let target = g.b.node(2, 4, 1);
        g.clear_square(target);
        g.force_place(2, g.b.node(2, 2, 1), ARM);
        g.turn = 2;
        let from = g.b.node(2, 2, 1);
        // Walk it to a mine-allowed row (row 5) so the constraint matters.
        let step = g.b.node(2, 3, 1);
        g.clear_square(step);
        g.force_place(2, step, ARM);
        g.clear_square(from);
        g.force_place(2, from, ENG);
        g.turn = 2;
        let mv = g.moves_for(2).into_iter().find(|m| m.to == target).unwrap();
        g.apply(mv);
        assert_eq!(g.owner[target as usize], 2);
        for _ in 0..40 {
            let d = g.determinize(0, &mut rng);
            assert_ne!(d.code[target as usize], MINE, "moved piece is no mine");
            assert_ne!(d.code[target as usize], FLAG, "moved piece is no flag");
        }
    }

    #[test]
    fn death_aware_sampling_removes_a_known_dead_engineer() {
        // Our 排长 ate an enemy piece. A 排长 can only beat a 工兵, so we know
        // one of the three enemy 工兵 died even though we never saw its face.
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let ours = g.b.node(2, 5, 1);
        let victim = g.b.node(2, 4, 1);
        g.force_place(0, ours, PLT);
        g.force_place(2, victim, ENG);
        g.turn = 0;
        let mv = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.from == ours && m.to == victim)
            .unwrap();
        assert_eq!(g.apply(mv).fight, Fight::AttackerWins);
        // Our 排长 can only have eaten a 工兵, so the hint must say exactly
        // that — without reading the dead piece's real code.
        let hints = g.death_hints(0);
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].0, 2, "the south seat lost the piece");
        assert_eq!(hints[0].1[ENG as usize], 1);
        assert_eq!(hints[0].1[PLT as usize], 0);
        assert_eq!(hints[0].1[BOMB as usize], 0);
        // With three hidden enemy pieces left, at most two can be 工兵.
        g.force_place(2, g.b.node(2, 3, 1), ENG);
        g.force_place(2, g.b.node(2, 3, 2), ENG);
        g.force_place(2, g.b.node(2, 3, 3), PLT);
        let mut rng = Rng::new(9);
        for _ in 0..200 {
            let d = g.determinize_deaths(0, &mut rng);
            let n = (0..d.b.n).filter(|&i| d.owner[i] == 2 && d.code[i] == ENG).count();
            assert!(n <= 2, "death-aware pool gave {} 工兵", n);
        }
    }

    #[test]
    fn engineer_win_means_the_victim_was_a_mine() {
        // Engineer vs engineer is a tie, so an engineer that *wins* can only
        // have cleared a mine. The old hint also allowed a surviving engineer,
        // which would remove a live piece from the enemy pool.
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let ours = g.b.node(2, 5, 1);
        let victim = g.b.node(2, 5, 2);
        g.force_place(0, ours, ENG);
        g.force_place(2, victim, MINE);
        g.turn = 0;
        let mv = g.moves_for(0).into_iter().find(|m| m.to == victim).unwrap();
        assert_eq!(g.apply(mv).fight, Fight::AttackerWins);
        let hints = g.death_hints(0);
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].0, 2);
        assert_eq!(hints[0].1[MINE as usize], 1);
        assert_eq!(hints[0].1[ENG as usize], 0, "the victim cannot be an engineer");
    }

    #[test]
    fn a_bomb_tied_with_a_mine_can_have_killed_a_mine() {
        let mut g = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let ours = g.b.node(2, 5, 1);
        let victim = g.b.node(2, 5, 2);
        g.force_place(0, ours, BOMB);
        g.force_place(2, victim, MINE);
        g.turn = 0;
        let mv = g.moves_for(0).into_iter().find(|m| m.to == victim).unwrap();
        assert_eq!(g.apply(mv).fight, Fight::BothDie);
        let hints = g.death_hints(0);
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].0, 2);
        assert_eq!(hints[0].1[MINE as usize], 1);
        assert_eq!(hints[0].1[BOMB as usize], 1);
    }

    #[test]
    fn four_player_death_hints_belong_to_the_losing_owner() {
        let mut g = game_with(MapKind::Four, Visibility::Dark, [true; 4]);
        // Seat 0 (north) kills a 工兵 of seat 1 (east). Only east's pool may
        // lose an engineer.
        g.history.push(Hist {
            player: 0,
            from: g.b.node(0, 5, 1),
            to: g.b.node(1, 5, 1),
            att: PLT,
            def: ENG,
            def_owner: 1,
            fight: Fight::AttackerWins,
        });
        let hints = g.death_hints(0);
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].0, 1);
        assert_eq!(hints[0].1[ENG as usize], 1);
        // A sound sampler is free to remove that engineer from seat 1, and
        // must not touch the identity of any other seat.
        g.force_place(2, g.b.node(2, 6, 1), CIC);
        g.force_place(0, g.b.node(0, 6, 1), FLAG);
        g.force_place(1, g.b.node(1, 6, 1), FLAG);
        g.force_place(3, g.b.node(3, 6, 1), FLAG);
        // Keep the sampler from needing a full setup: just check the hint
        // bookkeeping above. Full sampling is covered by the two-player test.
    }

    #[test]
    fn ally_railway_turns_reveal_engineers_only_when_enabled() {
        let mut g = game_with(MapKind::Four, Visibility::Dark, [true; 4]);
        let from = g.b.node(0, 1, 3);
        let to = 120u32;
        assert!(g.b.is_engineer_only_move(from, to));
        g.history.push(Hist {
            player: 2, // ally of seat 0
            from,
            to,
            att: PLT, // must not matter: geometry alone proves engineer
            def: EMPTY,
            def_owner: NOBODY,
            fight: Fight::Moved,
        });
        assert!(!g.engineer_flags(0, true, false)[to as usize]);
        assert!(g.engineer_flags(0, true, true)[to as usize]);
        // The viewer's own pieces are known already and never need a flag.
        g.history[0].player = 0;
        assert!(!g.engineer_flags(0, true, true)[to as usize]);
    }

    #[test]
    fn hidden_fights_in_dark_mode_do_not_leak_an_allies_piece() {
        let mut g = game_with(MapKind::Four, Visibility::Dark, [true; 4]);
        let to = g.b.node(1, 5, 1);
        // Seat 2 is our ally. Its 排长 attacks east's 司令 and dies. We did
        // not see the ally's piece, so we may not infer from its rank.
        g.history.push(Hist {
            player: 2,
            from: g.b.node(2, 5, 1),
            to,
            att: PLT,
            def: CIC,
            def_owner: 1,
            fight: Fight::DefenderWins,
        });
        assert!(g.death_hints(0).is_empty(), "ally's attacker code is unknown");
        assert_eq!(g.rank_floor(0, to), 0, "do not infer from an unseen ally");
        // In a two-player game the attacker is ours and visible, so the same
        // fight *does* prove the defender is above a 排长.
        let mut h = game_with(MapKind::Two, Visibility::Dark, [true, false, true, false]);
        let to2 = h.b.node(2, 5, 1);
        h.history.push(Hist {
            player: 0,
            from: h.b.node(2, 4, 1),
            to: to2,
            att: PLT,
            def: CIC,
            def_owner: 2,
            fight: Fight::DefenderWins,
        });
        assert!(h.rank_floor(0, to2) > rank(PLT));
    }

    #[test]
    fn determinize_respects_starting_placement_and_never_leaks_a_true_code() {
        let b = Arc::new(Board::new(MapKind::Two));
        let mut g = Game::with_seats(b.clone(), Visibility::Dark, [true, false, true, false]);
        let front = g.b.node(2, 1, 1);
        g.force_place(2, front, PLT);
        let mut rng = Rng::new(31);
        for _ in 0..200 {
            let d = g.determinize(0, &mut rng);
            let c = d.code[front as usize];
            assert_ne!(c, BOMB, "an unmoved front-row piece cannot be a bomb");
            assert_ne!(c, MINE, "a front-row piece cannot be a mine");
            assert_ne!(c, FLAG, "the flag is in a headquarters");
        }
        // Make every hard-consistent code impossible for this moved defender:
        // it walked to the front, then survived our 司令's attack. A moved
        // piece is not a mine/flag, a bomb would have tied, and no rank is
        // above 司令. The fallback must still overwrite the hidden square
        // instead of leaving the true code copied by `clone_light`.
        g.history.push(Hist {
            player: 2,
            from: g.b.node(2, 2, 1),
            to: front,
            att: PLT,
            def: EMPTY,
            def_owner: NOBODY,
            fight: Fight::Moved,
        });
        g.history.push(Hist {
            player: 0,
            from: g.b.node(0, 2, 1),
            to: front,
            att: CIC,
            def: CIC,
            def_owner: 2,
            fight: Fight::DefenderWins,
        });
        for _ in 0..40 {
            let d = g.determinize_deaths(0, &mut rng);
            assert_ne!(
                d.code[front as usize], PLT,
                "an unfillable slot must not expose the true code"
            );
        }
    }

    #[test]
    fn railway_turn_pins_enemy_to_engineer() {
        // North (seat 0) is the mover, south (seat 2) watches. A north engineer
        // can turn from the front middle into star 120; no other piece can.
        let mut g = game_with(MapKind::Four, Visibility::Dark, [true, false, true, false]);
        let from = g.b.node(0, 1, 3);
        let to = 120u32;
        g.force_place(0, from, ENG);
        g.turn = 0;
        let mv = g
            .moves_for(0)
            .into_iter()
            .find(|m| m.from == from && m.to == to)
            .expect("engineer can turn into the centre");
        assert!(g.b.is_engineer_only_move(from, to));
        g.apply(mv);
        // The south seat must infer this piece is an engineer from the move
        // alone, without ever seeing its face.
        let mut rng = Rng::new(3);
        for _ in 0..60 {
            let d = g.determinize_deaths(2, &mut rng);
            assert_eq!(d.code[to as usize], ENG, "turn-maker is pinned to 工兵");
        }
    }

    #[test]
    fn four_player_railway_turn_pins_an_enemy_to_engineer() {
        // East (seat 1) is south's (seat 2) enemy in a four-player game. The
        // same engineer-only railway turn must pin east's piece even though
        // there are two opponents with separate piece pools.
        let mut g = game_with(MapKind::Four, Visibility::Dark, [true; 4]);
        let from = g.b.node(1, 1, 3);
        let to = 120u32;
        assert!(g.b.is_engineer_only_move(from, to));
        g.force_place(1, from, ENG);
        g.turn = 1;
        let mv = g
            .moves_for(1)
            .into_iter()
            .find(|m| m.from == from && m.to == to)
            .expect("east engineer can turn into the centre");
        g.apply(mv);
        // Fill nothing else: the determinization only has to lock this node.
        let mut rng = Rng::new(5);
        for _ in 0..40 {
            let d = g.determinize_deaths(2, &mut rng);
            assert_eq!(d.code[to as usize], ENG, "east turn-maker is an engineer");
        }
    }

    #[test]
    fn determinize_keeps_visible_pieces() {
        let b = Arc::new(Board::new(MapKind::Two));
        let mut rng = Rng::new(11);
        let lay0 = setup::random_layout(&b, 0, &mut rng);
        let lay2 = setup::random_layout(&b, 2, &mut rng);
        let seats = [true, false, true, false];
        let mut g = Game::with_seats(b.clone(), Visibility::Dark, seats);
        for (n, c) in lay0 {
            g.force_place(0, n, c);
        }
        for (n, c) in lay2 {
            g.force_place(2, n, c);
        }
        let mut r2 = Rng::new(5);
        let d = g.determinize(0, &mut r2);
        for i in 0..b.n {
            if g.owner[i] == 0 {
                assert_eq!(d.code[i], g.code[i]);
            }
        }
        // Total piece counts must stay right for player 2.
        let mut cnt = [0u8; NUM_CODES];
        for i in 0..b.n {
            if d.owner[i] == 2 {
                cnt[d.code[i] as usize] += 1;
            }
        }
        for c in 1..NUM_CODES as u8 {
            assert_eq!(cnt[c as usize], code_count(c), "code {}", c);
        }
    }
