    use super::*;
    use crate::board::MapKind;
    use crate::setup;

    fn empty_game(map: MapKind) -> Game {
        Game::new(Arc::new(Board::new(map)), Visibility::All)
    }

    fn game_with(map: MapKind, vis: Visibility, seats: [bool; 4]) -> Game {
        Game::with_seats(Arc::new(Board::new(map)), vis, seats)
    }

    /// The search keeps its move list on the stack (`MoveList`), so the bound
    /// `MAX_MOVES` must really hold. Random play on the biggest map is a decent
    /// upper-bound probe: every army starts full, and engineers get loose.

mod rules;
mod determinize;
