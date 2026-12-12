//! Piece codes and combat table.

pub const EMPTY: u8 = 0;
pub const FLAG: u8 = 1;
pub const MINE: u8 = 2;
pub const BOMB: u8 = 3;
pub const ENG: u8 = 4; // 工兵, rank 1
pub const PLT: u8 = 5; // 排长, rank 2
pub const COY: u8 = 6; // 连长, rank 3
pub const BAT: u8 = 7; // 营长, rank 4
pub const REG: u8 = 8; // 团长, rank 5
pub const BRG: u8 = 9; // 旅长, rank 6
pub const DIV: u8 = 10; // 师长, rank 7
pub const ARM: u8 = 11; // 军长, rank 8
pub const CIC: u8 = 12; // 司令, rank 9

pub const NUM_CODES: usize = 13;

/// One full set of 25 pieces.
pub const FULL_SET: [u8; 25] = [
    FLAG,
    MINE,
    MINE,
    MINE,
    BOMB,
    BOMB,
    ENG,
    ENG,
    ENG,
    PLT,
    PLT,
    PLT,
    COY,
    COY,
    COY,
    BAT,
    BAT,
    REG,
    REG,
    BRG,
    BRG,
    DIV,
    DIV,
    ARM,
    CIC,
];

pub fn code_count(c: u8) -> u8 {
    match c {
        FLAG | ARM | CIC => 1,
        BOMB | BAT | REG | BRG | DIV => 2,
        MINE | ENG | PLT | COY => 3,
        _ => 0,
    }
}

/// 1 = 工兵 ... 9 = 司令. Special pieces return 0.
pub fn rank(c: u8) -> u8 {
    if c >= ENG {
        c - 3
    } else {
        0
    }
}

pub fn is_mobile(c: u8) -> bool {
    c != EMPTY && c != MINE && c != FLAG
}

pub const NAMES: [&str; NUM_CODES] = [
    "", "军旗", "地雷", "炸弹", "工兵", "排长", "连长", "营长", "团长", "旅长", "师长", "军长", "司令",
];

pub const SHORT: [&str; NUM_CODES] = [
    "", "旗", "雷", "炸", "兵", "排", "连", "营", "团", "旅", "师", "军", "司",
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fight {
    /// No defender, a plain move.
    Moved,
    AttackerWins,
    DefenderWins,
    BothDie,
    FlagTaken,
}

pub fn fight(att: u8, def: u8) -> Fight {
    debug_assert!(att != EMPTY && def != EMPTY);
    if def == FLAG {
        return Fight::FlagTaken;
    }
    if att == BOMB || def == BOMB {
        return Fight::BothDie;
    }
    if def == MINE {
        return if att == ENG {
            Fight::AttackerWins
        } else {
            Fight::DefenderWins
        };
    }
    let (ra, rd) = (rank(att), rank(def));
    if ra > rd {
        Fight::AttackerWins
    } else if ra < rd {
        Fight::DefenderWins
    } else {
        Fight::BothDie
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts() {
        let mut n = [0u8; NUM_CODES];
        for &c in FULL_SET.iter() {
            n[c as usize] += 1;
        }
        for c in 1..NUM_CODES as u8 {
            assert_eq!(n[c as usize], code_count(c), "code {}", c);
        }
        assert_eq!(FULL_SET.len(), 25);
        assert_eq!(NAMES.len(), NUM_CODES);
    }

    #[test]
    fn combat() {
        assert_eq!(fight(CIC, ARM), Fight::AttackerWins);
        assert_eq!(fight(ARM, CIC), Fight::DefenderWins);
        assert_eq!(fight(DIV, DIV), Fight::BothDie);
        assert_eq!(fight(ENG, MINE), Fight::AttackerWins);
        assert_eq!(fight(CIC, MINE), Fight::DefenderWins);
        assert_eq!(fight(BOMB, CIC), Fight::BothDie);
        assert_eq!(fight(CIC, BOMB), Fight::BothDie);
        assert_eq!(fight(CIC, FLAG), Fight::FlagTaken);
        assert_eq!(fight(BOMB, FLAG), Fight::FlagTaken);
    }
}
