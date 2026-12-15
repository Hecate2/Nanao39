use super::*;

impl Game {
    /// A compact JSON view for one observer, used by external adapters.
    pub fn view_json(&self, viewer: u8) -> crate::json::Json {
        use crate::json::Json;
        let (status, winner) = match self.status {
            Status::Playing => ("playing", Json::Null),
            Status::Draw => ("draw", Json::Null),
            Status::Finished { winner } => ("over", Json::num(winner as f64)),
        };
        let mut nodes = Vec::new();
        for i in 0..self.b.n {
            let c = self.visible(viewer, i);
            let o = self.owner[i];
            if c == EMPTY && o == NOBODY {
                continue;
            }
            nodes.push(Json::obj(vec![
                ("id", Json::num(i as f64)),
                ("c", Json::num(c as f64)),
                ("o", Json::num(o as f64)),
            ]));
        }
        let legal: Vec<Json> = if self.status == Status::Playing {
            self.legal_moves()
                .into_iter()
                .map(|m| Json::Arr(vec![Json::num(m.from as f64), Json::num(m.to as f64)]))
                .collect()
        } else {
            Vec::new()
        };
        let events: Vec<Json> = self
            .history
            .iter()
            .rev()
            .take(12)
            .rev()
            .map(|h| {
                let r = match h.fight {
                    Fight::Moved => "move",
                    Fight::AttackerWins => "win",
                    Fight::DefenderWins => "lose",
                    Fight::BothDie => "both",
                    Fight::FlagTaken => "flag",
                };
                Json::obj(vec![
                    ("p", Json::num(h.player as f64)),
                    ("f", Json::num(h.from as f64)),
                    ("t", Json::num(h.to as f64)),
                    ("r", Json::str(r)),
                ])
            })
            .collect();
        Json::obj(vec![
            ("map", Json::str(self.b.kind.name())),
            ("status", Json::str(status)),
            ("winner", winner),
            ("turn", Json::num(self.turn as f64)),
            ("ply", Json::num(self.ply as f64)),
            ("nodes", Json::Arr(nodes)),
            ("legal", Json::Arr(legal)),
            ("events", Json::Arr(events)),
        ])
    }

    /// Codes that are still unplaced for a player, by kind (a simple summary).
    pub fn remaining_codes(&self, p: u8) -> [u8; NUM_CODES] {
        let mut avail = [0u8; NUM_CODES];
        for c in 1..NUM_CODES as u8 {
            avail[c as usize] = code_count(c);
        }
        for i in 0..self.b.n {
            if self.owner[i] == p {
                avail[self.code[i] as usize] = avail[self.code[i] as usize].saturating_sub(1);
            }
        }
        avail
    }
}
