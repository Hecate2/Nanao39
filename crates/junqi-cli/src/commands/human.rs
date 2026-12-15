use std::path::{Path, PathBuf};

use junqi_core::{Board, HumanRecord, MapKind};

use crate::util::arg;

/// Validate the locally extracted human record corpus (not tracked by git).
pub(crate) fn human(args: &[String]) {
    let raw = arg(args, "--dir", "data/human/sggame");
    let mut dir = PathBuf::from(&raw);
    if !dir.exists() {
        let fallback = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(&raw);
        if fallback.exists() {
            dir = fallback;
        }
    }
    if !Path::new(&dir).is_dir() {
        println!(
            "human records directory not found: {} (extract decrypted .txt records there first)",
            dir.display()
        );
        return;
    }
    let board = Board::new(MapKind::Four);
    let mut paths: Vec<PathBuf> = match std::fs::read_dir(&dir) {
        Ok(rd) => rd
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("txt"))
            .collect(),
        Err(e) => {
            println!("cannot read {}: {}", dir.display(), e);
            return;
        }
    };
    paths.sort();
    let (mut files, mut games, mut no_moves) = (0usize, 0usize, 0usize);
    let (mut moves, mut attacks, mut events, mut eliminations) = (0usize, 0usize, 0usize, 0usize);
    let mut errors = 0usize;
    for path in &paths {
        files += 1;
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => {
                errors += 1;
                println!("read error {}: {}", path.display(), e);
                continue;
            }
        };
        let rec = match HumanRecord::parse(&bytes) {
            Ok(r) => r,
            Err(e) => {
                errors += 1;
                println!("parse error {}: {}", path.display(), e);
                continue;
            }
        };
        match rec.replay(&board) {
            Ok(s) => {
                games += 1;
                if s.moves == 0 {
                    no_moves += 1;
                }
                moves += s.moves;
                attacks += s.attacks;
                events += s.events;
                eliminations += s.eliminations;
            }
            Err(e) => {
                errors += 1;
                println!("replay error {}: {}", path.display(), e);
            }
        }
    }
    println!(
        "human records: files={} replay_ok={} with_moves={} no_moves={} errors={}",
        files,
        games,
        games.saturating_sub(no_moves),
        no_moves,
        errors
    );
    println!(
        "  moves={} attacks={} plain={} events={} status_eliminations={}",
        moves,
        attacks,
        moves.saturating_sub(attacks),
        events,
        eliminations
    );
    if errors > 0 {
        println!("failures: {}", errors);
    }
}
