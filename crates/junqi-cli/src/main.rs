mod adapter;
mod bots;
mod commands;
mod util;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().cloned().unwrap_or_else(|| "help".into());
    // One game at a time parallelises the sampled worlds and root moves of a
    // single decision. Measured on M4 Pro (canonical pimc, depth 3, 16 samples,
    // four-player): 1/2/4/7/14 threads = 675/387/265/318/420 ms per move -- more
    // threads than 4 hurt from short-task and shared-reference contention, so
    // the default is capped at 4. Self-play generators run many games in
    // parallel instead and keep their own bots single threaded.
    if cmd != "learn" && cmd != "train" {
        // JUNQI_THREADS overrides the count, e.g. to leave cores free or to
        // benchmark how a fixed budget scales with thread count.
        let threads = std::env::var("JUNQI_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| junqi_ai::progress::cores().min(4));
        junqi_ai::set_default_threads(threads);
    }
    match cmd.as_str() {
        "bench" => commands::bench::bench(&args),
        "speed" => commands::speed::speed(&args),
        "match" => commands::matches::match_pair(&args),
        "team" => commands::matches::team_match(&args),
        "learn" => commands::learn::learn(&args),
        "human" => commands::human::human(&args),
        "train" => commands::train::train_nets(&args),
        "why" => commands::why::why(&args),
        "deception" => commands::deception::deception(&args),
        "review" => commands::review::review(&args),
        "audit" => commands::audit::audit_games(&args),
        "play" => commands::play::play(&args),
        "adapter" => adapter::run(),
        _ => {
            println!("junqi commands:");
            println!("  bench  [--games N] [--map two|four]");
            println!("  match  --a BOT --b BOT [--games N] [--map two|four] [--vis dark|all]");
            println!("  team   --a BOT --b BOT [--games N] [--vis dark|all]   (four players, two teams)");
            println!("  learn  [--games N] [--epochs N] [--lr X] [--map two|four]  (train hidden-piece beliefs)");
            println!("  train  [--games N] [--epochs N] [--map two|four]  (train the move prior + value net)");
            println!("  why    [--games N] [--bot BOT] [--map two|four]   (describe what the engine does)");
            println!("  deception [--games N] [--map two|four]   (measure how predictable each bot's layout is)");
            println!("  review [--games N] [--seed S] [--bot-a B] [--bot-b B]  (four-player game log)");
            println!("  human  [--dir DIR] [--train-prior]  (parse/replay local human records, optional move-prior ablation)");
            println!("  audit  [--games N] [--seed S] [--bot-a B] [--bot-b B]  (attribute suspicious decisions)");
            println!("  play   [--map two|four] [--vis dark|all] [--seat 0|2] [--bot pimc]");
            println!("  adapter   JSON line protocol on stdin/stdout (see docs/ADAPTER.md)");
        }
    }
}
