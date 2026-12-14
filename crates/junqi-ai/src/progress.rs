//! A one line progress bar for long runs. Writes to stderr, so piping the
//! normal output stays clean.

use std::io::Write;
use std::time::Instant;

pub struct Bar {
    label: String,
    total: u64,
    done: u64,
    start: Instant,
    last: Instant,
    width: usize,
}

impl Bar {
    pub fn new(total: u64, label: &str) -> Bar {
        let now = Instant::now();
        let mut b = Bar {
            label: label.to_string(),
            total: total.max(1),
            done: 0,
            start: now,
            last: now,
            width: 28,
        };
        b.draw();
        b
    }

    pub fn add(&mut self, n: u64) {
        self.done += n;
        self.maybe_draw();
    }

    pub fn set(&mut self, done: u64) {
        self.done = done;
        self.maybe_draw();
    }

    fn maybe_draw(&mut self) {
        if self.last.elapsed().as_millis() >= 200 || self.done >= self.total {
            self.draw();
        }
    }

    fn draw(&mut self) {
        self.last = Instant::now();
        let frac = (self.done as f64 / self.total as f64).clamp(0.0, 1.0);
        let filled = (frac * self.width as f64) as usize;
        let elapsed = self.start.elapsed().as_secs_f64().max(1e-6);
        let rate = self.done as f64 / elapsed;
        let eta = if rate > 0.0 {
            (self.total.saturating_sub(self.done)) as f64 / rate
        } else {
            0.0
        };
        let bar = format!(
            "\r[{}>{}] {:5.1}%  {}/{}  {:.0}/s  eta {:.0}s  {}",
            "#".repeat(filled),
            " ".repeat(self.width.saturating_sub(filled)),
            frac * 100.0,
            self.done,
            self.total,
            rate,
            eta,
            self.label
        );
        let mut err = std::io::stderr();
        let _ = err.write_all(bar.as_bytes());
        let _ = err.flush();
    }

    pub fn finish(&mut self) {
        self.done = self.total;
        self.draw();
        let mut err = std::io::stderr();
        let _ = err.write_all(b"\n");
        let _ = err.flush();
    }
}

/// Number of cores this machine gives us. Default for every parallel job.
pub fn cores() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
}
