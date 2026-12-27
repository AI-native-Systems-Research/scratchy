// SPDX-License-Identifier: Apache-2.0
//! The machine a tokenizer is compiled for, as far as what a program costs depends on it.

pub struct Level {
    pub bytes: usize,
    /// How long a read that finds its line here takes.
    pub cycles: f64,
}

pub struct Machine {
    /// Operations started each cycle.
    pub width: f64,
    /// Cycles lost when a branch goes the way it was not taken to.
    pub mispredict: f64,
    /// Reads that wait on memory at once.
    pub overlap: f64,
    pub line: usize,
    /// What the system gives memory in, and the cycles it takes to give one.
    pub page: usize,
    pub fault: f64,
    /// The caches, the nearest first.
    pub levels: Vec<Level>,
    /// How long a read that finds its line in no cache takes.
    pub memory: f64,
}

impl Machine {
    /// How long a read of something `bytes` long takes, when it is as likely to be of one
    /// place in it as of another.
    pub fn read(&self, bytes: usize) -> f64 {
        let held = self.levels.iter().find(|level| bytes <= level.bytes);
        held.map_or(self.memory, |level| level.cycles)
    }

    /// How long a read of what was read a moment ago takes.
    pub fn near(&self) -> f64 {
        self.levels
            .first()
            .map_or(self.memory, |level| level.cycles)
    }
}

/// The machine that compiles, which is taken to be the one that runs.
pub fn host() -> Machine {
    let level = |bytes, cycles| Level { bytes, cycles };
    if cfg!(target_arch = "aarch64") {
        Machine {
            width: 8.0,
            mispredict: 13.0,
            overlap: 10.0,
            line: 64,
            page: 16 << 10,
            fault: 4000.0,
            levels: vec![level(128 << 10, 3.0), level(12 << 20, 16.0)],
            memory: 110.0,
        }
    } else {
        Machine {
            width: 6.0,
            mispredict: 17.0,
            overlap: 10.0,
            line: 64,
            page: 4 << 10,
            fault: 1500.0,
            levels: vec![
                level(48 << 10, 5.0),
                level(2 << 20, 15.0),
                level(32 << 20, 45.0),
            ],
            memory: 180.0,
        }
    }
}
