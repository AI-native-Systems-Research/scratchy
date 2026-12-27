// SPDX-License-Identifier: Apache-2.0
//! The machine a tokenizer is compiled for, as far as what a program costs depends on it.

/// How long a read takes of something up to so many bytes, when it is as likely to be of
/// one place in it as of another: where its line is found, and how far the machine has to
/// go for where that is.
pub struct Level {
    pub bytes: usize,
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
    /// What a read takes by how much it is a read of, the least first.
    pub levels: Vec<Level>,
    /// How long a read of more than any of those takes: its line is in no cache.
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
///
/// What a read takes is measured, on an Apple M5: a read that waits on the one before it,
/// through 64 KiB of lines in no order, takes 6 cycles, of which the read is 4; through
/// 1 MiB 15; through 4 and 8 MiB 32 and 36; through 32 MiB 209; through 128 and 512 MiB 373
/// and 407.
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
            levels: vec![
                level(128 << 10, 4.0),
                level(2 << 20, 16.0),
                level(12 << 20, 36.0),
            ],
            memory: 400.0,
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
