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
    /// Operations it takes to go into a function that works a word out and come back: the
    /// registers it uses are its caller's, and are put by and taken back.
    pub call: f64,
    /// Entries of four bytes one operation works on together, and the cycles it takes to
    /// bring one of its lanes back to where other operations read it.
    pub lanes: f64,
    pub across: f64,
    /// Cycles a read of lanes waits for a write of one of them that is not yet in memory.
    pub narrow: f64,
    /// Reads that wait on memory at once.
    pub overlap: f64,
    pub line: usize,
    /// What the system gives memory in, and the cycles it takes to give one.
    pub page: usize,
    pub fault: f64,
    /// What a read takes by how much it is a read of, the least first.
    pub levels: Vec<Level>,
    /// What a read takes whose line is in no cache, by how many bytes the program reads
    /// of in all: where the line is has to be found too, and that is further to go for
    /// the more there is.
    pub far: Vec<Level>,
    /// How long a read of more than any of those takes.
    pub memory: f64,
}

impl Machine {
    /// How long a read takes, where `held` says how many of such reads are of what was
    /// read lately enough to be found among so many bytes of lines.
    /// A read that no cache holds the line of takes `uncached`.
    pub fn read_where(&self, held: &dyn Fn(usize) -> f64, uncached: f64) -> f64 {
        let (mut near, mut cycles) = (0.0, 0.0);
        for level in &self.levels {
            let within = held(level.bytes).clamp(near, 1.0);
            cycles += (within - near) * level.cycles;
            near = within;
        }
        cycles + (1.0 - near) * uncached
    }

    /// How long a read of something `bytes` long takes, when it is as likely to be of one
    /// place in it as of another: as many are found in a cache as it holds of the whole.
    pub fn read(&self, bytes: usize) -> f64 {
        self.read_where(
            &|level| level as f64 / bytes.max(1) as f64,
            self.uncached(bytes),
        )
    }

    /// How long a read takes whose line is in no cache, of a program that reads of
    /// `bytes` bytes in all.
    pub fn uncached(&self, bytes: usize) -> f64 {
        let within = self.far.iter().find(|level| bytes <= level.bytes);
        within.map_or(self.memory, |level| level.cycles)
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
            // Measured on an Apple M5: a walk of a chain in the first cache takes 5 cycles a
            // step, and 18 more for each step a branch on what was read goes the other way.
            mispredict: 18.0,
            // Twelve registers two at a time, the stack, the call and the return.
            call: 20.0,
            // Measured on an Apple M5: a round that takes the least of 8, 16 or 32 lanes,
            // reads a table at it and writes three of them takes 35, 31 and 40 cycles.
            lanes: 4.0,
            across: 6.0,
            narrow: 12.0,
            overlap: 10.0,
            line: 64,
            page: 16 << 10,
            fault: 4000.0,
            levels: vec![
                level(128 << 10, 4.0),
                level(2 << 20, 16.0),
                level(12 << 20, 36.0),
            ],
            far: vec![level(48 << 20, 209.0), level(192 << 20, 373.0)],
            memory: 407.0,
        }
    } else {
        Machine {
            width: 6.0,
            mispredict: 17.0,
            // Six registers, the stack, the call and the return.
            call: 18.0,
            lanes: 4.0,
            across: 5.0,
            narrow: 12.0,
            overlap: 10.0,
            line: 64,
            page: 4 << 10,
            fault: 1500.0,
            levels: vec![
                level(48 << 10, 5.0),
                level(2 << 20, 15.0),
                level(32 << 20, 45.0),
            ],
            far: Vec::new(),
            memory: 180.0,
        }
    }
}
