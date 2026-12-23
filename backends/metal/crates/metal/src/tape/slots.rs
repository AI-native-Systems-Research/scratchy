// SPDX-License-Identifier: Apache-2.0
//! ⭐ A MODEL'S BOUND TENSORS, NUMBERED AT EXPANSION.
//!
//! A lowered tape names each weight a command binds by `(family, tensor, layer)`, and a rolled
//! loop runs one body copy for every iteration. [`SourceSlots`] plays every tape a model bakes:
//! each weight binding of each position reads its tensor along one *run* of layers, one per
//! iteration of the loops around it ([`RunId`]).
//!
//! Once every tape is played, [`SourceSlots::number`] lays each `(family, tensor)`'s runs out as
//! one block of slots, a layer sequence holding every run of it as a contiguous stretch
//! ([`SlotBlock`]): a run is the first slot of its stretch ([`Slots::slot`]), and iteration `i`
//! reads the slot `i` past it ([`crate::tape::lowered::Advances::in_iteration`]). A tape that
//! rolls its layers and one that unrolls them read the same block.
//!
//! The model's generated binder binds every block, in slot order ([`Slots::blocks`]): a played
//! binding names a slot the binder bound, by construction.

use crate::tape::ids::{LayerId, SourceIx, SourceSlot};
use crate::tape::lowered::{GatedCommand, Iteration, SourceLayer, TapeLoop, WeightTensor, walk};

/// A run of layers one weight binding reads its tensor along, as the expansion plays it: the
/// [`SourceLayer`] a command names until its model's slots are numbered.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, serde::Serialize)]
pub struct RunId(u32);

impl SourceLayer for RunId {}

/// One `(family, tensor)`'s block of slots: `which` tensor of family `ix` at each of `layers`, in
/// slot order, from `first` on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotBlock {
    pub first: SourceSlot,
    pub ix: SourceIx,
    pub which: WeightTensor,
    pub layers: Vec<LayerId>,
}

/// Every run a model's played tapes read, each once, numbered in first-seen order.
#[derive(Default)]
pub struct SourceSlots {
    at: std::collections::HashMap<(SourceIx, WeightTensor, Vec<LayerId>), RunId>,
    runs: Vec<(SourceIx, WeightTensor, Vec<LayerId>)>,
}

/// A model's slots: each run's first slot, and the blocks the binder binds.
pub struct Slots {
    of_run: Vec<SourceSlot>,
    blocks: Vec<SlotBlock>,
}

impl SourceSlots {
    /// `commands`, a rolled tape's under `loops`, as played: each weight binding names its run.
    pub fn play(
        &mut self,
        loops: &[TapeLoop],
        commands: &[GatedCommand],
    ) -> Vec<GatedCommand<RunId>> {
        // The iterations each position plays in, in ordinal order.
        let mut its: Vec<Vec<Iteration>> = vec![Vec::new(); commands.len()];
        walk(
            loops,
            0..commands.len(),
            Iteration::FIRST,
            &mut |pos, it| its[pos].push(it),
        );
        (commands.iter().zip(&its))
            .map(|(c, its)| {
                c.map_layers(|ix, which, layer| {
                    use crate::tape::lowered::Advances;
                    let layers = its.iter().map(|&it| layer.in_iteration(it)).collect();
                    self.run(ix, which, layers)
                })
            })
            .collect()
    }

    /// The slots of every run played: each `(family, tensor)`'s runs laid out as one block, the
    /// longest first, each run a stretch already laid out where one holds it.
    pub fn number(&self) -> Slots {
        let mut families: Vec<(SourceIx, WeightTensor)> = Vec::new();
        let mut of: std::collections::HashMap<(SourceIx, WeightTensor), Vec<usize>> =
            Default::default();
        for (r, (ix, which, _)) in self.runs.iter().enumerate() {
            of.entry((*ix, *which))
                .or_insert_with(|| {
                    families.push((*ix, *which));
                    Vec::new()
                })
                .push(r);
        }
        let (mut placed, mut blocks, mut len) = (Vec::new(), Vec::new(), 0u32);
        for (ix, which) in families {
            let mut runs = of.remove(&(ix, which)).unwrap_or_default();
            runs.sort_by_key(|&r| std::cmp::Reverse(self.runs[r].2.len()));
            let mut layers: Vec<LayerId> = Vec::new();
            for r in runs {
                let run = &self.runs[r].2;
                let at = (layers.windows(run.len()))
                    .position(|w| w == run.as_slice())
                    .unwrap_or_else(|| {
                        layers.extend_from_slice(run);
                        layers.len() - run.len()
                    });
                placed.push((r, SourceSlot::new(len + at as u32)));
            }
            let first = SourceSlot::new(len);
            len += layers.len() as u32;
            blocks.push(SlotBlock {
                first,
                ix,
                which,
                layers,
            });
        }
        // Each run placed once, in its family's block.
        placed.sort_by_key(|&(r, _)| r);
        let of_run = placed.into_iter().map(|(_, slot)| slot).collect();
        Slots { of_run, blocks }
    }

    /// The run of `which` of `ix` along `layers`, named on first sight.
    fn run(&mut self, ix: SourceIx, which: WeightTensor, layers: Vec<LayerId>) -> RunId {
        let key = (ix, which, layers);
        if let Some(&run) = self.at.get(&key) {
            return run;
        }
        let run = RunId(self.runs.len() as u32);
        self.runs.push(key.clone());
        self.at.insert(key, run);
        run
    }
}

impl Slots {
    /// The first slot of `run`.
    pub fn slot(&self, run: RunId) -> SourceSlot {
        self.of_run[run.0 as usize]
    }

    /// Every block, in slot order: the binder binds them so.
    pub fn blocks(&self) -> &[SlotBlock] {
        &self.blocks
    }
}

/// `tapes`, played together as a model's expansion plays them, and their slots.
#[cfg(test)]
pub(crate) fn play_tapes(
    tapes: &[crate::tape::lowered::LoweredMetalTape],
) -> (Vec<crate::tape::lowered::PlayedTape>, Slots) {
    let mut slots = SourceSlots::default();
    let played: Vec<_> = (tapes.iter())
        .map(|t| {
            let commands: Vec<GatedCommand> = t.commands.iter().collect();
            slots.play(t.loops, &commands)
        })
        .collect();
    let slots = slots.number();
    let tapes = (tapes.iter().zip(played))
        .map(|(t, c)| {
            let named = (c.into_iter())
                .map(|c| c.map_layers(|_, _, run| slots.slot(run)))
                .collect();
            let commands = crate::tape::lowered::baked_commands(named);
            t.with_commands(commands.expect("the test tapes bake"))
        })
        .collect();
    (tapes, slots)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layers(ls: &[u32]) -> Vec<LayerId> {
        ls.iter().map(|&l| LayerId::new(l)).collect()
    }

    /// A rolled run and the unrolled layers of the same tensor share one block: each unrolled
    /// layer is a slot of the rolled run's stretch, and a layer it lacks is laid out after it.
    #[test]
    fn unrolled_layers_reuse_the_rolled_run() {
        let mut s = SourceSlots::default();
        let (ix, w) = (SourceIx::new(3), WeightTensor::Weight);
        let singles: Vec<RunId> = (0..4).map(|l| s.run(ix, w, layers(&[l]))).collect();
        let rolled = s.run(ix, w, layers(&[1, 2, 3]));
        let other = s.run(SourceIx::new(4), w, layers(&[0, 1]));
        let slots = s.number();
        assert_eq!(slots.slot(rolled), SourceSlot::new(0));
        let at: Vec<usize> = singles.iter().map(|&r| slots.slot(r).get()).collect();
        assert_eq!(at, [3, 0, 1, 2]);
        assert_eq!(slots.slot(other), SourceSlot::new(4));
        assert_eq!(slots.blocks()[0].layers, layers(&[1, 2, 3, 0]));
        assert_eq!(slots.blocks()[1].first, SourceSlot::new(4));
    }
}
