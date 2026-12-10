// SPDX-License-Identifier: Apache-2.0
//! ⭐ ONE CARD'S PERSISTENT HOST THREAD — where a world's per-rank fan-outs run each peer card's
//! share ([`lend_each`]); the lead's share runs on the caller.
//!
//! A card's thread is spawned the first time a fan-out lends it a job ([`CardHost::thread`]) —
//! so the lead's card, whose share the caller runs, never has one, and neither does a world of
//! one — pinned to the card's NUMA node once, and parked between fan-outs. A fan-out LENDS rank
//! `r`'s job to card `r`'s thread and returns only once every job it lent has run — the law
//! `std::thread::scope` keeps, without a thread per call: a step's submit pays one queue push and
//! one wake per peer, never a thread's spawn, its stack, its name and its pin.
//!
//! Each card's thread runs its jobs in the order they were lent, and a fan-out lends to every card
//! while holding every card's queue lock, taken in rank order: any two fan-outs reach every card in
//! the same order, so a job that waits on its own fan-out's peers never queues behind another
//! fan-out's job that waits on it.

use std::cell::{Cell, UnsafeCell};
use std::collections::VecDeque;
use std::fmt;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use flex_rs::numa::{CardCpus, PinError};
use ktir_superdsc::collective::{PerRank, World};

/// A lent job: run once, on the card's thread, never unwinding out of [`Lent::run`].
trait Lent: Send {
    fn run(&mut self);
}

/// A lent job's address with its borrow's lifetime erased — what a card's queue holds.
struct LentJob(*mut (dyn Lent + 'static));

// SAFETY: the job behind the pointer is `Lent: Send`, and [`lend_each`] gives the card's thread the
// only access to it from its push until the thread counts it finished.
unsafe impl Send for LentJob {}

/// One card's lent jobs and its two counts. A job's ticket is `lent` just after its push; it has
/// run once `finished` reaches its ticket (jobs finish in lending order).
struct Queue {
    jobs: VecDeque<LentJob>,
    lent: u64,
    finished: u64,
    stopped: bool,
}

struct Shared {
    queue: Mutex<Queue>,
    /// The card's thread parks here for a job, or its stop.
    work: Condvar,
    /// A fan-out parks here for its jobs to finish.
    finished: Condvar,
}

impl Shared {
    /// No job runs under the lock, so nothing can poison it: a poisoned guard is the same queue.
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// ⭐ ONE CARD'S HOST — owned by the card's runtime: the card's thread once a fan-out first lends
/// it a job. It borrows nothing (its jobs are lent, and its state is its own), so it outlives no
/// card and joins no scope; dropping it, or [`Self::stop`], lets it finish the jobs it holds and
/// exit.
pub(crate) struct CardHost {
    index: u32,
    cpus: CardCpus,
    thread: std::sync::OnceLock<HostThread>,
}

impl CardHost {
    /// Card `index`'s host, whose thread will run on `cpus`.
    pub(crate) fn new(index: u32, cpus: CardCpus) -> Self {
        Self {
            index,
            cpus,
            thread: std::sync::OnceLock::new(),
        }
    }

    /// The card's thread — spawned and pinned on first use. Two first uses at once may both spawn;
    /// one thread is kept and the other stops at its drop.
    fn thread(&self) -> Result<&HostThread, HostThreadError> {
        if let Some(thread) = self.thread.get() {
            return Ok(thread);
        }
        let spawned = HostThread::spawn(self.index, &self.cpus)?;
        Ok(self.thread.get_or_init(|| spawned))
    }

    /// Let the card's thread, if it ever ran, finish the jobs it holds and exit — the card's
    /// teardown.
    pub(crate) fn stop(&self) {
        if let Some(thread) = self.thread.get() {
            thread.stop();
        }
    }
}

/// One card's thread and the queue it serves. Dropping it stops the thread.
struct HostThread {
    shared: Arc<Shared>,
}

impl HostThread {
    /// Spawn card `index`'s host thread, pinned to `cpus` before it takes a job. Returns once the
    /// thread has pinned itself.
    fn spawn(index: u32, cpus: &CardCpus) -> Result<Self, HostThreadError> {
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue {
                jobs: VecDeque::new(),
                lent: 0,
                finished: 0,
                stopped: false,
            }),
            work: Condvar::new(),
            finished: Condvar::new(),
        });
        let theirs = Arc::clone(&shared);
        let cpus = cpus.clone();
        let (pinned_tx, pinned_rx) = std::sync::mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name(format!("card{index}-host"))
            .spawn(move || {
                let pinned = cpus.pin_current_thread();
                let serves = pinned.is_ok();
                // The spawner waits on this send, so it is never refused.
                let _ = pinned_tx.send(pinned);
                if serves {
                    serve(&theirs);
                }
            })
            .map_err(HostThreadError::Spawn)?;
        match pinned_rx.recv() {
            Ok(Ok(())) => Ok(Self { shared }),
            Ok(Err(pin)) => Err(HostThreadError::Pin(pin)),
            Err(_) => Err(HostThreadError::Exited),
        }
    }

    /// Let the thread finish the jobs it holds and exit.
    fn stop(&self) {
        self.shared.lock().stopped = true;
        self.shared.work.notify_one();
    }

    /// Park until this card's thread has finished the job lent with `ticket`.
    fn await_finished(&self, ticket: u64) {
        let mut queue = self.shared.lock();
        while queue.finished < ticket {
            queue = self
                .shared
                .finished
                .wait(queue)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

impl Drop for HostThread {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The card's thread: run each lent job in lending order, outside the lock; exit once stopped with
/// nothing left to run.
fn serve(shared: &Shared) {
    let mut queue = shared.lock();
    loop {
        if let Some(job) = queue.jobs.pop_front() {
            drop(queue);
            // SAFETY: `lend_each` keeps the job alive, unmoved and untouched from its push until
            // `finished` reaches its ticket, below — after the job's last use here.
            unsafe { (*job.0).run() };
            shared.lock().finished += 1;
            // Signalled with the lock free, so a waiting fan-out reads its count on its first wake.
            shared.finished.notify_all();
            queue = shared.lock();
        } else if queue.stopped {
            return;
        } else {
            queue = shared
                .work
                .wait(queue)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Why a card's host thread did not come up.
#[derive(Debug)]
pub enum HostThreadError {
    /// The OS refused the thread.
    Spawn(std::io::Error),
    /// The thread could not run on the card's NUMA node.
    Pin(PinError),
    /// The thread ended before it reported its pin.
    Exited,
}

impl fmt::Display for HostThreadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spawn(e) => write!(f, "spawn: {e}"),
            Self::Pin(e) => write!(f, "{e}"),
            Self::Exited => write!(f, "ended before it pinned"),
        }
    }
}

impl std::error::Error for HostThreadError {}

/// Why a fan-out could not lend a peer its job.
#[derive(Debug)]
pub enum LendError {
    /// The peer card's host thread has stopped — its runtime was shut down.
    Stopped,
    /// The peer card's host thread did not come up.
    Down(HostThreadError),
}

impl fmt::Display for LendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stopped => write!(
                f,
                "a card's host thread has stopped: its runtime was shut down"
            ),
            Self::Down(e) => write!(f, "a card's host thread did not come up: {e}"),
        }
    }
}

impl std::error::Error for LendError {}

/// A job and, once its card's thread has run it, what it returned or how it panicked.
struct Lend<J, R> {
    job: Option<J>,
    out: Option<std::thread::Result<R>>,
}

impl<J: FnOnce() -> R + Send, R: Send> Lent for Lend<J, R> {
    fn run(&mut self) {
        if let Some(job) = self.job.take() {
            self.out = Some(std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)));
        }
    }
}

/// One rank's job of a fan-out: the card thread it is lent to (none for the lead's, which runs on
/// the caller — the lead's card has no thread), its ticket once lent, and the job itself — in an
/// `UnsafeCell`, because the card's thread writes it while the fan-out holds the slot shared.
struct Slot<'t, J, R> {
    thread: Option<&'t HostThread>,
    ticket: Cell<Option<u64>>,
    lend: UnsafeCell<Lend<J, R>>,
}

/// Waits out every job a fan-out lent, on every path out of [`lend_each`] (an unwind included), so
/// no job outlives the borrows it was lent.
struct AwaitLent<'s, 't, T: World, J, R>(&'s PerRank<T, Slot<'t, J, R>>);

impl<T: World, J, R> Drop for AwaitLent<'_, '_, T, J, R> {
    fn drop(&mut self) {
        for slot in self.0.values() {
            if let (Some(thread), Some(ticket)) = (slot.thread, slot.ticket.get()) {
                thread.await_finished(ticket);
            }
        }
    }
}

/// Lend `slots` to their cards, each card's queue lock held from its push until every later slot
/// is pushed — the locks taken in the slots' order, so every fan-out reaches the cards in one
/// order. A slot with no thread (the lead's) is the caller's own, and is not lent.
fn lend_from<'s, 't: 's, J: FnOnce() -> R + Send + 's, R: Send + 's>(
    mut slots: impl Iterator<Item = &'s Slot<'t, J, R>>,
) -> Result<(), LendError> {
    let Some(slot) = slots.next() else {
        return Ok(());
    };
    let Some(thread) = slot.thread else {
        return lend_from(slots);
    };
    let rest = slots;
    let mut queue = thread.shared.lock();
    if queue.stopped {
        return Err(LendError::Stopped);
    }
    let job: *mut (dyn Lent + '_) = slot.lend.get();
    // SAFETY: only the trait object's lifetime is erased. `AwaitLent` keeps the slot alive and
    // unmoved until the card's thread has finished the job.
    let job =
        unsafe { std::mem::transmute::<*mut (dyn Lent + '_), *mut (dyn Lent + 'static)>(job) };
    queue.jobs.push_back(LentJob(job));
    queue.lent += 1;
    slot.ticket.set(Some(queue.lent));
    let lent = lend_from(rest);
    drop(queue);
    // Woken once its lock is free (every later card already holds its job), so the thread takes
    // its job on its first wake instead of waking into a held lock.
    thread.shared.work.notify_one();
    lent
}

/// ⭐ THE LEAD'S JOB ON THE CALLER, EVERY PEER'S ON ITS CARD'S HOST THREAD, ALL AT ONCE — rank
/// `r`'s job on card `r`'s host: the lead's (rank 0's) runs here once every peer's is lent, and the
/// results come back one per rank once every job has finished. The caller works the lead's share
/// instead of waiting through it: a world of one lends nothing and runs where it is. A job's panic
/// is re-raised here, the first in rank order. The fan-out is held one slot per rank, inline: it
/// allocates nothing.
///
/// # Errors
/// [`LendError`] when a peer's thread did not come up (nothing is lent then) or has stopped (every
/// job lent before it has still finished); the lead's job has not run.
pub(crate) fn lend_each<T, J, R>(
    jobs: PerRank<T, (&CardHost, J)>,
) -> Result<PerRank<T, R>, LendError>
where
    T: World,
    J: FnOnce() -> R + Send,
    R: Send,
{
    let mut hosted = jobs.map_into(|_, (host, job)| {
        let slot = Slot {
            thread: None,
            ticket: Cell::new(None),
            lend: UnsafeCell::new(Lend {
                job: Some(job),
                out: None,
            }),
        };
        (host, slot)
    });
    // The lead's share is the caller's own: its card never has a thread (module doc). Each
    // peer's is lent to its card's.
    let (_, peers) = hosted.split_first_mut();
    for (_, (host, slot)) in peers {
        slot.thread = Some(host.thread().map_err(LendError::Down)?);
    }
    let slots = hosted.map_into(|_, (_, slot)| slot);
    {
        let _waits = AwaitLent(&slots);
        lend_from(slots.values())?;
        // SAFETY: the lead's slot has no thread, so `lend_from` lent it to none: nothing but this
        // call ever touches its cell.
        unsafe { (*slots.first().lend.get()).run() };
    }
    Ok(slots.map_into(|_, slot| match slot.lend.into_inner().out {
        Some(out) => out.unwrap_or_else(|payload| std::panic::resume_unwind(payload)),
        None => {
            unreachable!("every slot ran: the lead's here, each peer's waited out by `AwaitLent`")
        }
    }))
}
