//! The integration tests over the shipped fixtures, as one test binary over the fixture plumbing
//! they share (`common`). Each module is a file beside this one, and
//! `common` is their shared plumbing, so every helper in it has a user. A test that needs none of
//! it is a `tests/<name>.rs` of its own, which cargo finds by itself.

mod common;

mod batched_dot;
mod broadcast_to;
mod dtype_compare;
mod fixture_status;
mod fusion;
mod gather;
mod golden_diff;
mod make_ttir;
mod math_width;
mod scatter;
mod slicing;
