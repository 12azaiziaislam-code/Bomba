//! Module shim so `benches/gpu_nearest.rs` can compile the *real* simulation
//! modules.
//!
//! Genesis 2D is a binary-only crate, so a Cargo bench target cannot `use
//! genesis_sim::...` (there is no library target). Instead of copy-pasting a
//! benchmark-only kernel — which would measure code the game never runs — the
//! bench re-includes the production sources by path. Keep this file in sync if
//! `CONTEXT_DIM` ever moves out of `proto_language`.
//!
//! `benches/sim/mod.rs` is a `mod.rs` source file, so the `#[path]` attributes
//! below are resolved relative to `benches/sim/`, not the repository root.

#[path = "../../src/sim/proto_language.rs"]
pub mod proto_language;

#[path = "../../src/sim/gpu.rs"]
pub mod gpu;
