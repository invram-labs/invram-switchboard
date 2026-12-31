//! InVRAM Switchboard workspace library facade.
//!
//! Re-exports the core contract crate, the `:8088` gateway router crate, and
//! the `:8089` node agent crate, along with the embedded offline control-panel
//! HTML payload.

mod cli;

pub use cli::run_cli;
pub use switchboard_agent as agent;
pub use switchboard_core as core;
pub use switchboard_gateway as gateway;

/// Embedded 100% offline single-file HTML control panel served at `GET /ui`.
pub const EMBEDDED_UI_HTML: &str = include_str!("../ui/index.html");
