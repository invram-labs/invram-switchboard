//! Shared contracts, strongly-typed wire schemas, verified `invram-run v0.3.0`
//! flag builders, transport validators, and security primitives for
//! InVRAM Switchboard.

pub mod agent_api;
pub mod anthropic;
pub mod constants;
pub mod error;
pub mod invram_flags;
pub mod openai;
pub mod provider;
pub mod routing;
pub mod security;
pub mod transport;
pub mod ui_api;

pub use error::{ApiErrorBody, ApiErrorResponse, SwitchboardError};
