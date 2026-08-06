//! Code generation from the MilkDrop-HLSL AST to naga-valid WGSL.

pub mod codegen;

pub use codegen::{render_wgsl, sanitize, GenError};
