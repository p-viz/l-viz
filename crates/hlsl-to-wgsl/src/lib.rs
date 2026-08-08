//! Code generation from the MilkDrop-HLSL AST to naga-valid WGSL.

pub mod codegen;
pub mod contract;

pub use codegen::{render_contract_wgsl, render_wgsl, sanitize, FragmentKind, GenError};
