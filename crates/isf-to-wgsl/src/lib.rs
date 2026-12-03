//! Code generation from the ISF GLSL AST to naga-valid WGSL.
//!
//! This crate is the ISF analogue of `hlsl-to-wgsl`: it lowers the
//! [`isf_frontend`] AST directly to a naga-valid WGSL fragment module (no
//! GLSL-textual rewriting, no GLSL intermediary). The emitted module targets
//! the frozen render contract (`AudioBlock` at `@binding(0)`, `IsfUniforms` at
//! `@binding(2)`, and iChannel textures) so host renderers (t-viz / g-viz) can
//! bind their existing buffers unchanged.

pub mod codegen;
pub mod contract;

pub use codegen::{GenError, render_passes_wgsl, render_wgsl, sanitize};
